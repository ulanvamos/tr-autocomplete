//! Zero-server, zero-external-model in-process Turkish Personal Memory RAG store powered by
//! the Tier-1.5 30M model's own 384-dim contextual embeddings + Turkish stem/prefix lexical fusion.

use std::sync::{Arc, Mutex};

use core_types::{is_apostrophe, is_common_word, tr_to_lowercase};

use crate::model::Tier15Model;

/// A single personal note stored inside the embedded Tier-1.5 RAG index.
#[derive(Debug, Clone)]
pub struct EmbeddedRagNote {
    pub id: u64,
    pub title: String,
    pub body: String,
    pub embedding: Vec<f32>,
    tokens: Vec<String>,
}

/// Hybrid neural + Turkish lexical in-process personal memory index using the 30M model itself.
pub struct EmbeddedRagStore {
    model: Arc<Tier15Model>,
    notes: Mutex<Vec<EmbeddedRagNote>>,
}

impl EmbeddedRagStore {
    pub fn new(model: Arc<Tier15Model>) -> Self {
        Self {
            model,
            notes: Mutex::new(Vec::new()),
        }
    }

    /// Indexes or replaces a note using the 30M model's 384-dim hidden-state embedding (~5–10 ms CPU).
    pub fn upsert_note(&self, id: u64, title: impl Into<String>, body: impl Into<String>) {
        let title = title.into();
        let body = body.into();
        let combined = format!("{title}: {body}");
        let embedding = self.model.embed_text(&combined);
        let tokens = tokenize_turkish(&combined);
        let note = EmbeddedRagNote {
            id,
            title,
            body,
            embedding,
            tokens,
        };
        if let Ok(mut guard) = self.notes.lock() {
            if let Some(slot) = guard.iter_mut().find(|n| n.id == id) {
                *slot = note;
            } else {
                guard.push(note);
            }
        }
    }

    /// Removes a note by ID.
    pub fn remove_note(&self, id: u64) {
        if let Ok(mut guard) = self.notes.lock() {
            guard.retain(|n| n.id != id);
        }
    }

    /// Synchronizes the store with an authoritative list of `(id, title, body)` notes,
    /// pruning deleted IDs and only re-embedding new or modified notes.
    pub fn sync_notes(&self, docs: &[(u64, String, String)]) {
        let existing: Vec<(u64, String, String)> = self
            .notes
            .lock()
            .map(|g| {
                g.iter()
                    .map(|n| (n.id, n.title.clone(), n.body.clone()))
                    .collect()
            })
            .unwrap_or_default();

        // Remove notes no longer present
        if let Ok(mut guard) = self.notes.lock() {
            guard.retain(|n| docs.iter().any(|(id, _, _)| *id == n.id));
        }

        // Upsert only new or modified notes (avoids redundant embedding compute)
        for (id, title, body) in docs {
            let unchanged = existing
                .iter()
                .any(|(eid, et, eb)| eid == id && et == title && eb == body);
            if !unchanged {
                self.upsert_note(*id, title.clone(), body.clone());
            }
        }
    }

    /// Returns number of indexed notes.
    pub fn len(&self) -> usize {
        self.notes.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieves top-`top_k` relevant personal notes formatted as `<Title>: <Snippet>\n`
    /// matching TR Flow's exact RAG prefix convention.
    pub fn retrieve_context(&self, query: &str, top_k: usize, max_chars: usize) -> Option<String> {
        let trimmed = query.trim();
        if trimmed.chars().count() < 4 || top_k == 0 {
            return None;
        }

        let mut q_tokens = tokenize_turkish(trimmed);
        q_tokens.retain(|t| !is_common_word(t));
        if q_tokens.is_empty() {
            return None;
        }

        // Check lexical overlap under lock and clone ONLY the matching candidates (typically 0-3 notes)
        // instead of cloning every note and its 384-dim embedding vector on every query!
        let related: Vec<(f32, EmbeddedRagNote)> = {
            let guard = self.notes.lock().ok()?;
            if guard.is_empty() {
                return None;
            }
            guard
                .iter()
                .filter_map(|note| {
                    let shared = lexical_overlap(&q_tokens, &note.tokens);
                    (shared > 0.0).then(|| (shared, note.clone()))
                })
                .collect()
        };
        if related.is_empty() {
            return None;
        }
        let q_vec = self.model.embed_text(trimmed);
        let mut scored: Vec<(f32, &EmbeddedRagNote)> = related
            .iter()
            .map(|(shared, note)| {
                let cos = cosine_similarity(&q_vec, &note.embedding).max(0.0);
                (0.55 * cos + 0.45 * shared, note)
            })
            .filter(|(score, _)| *score >= 0.30)
            .collect();

        if scored.is_empty() {
            return None;
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut out = String::new();
        let mut out_chars = 0usize;
        for (_, note) in scored.into_iter().take(top_k) {
            let snippet = note.body.trim();
            let line = format!("{}: {}\n", note.title.trim(), snippet);
            let line_chars = line.chars().count();
            if out_chars + line_chars > max_chars && !out.is_empty() {
                break;
            }
            out.push_str(&line);
            out_chars += line_chars;
        }
        (!out.is_empty()).then_some(out)
    }

    /// Read-only evaluation helper mirroring [`Self::retrieve_context`] (`shared > 0.0` gate +
    /// `0.55 * cos + 0.45 * shared`), returning ranked `(note_id, score)` pairs without modifying
    /// production behavior.
    pub fn rank_current(&self, query: &str, top_k: usize, apply_threshold: bool) -> Vec<(u64, f32)> {
        let trimmed = query.trim();
        if trimmed.chars().count() < 4 || top_k == 0 {
            return Vec::new();
        }
        let mut q_tokens = tokenize_turkish(trimmed);
        q_tokens.retain(|t| !is_common_word(t));
        if q_tokens.is_empty() {
            return Vec::new();
        }

        let related: Vec<(f32, EmbeddedRagNote)> = {
            let Ok(guard) = self.notes.lock() else {
                return Vec::new();
            };
            if guard.is_empty() {
                return Vec::new();
            }
            guard
                .iter()
                .filter_map(|note| {
                    let shared = lexical_overlap(&q_tokens, &note.tokens);
                    (shared > 0.0).then(|| (shared, note.clone()))
                })
                .collect()
        };
        if related.is_empty() {
            return Vec::new();
        }

        let q_vec = self.model.embed_text(trimmed);
        let mut scored: Vec<(u64, f32)> = related
            .iter()
            .map(|(shared, note)| {
                let cos = cosine_similarity(&q_vec, &note.embedding).max(0.0);
                (note.id, 0.55 * cos + 0.45 * shared)
            })
            .filter(|(_, score)| !apply_threshold || *score >= 0.30)
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    /// Read-only evaluation helper running 30M `closs` (`embed_text`) across ALL notes with the
    /// `shared > 0.0` lexical gate disabled. When `hybrid_with_lexical` is `false`, ranks strictly
    /// by cosine similarity; when `true`, ranks by `0.55 * cos + 0.45 * shared`.
    pub fn rank_unfiltered_closs(
        &self,
        query: &str,
        top_k: usize,
        hybrid_with_lexical: bool,
    ) -> Vec<(u64, f32)> {
        let trimmed = query.trim();
        if trimmed.chars().count() < 4 || top_k == 0 {
            return Vec::new();
        }
        let mut q_tokens = tokenize_turkish(trimmed);
        q_tokens.retain(|t| !is_common_word(t));

        let snapshot: Vec<EmbeddedRagNote> = {
            let Ok(guard) = self.notes.lock() else {
                return Vec::new();
            };
            if guard.is_empty() {
                return Vec::new();
            }
            guard.clone()
        };

        let q_vec = self.model.embed_text(trimmed);
        let mut scored: Vec<(u64, f32)> = snapshot
            .iter()
            .map(|note| {
                let cos = cosine_similarity(&q_vec, &note.embedding).max(0.0);
                let score = if hybrid_with_lexical {
                    let shared = lexical_overlap(&q_tokens, &note.tokens);
                    0.55 * cos + 0.45 * shared
                } else {
                    cos
                };
                (note.id, score)
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }
}

/// Computes the exact lexical overlap ratio used by [`EmbeddedRagStore::retrieve_context`]'s
/// `shared > 0.0` gate (useful for validating zero-overlap paraphrase benchmark queries).
#[must_use]
pub fn rag_lexical_overlap(query: &str, title: &str, body: &str) -> f32 {
    let mut q_tokens = tokenize_turkish(query.trim());
    q_tokens.retain(|t| !is_common_word(t));
    let combined = format!("{title}: {body}");
    let d_tokens = tokenize_turkish(&combined);
    lexical_overlap(&q_tokens, &d_tokens)
}

fn tokenize_turkish(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || is_apostrophe(ch) {
            cur.push(ch);
        } else if !cur.is_empty() {
            let low = tr_to_lowercase(&cur);
            if low.chars().count() >= 3 {
                out.push(low);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let low = tr_to_lowercase(&cur);
        if low.chars().count() >= 3 {
            out.push(low);
        }
    }
    out
}

fn lexical_overlap(q_tokens: &[String], d_tokens: &[String]) -> f32 {
    if q_tokens.is_empty() || d_tokens.is_empty() {
        return 0.0;
    }
    let hits = q_tokens
        .iter()
        .filter(|qt| {
            d_tokens.iter().any(|dt| {
                dt == *qt
                    || (qt.len() >= 4 && dt.starts_with(qt.as_str()))
                    || (dt.len() >= 4 && qt.starts_with(dt.as_str()))
            })
        })
        .count();
    (hits as f32) / (q_tokens.len() as f32)
}

#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut sums = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    sums[0] + sums[1] + sums[2] + sums[3] + sums[4] + sums[5] + sums[6] + sums[7] + rest
}
