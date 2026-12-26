//! Zero-neural Turkish lexical + character 3/4-gram note retriever (`BM25 + char n-gram`).
//!
//! Designed as a sub-millisecond, zero-forward-pass baseline/candidate for personal note RAG
//! comparison (Step 1c) alongside the 30M model's `closs` embeddings in [`crate::rag`].

use std::collections::{HashMap, HashSet};

use core_types::{is_common_word, tr_to_lowercase};

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
/// Smooth saturation constant mapping unbounded BM25 scores into `[0, 1)`.
const BM25_NORM_K: f32 = 2.0;

#[derive(Debug, Clone)]
struct IndexedNote {
    id: u64,
    word_tf: HashMap<String, usize>,
    doc_len: usize,
    char_tf: HashMap<String, usize>,
    char_norm: f32,
}

/// Pure-Rust BM25 + Turkish character 3/4-gram TF-IDF cosine personal note index.
#[derive(Debug, Default)]
pub struct Bm25CharNgramStore {
    notes: Vec<IndexedNote>,
    word_df: HashMap<String, usize>,
    char_df: HashMap<String, usize>,
    avg_doc_len: f32,
}

impl Bm25CharNgramStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuilds the index from `(id, title, body)` note tuples.
    pub fn index_notes(&mut self, docs: &[(u64, String, String)]) {
        self.notes.clear();
        self.word_df.clear();
        self.char_df.clear();

        let mut total_len = 0usize;
        for (id, title, body) in docs {
            let combined = format!("{title}: {body}");
            let words = tokenize_words(&combined);
            let doc_len = words.len();
            total_len += doc_len;

            let mut word_tf: HashMap<String, usize> = HashMap::new();
            for w in &words {
                *word_tf.entry(w.clone()).or_insert(0) += 1;
            }
            for term in word_tf.keys() {
                *self.word_df.entry(term.clone()).or_insert(0) += 1;
            }

            let mut char_tf: HashMap<String, usize> = HashMap::new();
            for w in &words {
                for ng in extract_char_ngrams(w) {
                    *char_tf.entry(ng).or_insert(0) += 1;
                }
            }
            for ng in char_tf.keys() {
                *self.char_df.entry(ng.clone()).or_insert(0) += 1;
            }

            self.notes.push(IndexedNote {
                id: *id,
                word_tf,
                doc_len,
                char_tf,
                char_norm: 0.0,
            });
        }

        let n = self.notes.len();
        self.avg_doc_len = if n > 0 {
            total_len as f32 / n as f32
        } else {
            1.0
        };

        // Precompute L2 norms for character 3/4-gram TF-IDF vectors.
        for note in &mut self.notes {
            let mut sum_sq = 0.0f32;
            for (ng, &tf) in &note.char_tf {
                let df = self.char_df.get(ng).copied().unwrap_or(1);
                let w = sublinear_tf(tf) * smooth_idf(n, df);
                sum_sq += w * w;
            }
            note.char_norm = sum_sq.sqrt();
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.notes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
    }

    /// Ranks notes by fused `0.5 * bm25_norm + 0.5 * char_3_4_gram_cosine`.
    #[must_use]
    pub fn rank(&self, query: &str, top_k: usize) -> Vec<(u64, f32)> {
        self.rank_with_weights(query, top_k, 0.5, 0.5)
    }

    /// Diagnostic view: word BM25 only.
    #[must_use]
    pub fn rank_bm25_only(&self, query: &str, top_k: usize) -> Vec<(u64, f32)> {
        self.rank_with_weights(query, top_k, 1.0, 0.0)
    }

    /// Diagnostic view: Turkish character 3/4-gram TF-IDF cosine only.
    #[must_use]
    pub fn rank_char_ngram_only(&self, query: &str, top_k: usize) -> Vec<(u64, f32)> {
        self.rank_with_weights(query, top_k, 0.0, 1.0)
    }

    fn rank_with_weights(
        &self,
        query: &str,
        top_k: usize,
        w_bm25: f32,
        w_char: f32,
    ) -> Vec<(u64, f32)> {
        if self.notes.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_words = tokenize_words(query);
        if q_words.is_empty() {
            return Vec::new();
        }

        let n = self.notes.len();
        let q_unique: HashSet<&str> = q_words.iter().map(String::as_str).collect();

        // Build query char 3/4-gram TF-IDF vector.
        let mut q_char_tf: HashMap<String, usize> = HashMap::new();
        if w_char > 0.0 {
            for w in &q_words {
                for ng in extract_char_ngrams(w) {
                    *q_char_tf.entry(ng).or_insert(0) += 1;
                }
            }
        }
        let mut q_char_weights: Vec<(&str, f32)> = Vec::with_capacity(q_char_tf.len());
        let mut q_char_norm_sq = 0.0f32;
        for (ng, &tf) in &q_char_tf {
            if let Some(&df) = self.char_df.get(ng) {
                let weight = sublinear_tf(tf) * smooth_idf(n, df);
                q_char_norm_sq += weight * weight;
                q_char_weights.push((ng.as_str(), weight));
            }
        }
        let q_char_norm = q_char_norm_sq.sqrt();

        let mut scored: Vec<(u64, f32)> = Vec::with_capacity(self.notes.len());
        for note in &self.notes {
            let bm25_norm = if w_bm25 > 0.0 {
                let mut bm25 = 0.0f32;
                let dl = note.doc_len as f32;
                let denom_base = BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / self.avg_doc_len.max(1.0)));
                for &qt in &q_unique {
                    let Some(&tf) = note.word_tf.get(qt) else {
                        continue;
                    };
                    let df = self.word_df.get(qt).copied().unwrap_or(1) as f32;
                    let idf = (((n as f32 - df + 0.5) / (df + 0.5)) + 1.0).ln();
                    let tf_f = tf as f32;
                    bm25 += idf * (tf_f * (BM25_K1 + 1.0)) / (tf_f + denom_base);
                }
                if bm25 > 0.0 {
                    bm25 / (bm25 + BM25_NORM_K)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let char_cos = if w_char > 0.0 && q_char_norm > 0.0 && note.char_norm > 0.0 {
                let mut dot = 0.0f32;
                for &(ng, qw) in &q_char_weights {
                    if let Some(&tf) = note.char_tf.get(ng) {
                        let df = self.char_df.get(ng).copied().unwrap_or(1);
                        let dw = sublinear_tf(tf) * smooth_idf(n, df);
                        dot += qw * dw;
                    }
                }
                (dot / (q_char_norm * note.char_norm)).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let score = w_bm25 * bm25_norm + w_char * char_cos;
            if score > 0.0 {
                scored.push((note.id, score));
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }
}

fn tokenize_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            let low = tr_to_lowercase(&cur);
            if low.chars().count() >= 3 && !is_common_word(&low) {
                out.push(low);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let low = tr_to_lowercase(&cur);
        if low.chars().count() >= 3 && !is_common_word(&low) {
            out.push(low);
        }
    }
    out
}

fn extract_char_ngrams(word: &str) -> Vec<String> {
    let mut chars: Vec<char> = Vec::with_capacity(word.chars().count() + 2);
    chars.push('_');
    chars.extend(word.chars());
    chars.push('_');

    let mut out = Vec::new();
    for n in [3usize, 4usize] {
        if chars.len() >= n {
            for win in chars.windows(n) {
                out.push(win.iter().collect());
            }
        }
    }
    out
}

#[inline]
fn sublinear_tf(tf: usize) -> f32 {
    1.0 + (tf as f32).ln()
}

#[inline]
fn smooth_idf(n_docs: usize, df: usize) -> f32 {
    (((n_docs as f32) + 1.0) / ((df as f32) + 1.0)).ln() + 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_turkish_case_and_inflection_via_char_ngrams() {
        let mut store = Bm25CharNgramStore::new();
        store.index_notes(&[
            (
                1,
                "İzmir Uçuşu".into(),
                "Cumartesi sabah uçağım Adnan Menderes Havalimanı'na iniyor.".into(),
            ),
            (
                2,
                "Diş Hekimi".into(),
                "Salı günü dolgu kontrolü için Kadıköy kliniğinde randevum var.".into(),
            ),
        ]);

        // Exact Turkish I/İ case-folding + apostrophe split
        let hits = store.rank("izmir havalimanı cumartesi", 2);
        assert_eq!(hits[0].0, 1);

        // Consonant softening: "uçağım" vs "uçakla" / "kliniğinde" vs "kliniğe"
        let inflected = store.rank("kadıköydeki kliniğe gideceğim", 2);
        assert_eq!(inflected[0].0, 2);
    }

    #[test]
    fn empty_or_common_word_queries_return_empty() {
        let mut store = Bm25CharNgramStore::new();
        assert!(store.rank("toplantı", 3).is_empty());
        store.index_notes(&[(1, "Not".into(), "Haftalık toplantı".into())]);
        assert!(store.rank("ama benim için çok", 3).is_empty());
    }
}
