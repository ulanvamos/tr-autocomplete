//! The small model that ships with the app. It runs inside the app on two CPU cores: no server, no
//! graphics card, nothing to download.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::{AppCategory, CoreError, InputState, SemanticFuture, SemanticProvider, Suggestion};
use crossbeam_channel::{unbounded, Receiver, Sender};
use tier15_lm::{EmbeddedRagStore, NextWords, Tier15Model};
use tracing::info;

use crate::answer::{LocalAnswer, SemanticRules, WordGuess};
use crate::client::{build_prompt_context, PromptContext, DEFAULT_PROMPT_WINDOW_WORDS};
use crate::power::SemanticMode;
use crate::provider::{NoteSearch, SemanticPredictionResult, SentenceNote};

/// More cores hardly make it faster, but take them from the program the user is typing in.
const THREADS: usize = 2;
/// Beginnings of words listed per answer.
const LISTED: usize = 40;
/// How many of the likeliest words are read on to see where they end.
const FOLLOWED: usize = 3;
/// Share of the shorter beginnings ("gö") that go on with exactly the letters typed ("görü").
const SHORTER_FITS: f32 = 0.1;

/// Limits tuned for this model with `replay_eval`.
pub const BUILTIN_RULES: SemanticRules = SemanticRules {
    force_new_word: false,
    min_prob: 0.30,
    // A close second does not make the best word less likely to be right.
    min_margin: 0.02,
    max_entropy: 2.65,
    min_continuation_prob: 0.65,
    min_prefix_prob: 0.28,
    llm_weight: 0.6,
};

enum Command {
    Predict(u64, PromptContext),
    Notes(Vec<(u64, String, String)>),
    Shutdown,
}

/// What the model expects after `context_key`.
#[derive(Default)]
struct Slot {
    context_key: String,
    next: NextWords,
}

struct Shared {
    model: Arc<Tier15Model>,
    notes: EmbeddedRagStore,
    rules: SemanticRules,
    slot: Mutex<Slot>,
    /// Id of the newest request; older ones are dropped.
    requested: AtomicU64,
    answered: AtomicU64,
}

/// Runs the built-in model on its own thread.
pub struct BuiltinProvider {
    shared: Arc<Shared>,
    enabled: AtomicBool,
    commands: Sender<Command>,
    results: Receiver<SemanticPredictionResult>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl BuiltinProvider {
    /// Loads the model file and starts the worker.
    pub fn open(path: &Path, rules: SemanticRules) -> Result<Self, CoreError> {
        let started = Instant::now();
        let model = Tier15Model::open(path, THREADS)
            .map_err(|e| CoreError::InvalidFormat(format!("{}: {e}", path.display())))?;
        info!(ms = started.elapsed().as_millis(), "Built-in model loaded");
        let shared = Arc::new(Shared {
            notes: EmbeddedRagStore::new(Arc::clone(&model)),
            model,
            rules,
            slot: Mutex::default(),
            requested: AtomicU64::new(0),
            answered: AtomicU64::new(0),
        });
        let (commands, inbox) = unbounded();
        let (outbox, results) = unbounded();
        let for_worker = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("trflow-builtin-model".into())
            .spawn(move || run(&for_worker, &inbox, &outbox))?;
        Ok(Self {
            shared,
            enabled: AtomicBool::new(true),
            commands,
            results,
            worker: Mutex::new(Some(worker)),
        })
    }

    /// The search in those notes, for a larger model that has none of its own.
    #[must_use]
    pub fn note_search(&self) -> NoteSearch {
        let shared = Arc::clone(&self.shared);
        Arc::new(move |sentence| shared.notes.retrieve_context(sentence, 1, 240))
    }

    /// Replaces the personal notes the model may use, as `(id, title, text)`.
    pub fn set_notes(&self, notes: Vec<(u64, String, String)>) {
        let _ = self.commands.send(Command::Notes(notes));
    }

    pub fn mode(&self) -> SemanticMode {
        if self.enabled.load(Ordering::Acquire) { SemanticMode::On } else { SemanticMode::Off }
    }

    pub fn set_mode(&self, mode: SemanticMode) {
        self.enabled.store(mode != SemanticMode::Off, Ordering::Release);
        self.cancel_pending();
    }

    pub fn toggle_enabled(&self) -> bool {
        let on = self.mode() == SemanticMode::Off;
        self.set_mode(if on { SemanticMode::On } else { SemanticMode::Off });
        on
    }

    /// Light enough to run on battery too.
    pub fn is_power_permitted(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn current_generation_id(&self) -> u64 {
        self.shared.requested.load(Ordering::Acquire)
    }

    /// Id of the newest request that is finished, whether or not it led to a suggestion.
    pub fn answered_generation_id(&self) -> u64 {
        self.shared.answered.load(Ordering::Acquire)
    }

    pub fn cancel_pending(&self) -> u64 {
        self.shared.requested.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn clear_shortlist_cache(&self) {
        if let Ok(mut slot) = self.shared.slot.lock() {
            *slot = Slot::default();
        }
    }

    /// Asks for the next word; an unfinished word is judged by what was expected before it.
    pub fn request_prediction(&self, state: &InputState) -> Option<u64> {
        if !self.is_power_permitted() {
            return None;
        }
        let context = build_prompt_context(state, DEFAULT_PROMPT_WINDOW_WORDS)?;
        if context.context_key.is_empty() {
            return None;
        }
        let id = self.cancel_pending();
        self.commands.send(Command::Predict(id, context)).ok()?;
        Some(id)
    }

    /// The newest result, if it is still about the current text.
    pub fn poll_latest_result(&self, state: &InputState) -> Option<SemanticPredictionResult> {
        let newest = self.current_generation_id();
        self.results
            .try_iter()
            .filter(|r| r.generation_id == newest && r.buffer_snapshot == state.buffer())
            .last()
    }

    /// Waits for the answer; for benchmarks.
    pub fn predict_sync(&self, state: &InputState) -> Option<SemanticPredictionResult> {
        let id = self.request_prediction(state)?;
        let deadline = Instant::now() + Duration::from_secs(1);
        while self.answered_generation_id() < id && Instant::now() < deadline {
            thread::sleep(Duration::from_micros(200));
        }
        self.poll_latest_result(state)
    }

    /// What the model expects at the word `state` is in; `None` if nothing fits.
    pub fn answer_for(&self, state: &InputState) -> Option<(LocalAnswer, SemanticRules)> {
        if !self.is_power_permitted() {
            return None;
        }
        let context = build_prompt_context(state, DEFAULT_PROMPT_WINDOW_WORDS)?;
        let answer = self.shared.answer(&context)?;
        Some((answer, self.shared.rules))
    }

    pub fn suggest_from_cached_shortlist(&self, state: &InputState) -> Option<Suggestion> {
        let (answer, rules) = self.answer_for(state)?;
        let typed = state.current_word();
        answer.choose(&[], typed, &rules)?.to_suggestion_for_prefix(typed)
    }

    pub fn shutdown(&self) {
        self.cancel_pending();
        let _ = self.commands.send(Command::Shutdown);
        if let Some(worker) = self.worker.lock().ok().and_then(|mut w| w.take()) {
            let _ = worker.join();
        }
    }
}

impl Drop for BuiltinProvider {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl SemanticProvider for BuiltinProvider {
    fn suggest_async<'a>(
        &'a self,
        state: &'a InputState,
        _app: AppCategory,
        _deasciify_enabled: bool,
    ) -> SemanticFuture<'a> {
        Box::pin(async move { self.predict_sync(state)?.suggestion })
    }
}

impl Shared {
    fn is_newest(&self, id: u64) -> bool {
        id == self.requested.load(Ordering::Acquire)
    }

    fn answer(&self, context: &PromptContext) -> Option<LocalAnswer> {
        let slot = self.slot.lock().ok()?;
        if slot.context_key != context.context_key {
            return None;
        }
        let typed = &context.current_word;
        let found = self.model.pieces(&slot.next, typed, LISTED);
        // Every word of the vocabulary has a probability, so the typed letters simply rule words out.
        let all = found.all + SHORTER_FITS * found.shorter;
        if all <= 0.0 {
            return None;
        }
        let guesses: Vec<WordGuess> = found
            .pieces
            .into_iter()
            .filter(|p| p.word.chars().count() > 1)
            .map(|p| WordGuess {
                word: p.word,
                prob: p.prob / all,
                whole: p.whole.unwrap_or(0.6),
            })
            .collect();
        let answer = LocalAnswer::from_guesses(guesses, typed);
        answer.fits(typed).then_some(answer)
    }
}

fn run(
    shared: &Shared,
    inbox: &Receiver<Command>,
    outbox: &Sender<SemanticPredictionResult>,
) {
    let mut note = SentenceNote::default();
    let mut state = shared.model.new_state();
    while let Ok(command) = inbox.recv() {
        let (id, context) = match command {
            Command::Predict(id, context) => (id, context),
            Command::Notes(list) => {
                shared.notes.sync_notes(&list);
                note = SentenceNote::default();
                continue;
            }
            Command::Shutdown => break,
        };
        if shared.is_newest(id) {
            let started = Instant::now();
            let known = shared
                .slot
                .lock()
                .is_ok_and(|slot| slot.context_key == context.context_key);
            if !known {
                let key = &context.context_key;
                let prefix = note.for_prompt(key, |sentence| shared.notes.retrieve_context(sentence, 1, 240));
                let next = shared.model.next_words(&mut state, &format!("{prefix}{key}"), FOLLOWED);
                if shared.is_newest(id) {
                    if let Ok(mut slot) = shared.slot.lock() {
                        *slot = Slot { context_key: key.clone(), next };
                    }
                }
            }
            if shared.is_newest(id) {
                let typed = &context.current_word;
                let answer = shared.answer(&context).unwrap_or_default();
                let shortlist = answer.rank(&[], typed, &shared.rules);
                let suggestion = answer
                    .choose_from_ranked(&shortlist, typed, &shared.rules)
                    .and_then(|c| c.to_suggestion_for_prefix(typed));
                let _ = outbox.send(SemanticPredictionResult {
                    generation_id: id,
                    suggestion,
                    shortlist,
                    context_key: context.context_key,
                    buffer_snapshot: context.buffer_snapshot,
                    latency_us: started.elapsed().as_micros() as u64,
                });
            }
        }
        shared.answered.store(id, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// `None` without the model file, which is not part of the repository.
    fn provider() -> Option<BuiltinProvider> {
        let file = "artifacts/tier15/trflow-30m-q8_0.gguf";
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = root.ancestors().map(|d| d.join(file)).find(|p| p.is_file())?;
        Some(BuiltinProvider::open(&path, BUILTIN_RULES).expect("the model loads"))
    }

    #[test]
    fn one_answer_serves_the_whole_word() {
        let Some(p) = provider() else { return };
        let result = p.predict_sync(&InputState::from_text("Çok teşekkür ")).expect("an answer");
        assert!(!result.shortlist.is_empty());
        let asked = p.current_generation_id();
        let typed = InputState::from_text("Çok teşekkür ederi");
        let (answer, _) = p.answer_for(&typed).expect("still fits");
        assert!(answer.guesses.iter().all(|g| g.word.to_lowercase().starts_with("ederi")));
        assert_eq!(p.current_generation_id(), asked);
        // Another place in the text needs another answer.
        assert!(p.answer_for(&InputState::from_text("Yarın ede")).is_none());
        p.set_mode(SemanticMode::Off);
        assert!(p.request_prediction(&typed).is_none());
    }

    #[test]
    fn a_note_answers_its_own_topic_only() {
        let Some(p) = provider() else { return };
        let likeliest = |text: &str| {
            let r = p.predict_sync(&InputState::from_text(text)).expect("an answer");
            r.shortlist[0].word.clone()
        };
        p.set_notes(vec![(1, "Adım".into(), "Benim adım Abdullah".into())]);
        assert_eq!(likeliest("Merhaba benim adım "), "Abdullah");
        assert_ne!(likeliest("Yarın sabah erkenden "), "Abdullah");
        // A larger model finds the same note.
        let search = p.note_search();
        assert!(search("Merhaba benim adım").is_some_and(|n| n.contains("Abdullah")));
        assert_eq!(search("Yarın sabah erkenden"), None);
    }
}
