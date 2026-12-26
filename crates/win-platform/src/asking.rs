//! When another program is asked again, and how the thread that asks comes to an end.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use core_types::FocusState;
use crossbeam_channel::Sender;
use tracing::warn;

/// How long the first answer counts that nothing can be written in the window in front.
const ASK_AGAIN_MS: u64 = 300;
/// How often that time doubles.
const ASK_AGAIN_DOUBLINGS: u32 = 4;
/// Longest wait for the worker when TR Flow ends.
const END_WAIT: Duration = Duration::from_secs(2);

/// Whether this answer counts until the focus changes. Any other may come from a browser that was
/// still loading or from a question that failed, and would silence a text field for as long.
pub(crate) fn is_settled(state: &FocusState) -> bool {
    state.focus_verified || state.is_password || state.is_denylisted
}

/// Asks again when a key is typed where nothing seems to be written, but ever less often, since most
/// such places really are none.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AskAgain {
    /// When the answer came or was last asked for again.
    asked_at_ms: u64,
    times: u32,
}

impl AskAgain {
    /// Counts from an answer that came `now_ms`.
    pub(crate) fn since(now_ms: u64) -> Self {
        Self { asked_at_ms: now_ms, times: 0 }
    }

    /// A newer answer for the same focus.
    pub(crate) fn answered(self, newer: Self) -> Self {
        Self { times: self.times, ..newer }
    }

    pub(crate) fn is_due(&mut self, now_ms: u64) -> bool {
        if now_ms.saturating_sub(self.asked_at_ms) < ASK_AGAIN_MS << self.times.min(ASK_AGAIN_DOUBLINGS) {
            return false;
        }
        self.asked_at_ms = now_ms;
        self.times += 1;
        true
    }
}

/// Ends the thread behind `tx`. One that waits for a program that hangs is left behind: it ends with
/// the process, which would otherwise stay and keep TR Flow from being started again.
pub(crate) fn end_worker<T>(stop: &AtomicBool, tx: &Sender<T>, shutdown: T, handle: JoinHandle<()>) {
    stop.store(true, Ordering::Release);
    // Wakes it if it waits for a request; with a full queue it is awake anyway.
    let _ = tx.try_send(shutdown);
    let deadline = Instant::now() + END_WAIT;
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            warn!("the UIA worker did not end in time");
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let _ = handle.join();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossbeam_channel::bounded;

    /// Types for `ms` with a key every 30 ms and returns when it was asked again. The answer is
    /// `then` from the first time on.
    fn asked_while_typing(ms: u64, first: &FocusState, then: &FocusState) -> Vec<u64> {
        let (mut again, mut state) = (AskAgain::since(0), first);
        let mut asked = Vec::new();
        for now in (0..ms).step_by(30) {
            if !is_settled(state) && again.is_due(now) {
                asked.push(now);
                again = again.answered(AskAgain::since(now));
                state = then;
            }
        }
        asked
    }

    #[test]
    fn a_field_taken_for_something_else_at_first_is_asked_about_again_until_it_is_clear() {
        let field = FocusState { focus_verified: true, is_editable: true, ..Default::default() };
        let asked = asked_while_typing(2_000, &FocusState::default(), &field);
        assert_eq!(asked, [300], "once, not with every key");
    }

    #[test]
    fn where_nothing_can_be_written_it_is_asked_ever_less_often() {
        let page = FocusState::default();
        let asked = asked_while_typing(60_000, &page, &page);
        assert!((5..=20).contains(&asked.len()), "{asked:?}");
        assert!(asked[asked.len() - 1] - asked[asked.len() - 2] >= 4_000, "{asked:?}");
        // Another focus starts from the beginning.
        assert!(AskAgain::since(60_000).is_due(60_300));
    }

    #[test]
    fn passwords_and_forbidden_programs_are_not_asked_about_again() {
        let password = FocusState { is_password: true, ..Default::default() };
        let forbidden = FocusState { is_denylisted: true, ..Default::default() };
        for state in [password, forbidden] {
            assert_eq!(asked_while_typing(60_000, &state, &state), []);
        }
    }

    /// Whether a worker that takes `each` for a request ends within three seconds, with its queue full.
    fn ends_in_time(each: Duration) -> bool {
        let (tx, rx) = bounded::<u32>(4);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let seen = std::sync::Arc::clone(&stop);
        let handle = thread::spawn(move || {
            // Busy already while the queue fills up.
            thread::sleep(each);
            while let Ok(request) = rx.recv() {
                if seen.load(Ordering::Acquire) || request == 0 {
                    break;
                }
                thread::sleep(each);
            }
        });
        while tx.try_send(1).is_ok() {}
        let (done, wait) = bounded(1);
        thread::spawn(move || {
            end_worker(&stop, &tx, 0, handle);
            let _ = done.send(());
        });
        wait.recv_timeout(Duration::from_secs(3)).is_ok()
    }

    #[test]
    fn ending_does_not_wait_for_a_full_queue_or_a_program_that_hangs() {
        assert!(ends_in_time(Duration::from_millis(50)), "full queue");
        assert!(ends_in_time(Duration::from_secs(60)), "program that hangs");
    }
}
