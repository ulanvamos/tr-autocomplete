//! Writing to disk without making the keyboard wait.

use std::sync::Mutex;
use std::thread::JoinHandle;

/// Runs one write at a time on a thread of its own. Dropping it waits for the last one.
#[derive(Debug, Default)]
pub struct BackgroundWrite(Mutex<Option<JoinHandle<()>>>);

impl BackgroundWrite {
    /// `true` while a write is going on.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.0
            .lock()
            .is_ok_and(|running| running.as_ref().is_some_and(|thread| !thread.is_finished()))
    }

    /// Starts `write` after the one before it has ended. Returns `false` if no thread could be
    /// started; `write` has not run then.
    #[must_use]
    pub fn start(&self, write: impl FnOnce() + Send + 'static) -> bool {
        self.wait();
        let thread = std::thread::Builder::new().name("trflow-save".into()).spawn(write).ok();
        let started = thread.is_some();
        if let Ok(mut running) = self.0.lock() {
            *running = thread;
        }
        started
    }

    /// Waits until nothing is being written any more. Whoever writes, deletes or reads the same
    /// file directly calls this first, or an older state could land on top.
    pub fn wait(&self) {
        let running = self.0.lock().ok().and_then(|mut running| running.take());
        if let Some(thread) = running {
            let _ = thread.join();
        }
    }
}

impl Drop for BackgroundWrite {
    fn drop(&mut self) {
        self.wait();
    }
}
