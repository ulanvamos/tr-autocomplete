//! Lock-free persistent CPU thread pool with adaptive spinning for sub-microsecond
//! dispatch latency across consecutive `matvec` calls inside a Transformer forward pass
//! and 0% idle CPU between keystrokes.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::gguf::GgmlDtype;

#[derive(Clone, Copy)]
struct Job {
    bytes_ptr: usize,
    bytes_len: usize,
    x_ptr: usize,
    x_len: usize,
    out_ptr: usize,
    out_len: usize,
    row_bytes: usize,
    dtype: GgmlDtype,
}

impl Default for Job {
    fn default() -> Self {
        Self {
            bytes_ptr: 0,
            bytes_len: 0,
            x_ptr: 0,
            x_len: 0,
            out_ptr: 0,
            out_len: 0,
            row_bytes: 0,
            dtype: GgmlDtype::Q8_0,
        }
    }
}

struct SharedPool {
    n_total: usize, // caller + workers
    epoch: AtomicUsize,
    done: AtomicUsize,
    sleepers: AtomicUsize,
    shutdown: AtomicBool,
    job: UnsafeCell<Job>,
    sleep_lock: Mutex<()>,
    cv: Condvar,
}

// SAFETY: `job` is written only by the single thread holding `MatvecPool::call_lock`
// before an `epoch` Release store, and read by workers only after an `epoch` Acquire load
// and before incrementing `done` (which the caller Acquire-waits on before returning).
unsafe impl Sync for SharedPool {}

pub(crate) struct MatvecPool {
    shared: Arc<SharedPool>,
    handles: Vec<JoinHandle<()>>,
    call_lock: Mutex<()>,
}

impl MatvecPool {
    pub(crate) fn new(num_threads: usize) -> Self {
        let n_total = num_threads.clamp(1, 8);
        let shared = Arc::new(SharedPool {
            n_total,
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(Job::default()),
            sleep_lock: Mutex::new(()),
            cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(n_total.saturating_sub(1));
        for worker_idx in 1..n_total {
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("tier15-mv-{worker_idx}"))
                .spawn(move || worker_loop(sh, worker_idx))
                .expect("failed to spawn tier15 matvec worker");
            handles.push(h);
        }

        Self {
            shared,
            handles,
            call_lock: Mutex::new(()),
        }
    }

    /// Executes `matvec_chunk` across `self.shared.n_total` threads with zero mutex
    /// contention during active forward passes.
    pub(crate) fn run_matvec(
        &self,
        bytes: &[u8],
        x: &[f32],
        out: &mut [f32],
        row_bytes: usize,
        dtype: GgmlDtype,
    ) {
        let n_total = self.shared.n_total;
        if n_total <= 1 || out.len() < 384 {
            crate::model::matvec_chunk(bytes, x, out, row_bytes, dtype);
            return;
        }

        let _guard = self.call_lock.lock().unwrap();
        let job = Job {
            bytes_ptr: bytes.as_ptr() as usize,
            bytes_len: bytes.len(),
            x_ptr: x.as_ptr() as usize,
            x_len: x.len(),
            out_ptr: out.as_mut_ptr() as usize,
            out_len: out.len(),
            row_bytes,
            dtype,
        };

        self.shared.done.store(0, Ordering::Relaxed);
        // SAFETY: serialized by `call_lock`, no worker reads `job` until `epoch` increments.
        unsafe {
            *self.shared.job.get() = job;
        }
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);

        // Only touch the Condvar/Mutex if at least one worker actually went to sleep!
        if self.shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _lk = self.shared.sleep_lock.lock().unwrap();
            self.shared.cv.notify_all();
        }

        // Caller thread computes slice 0 concurrently with workers 1..n_total
        run_worker_slice(job, 0, n_total);

        // Wait for all worker threads to complete before returning so borrows remain valid
        let expected = n_total - 1;
        while self.shared.done.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }
}

impl Drop for MatvecPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _lk = self.shared.sleep_lock.lock().unwrap();
            self.shared.epoch.fetch_add(1, Ordering::Release);
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(shared: Arc<SharedPool>, worker_idx: usize) {
    let mut last_epoch = 0usize;
    loop {
        // Adaptive spin (~80-120 us) catches back-to-back matmuls inside one forward pass
        // with ~100 ns latency and zero OS syscalls, then sleeps cleanly on Condvar (0% idle CPU).
        let mut spins = 0u32;
        while shared.epoch.load(Ordering::Acquire) == last_epoch {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < 10_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = shared.sleep_lock.lock().unwrap();
                shared.sleepers.fetch_add(1, Ordering::SeqCst);
                while shared.epoch.load(Ordering::SeqCst) == last_epoch
                    && !shared.shutdown.load(Ordering::Acquire)
                {
                    guard = shared.cv.wait(guard).unwrap();
                }
                shared.sleepers.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        let cur_epoch = shared.epoch.load(Ordering::Acquire);
        if cur_epoch == last_epoch {
            continue;
        }
        last_epoch = cur_epoch;

        // SAFETY: caller published `job` with Release before incrementing `epoch`, and
        // waits for `done == expected` before mutating or releasing the underlying buffers.
        let job = unsafe { *shared.job.get() };
        run_worker_slice(job, worker_idx, shared.n_total);
        shared.done.fetch_add(1, Ordering::Release);
    }
}

fn run_worker_slice(job: Job, idx: usize, n_total: usize) {
    let rows = job.out_len;
    let start = (rows * idx) / n_total;
    let end = (rows * (idx + 1)) / n_total;
    if start >= end {
        return;
    }
    let byte_start = start * job.row_bytes;
    let byte_end = end * job.row_bytes;
    debug_assert!(byte_end <= job.bytes_len);

    // SAFETY: Disjoint row ranges [start..end) across all threads; `run_matvec` synchronizes
    // completion before returning, so all referenced slices remain live for the entire job.
    let bytes_slice = unsafe {
        std::slice::from_raw_parts((job.bytes_ptr as *const u8).add(byte_start), byte_end - byte_start)
    };
    let x_slice = unsafe { std::slice::from_raw_parts(job.x_ptr as *const f32, job.x_len) };
    let out_slice = unsafe {
        std::slice::from_raw_parts_mut((job.out_ptr as *mut f32).add(start), end - start)
    };

    crate::model::matvec_chunk(bytes_slice, x_slice, out_slice, job.row_bytes, job.dtype);
}
