//! Lock-free persistent CPU thread pool with cache-line-padded atomics, adaptive spinning,
//! and fused multi-matrix dispatch (QKV, Gate+Up+SwiGLU, Subset LM-head) for sub-microsecond
//! dispatch latency inside a Transformer forward pass and 0% idle CPU between keystrokes.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::gguf::GgmlDtype;
use crate::model::{matvec_chunk_q8_or_f32, matvec_subset_q8_or_f32, silu_mul_in_place};

#[repr(align(64))]
struct CachePadded<T>(T);

#[derive(Clone, Copy)]
enum Job {
    Empty,
    Single {
        bytes_ptr: usize,
        bytes_len: usize,
        x_ptr: usize,
        x_len: usize,
        qx_ptr: usize,
        xs_ptr: usize,
        qx_blocks: usize,
        out_ptr: usize,
        out_len: usize,
        row_bytes: usize,
        dtype: GgmlDtype,
    },
    /// Fused Q + K + V projection sharing the exact same quantized input `x`.
    Qkv {
        wq_ptr: usize,
        wq_len: usize,
        q_rows: usize,
        q_out_ptr: usize,
        wk_ptr: usize,
        wk_len: usize,
        k_rows: usize,
        k_out_ptr: usize,
        wv_ptr: usize,
        wv_len: usize,
        v_rows: usize,
        v_out_ptr: usize,
        x_ptr: usize,
        x_len: usize,
        qx_ptr: usize,
        xs_ptr: usize,
        qx_blocks: usize,
        row_bytes: usize,
        dtype: GgmlDtype,
    },
    /// Fused Gate + Up projection + in-place SwiGLU (`hb[r] = silu(gate[r]) * up[r]`).
    GateUpSwiglu {
        w_gate_ptr: usize,
        w_gate_len: usize,
        w_up_ptr: usize,
        w_up_len: usize,
        x_ptr: usize,
        x_len: usize,
        qx_ptr: usize,
        xs_ptr: usize,
        qx_blocks: usize,
        hb_ptr: usize,
        hb2_ptr: usize,
        rows: usize,
        row_bytes: usize,
        dtype: GgmlDtype,
    },
    /// Sparse subset of rows (e.g., `word_index` rows of `lm_head`).
    Subset {
        bytes_ptr: usize,
        bytes_len: usize,
        row_ids_ptr: usize,
        row_ids_len: usize,
        x_ptr: usize,
        x_len: usize,
        qx_ptr: usize,
        xs_ptr: usize,
        qx_blocks: usize,
        out_ptr: usize,
        row_bytes: usize,
        dtype: GgmlDtype,
    },
}

struct SharedPool {
    n_total: usize, // caller + workers
    epoch: CachePadded<AtomicUsize>,
    done: CachePadded<AtomicUsize>,
    sleepers: CachePadded<AtomicUsize>,
    shutdown: CachePadded<AtomicBool>,
    job: CachePadded<UnsafeCell<Job>>,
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
            epoch: CachePadded(AtomicUsize::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
            sleepers: CachePadded(AtomicUsize::new(0)),
            shutdown: CachePadded(AtomicBool::new(false)),
            job: CachePadded(UnsafeCell::new(Job::Empty)),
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

    #[inline]
    fn dispatch(&self, job: Job) {
        let n_total = self.shared.n_total;
        let _guard = self.call_lock.lock().unwrap();
        self.shared.done.0.store(0, Ordering::Relaxed);
        // SAFETY: serialized by `call_lock`, no worker reads `job` until `epoch` increments.
        unsafe {
            *self.shared.job.0.get() = job;
        }
        self.shared.epoch.0.fetch_add(1, Ordering::SeqCst);

        // Only touch the Condvar/Mutex if at least one worker actually went to sleep.
        if self.shared.sleepers.0.load(Ordering::SeqCst) > 0 {
            let _lk = self.shared.sleep_lock.lock().unwrap();
            self.shared.cv.notify_all();
        }

        // Caller computes slice 0 concurrently with workers 1..n_total.
        run_worker_slice(job, 0, n_total);

        let expected = n_total - 1;
        let mut spins = 0u32;
        while self.shared.done.0.load(Ordering::Acquire) < expected {
            if spins < 50_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
                spins = 49_000;
            }
        }
    }

    #[allow(clippy::too_many_arguments)] // One matrix product, called from a single place.
    pub(crate) fn run_matvec(
        &self,
        bytes: &[u8],
        x: &[f32],
        qx: &[i8],
        x_scales: &[f32],
        out: &mut [f32],
        row_bytes: usize,
        dtype: GgmlDtype,
    ) {
        let n_total = self.shared.n_total;
        if n_total <= 1 || out.len() * row_bytes < 64 * 1024 {
            matvec_chunk_q8_or_f32(bytes, x, qx, x_scales, out, row_bytes, dtype);
            return;
        }
        self.dispatch(Job::Single {
            bytes_ptr: bytes.as_ptr() as usize,
            bytes_len: bytes.len(),
            x_ptr: x.as_ptr() as usize,
            x_len: x.len(),
            qx_ptr: qx.as_ptr() as usize,
            xs_ptr: x_scales.as_ptr() as usize,
            qx_blocks: x_scales.len(),
            out_ptr: out.as_mut_ptr() as usize,
            out_len: out.len(),
            row_bytes,
            dtype,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_qkv(
        &self,
        wq: &[u8],
        wk: &[u8],
        wv: &[u8],
        x: &[f32],
        qx: &[i8],
        x_scales: &[f32],
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
        row_bytes: usize,
        dtype: GgmlDtype,
    ) {
        let n_total = self.shared.n_total;
        let total_bytes = (q_out.len() + k_out.len() + v_out.len()) * row_bytes;
        if n_total <= 1 || total_bytes < 64 * 1024 {
            matvec_chunk_q8_or_f32(wq, x, qx, x_scales, q_out, row_bytes, dtype);
            matvec_chunk_q8_or_f32(wk, x, qx, x_scales, k_out, row_bytes, dtype);
            matvec_chunk_q8_or_f32(wv, x, qx, x_scales, v_out, row_bytes, dtype);
            return;
        }
        self.dispatch(Job::Qkv {
            wq_ptr: wq.as_ptr() as usize,
            wq_len: wq.len(),
            q_rows: q_out.len(),
            q_out_ptr: q_out.as_mut_ptr() as usize,
            wk_ptr: wk.as_ptr() as usize,
            wk_len: wk.len(),
            k_rows: k_out.len(),
            k_out_ptr: k_out.as_mut_ptr() as usize,
            wv_ptr: wv.as_ptr() as usize,
            wv_len: wv.len(),
            v_rows: v_out.len(),
            v_out_ptr: v_out.as_mut_ptr() as usize,
            x_ptr: x.as_ptr() as usize,
            x_len: x.len(),
            qx_ptr: qx.as_ptr() as usize,
            xs_ptr: x_scales.as_ptr() as usize,
            qx_blocks: x_scales.len(),
            row_bytes,
            dtype,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_gate_up_swiglu(
        &self,
        w_gate: &[u8],
        w_up: &[u8],
        x: &[f32],
        qx: &[i8],
        x_scales: &[f32],
        hb: &mut [f32],
        hb2: &mut [f32],
        row_bytes: usize,
        dtype: GgmlDtype,
    ) {
        let n_total = self.shared.n_total;
        let rows = hb.len();
        if n_total <= 1 || rows * row_bytes * 2 < 64 * 1024 {
            matvec_chunk_q8_or_f32(w_gate, x, qx, x_scales, hb, row_bytes, dtype);
            matvec_chunk_q8_or_f32(w_up, x, qx, x_scales, hb2, row_bytes, dtype);
            silu_mul_in_place(hb, hb2);
            return;
        }
        self.dispatch(Job::GateUpSwiglu {
            w_gate_ptr: w_gate.as_ptr() as usize,
            w_gate_len: w_gate.len(),
            w_up_ptr: w_up.as_ptr() as usize,
            w_up_len: w_up.len(),
            x_ptr: x.as_ptr() as usize,
            x_len: x.len(),
            qx_ptr: qx.as_ptr() as usize,
            xs_ptr: x_scales.as_ptr() as usize,
            qx_blocks: x_scales.len(),
            hb_ptr: hb.as_mut_ptr() as usize,
            hb2_ptr: hb2.as_mut_ptr() as usize,
            rows,
            row_bytes,
            dtype,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_matvec_subset(
        &self,
        bytes: &[u8],
        row_ids: &[u32],
        x: &[f32],
        qx: &[i8],
        x_scales: &[f32],
        out: &mut [f32],
        row_bytes: usize,
        dtype: GgmlDtype,
    ) {
        debug_assert_eq!(row_ids.len(), out.len());
        let n_total = self.shared.n_total;
        if n_total <= 1 || row_ids.len() * row_bytes < 64 * 1024 {
            matvec_subset_q8_or_f32(bytes, row_ids, x, qx, x_scales, out, row_bytes, dtype);
            return;
        }
        self.dispatch(Job::Subset {
            bytes_ptr: bytes.as_ptr() as usize,
            bytes_len: bytes.len(),
            row_ids_ptr: row_ids.as_ptr() as usize,
            row_ids_len: row_ids.len(),
            x_ptr: x.as_ptr() as usize,
            x_len: x.len(),
            qx_ptr: qx.as_ptr() as usize,
            xs_ptr: x_scales.as_ptr() as usize,
            qx_blocks: x_scales.len(),
            out_ptr: out.as_mut_ptr() as usize,
            row_bytes,
            dtype,
        });
    }
}

impl Drop for MatvecPool {
    fn drop(&mut self) {
        self.shared.shutdown.0.store(true, Ordering::Release);
        {
            let _lk = self.shared.sleep_lock.lock().unwrap();
            self.shared.epoch.0.fetch_add(1, Ordering::Release);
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
        // Adaptive spin (~150-250 us) catches all back-to-back matmuls inside one forward pass
        // with ~100 ns latency and zero OS syscalls, then sleeps cleanly on Condvar (0% idle CPU).
        let mut spins = 0u32;
        while shared.epoch.0.load(Ordering::Acquire) == last_epoch {
            if shared.shutdown.0.load(Ordering::Acquire) {
                return;
            }
            if spins < 50_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = shared.sleep_lock.lock().unwrap();
                shared.sleepers.0.fetch_add(1, Ordering::SeqCst);
                while shared.epoch.0.load(Ordering::SeqCst) == last_epoch
                    && !shared.shutdown.0.load(Ordering::Acquire)
                {
                    guard = shared.cv.wait(guard).unwrap();
                }
                shared.sleepers.0.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }

        if shared.shutdown.0.load(Ordering::Acquire) {
            return;
        }

        let cur_epoch = shared.epoch.0.load(Ordering::Acquire);
        if cur_epoch == last_epoch {
            continue;
        }
        last_epoch = cur_epoch;

        // SAFETY: caller published `job` with Release before incrementing `epoch`, and
        // waits for `done == expected` before mutating or releasing the underlying buffers.
        let job = unsafe { *shared.job.0.get() };
        run_worker_slice(job, worker_idx, shared.n_total);
        shared.done.0.fetch_add(1, Ordering::Release);
    }
}

fn run_worker_slice(job: Job, idx: usize, n_total: usize) {
    match job {
        Job::Empty => {}
        Job::Single {
            bytes_ptr,
            bytes_len,
            x_ptr,
            x_len,
            qx_ptr,
            xs_ptr,
            qx_blocks,
            out_ptr,
            out_len,
            row_bytes,
            dtype,
        } => {
            let start = (out_len * idx) / n_total;
            let end = (out_len * (idx + 1)) / n_total;
            if start >= end {
                return;
            }
            let byte_start = start * row_bytes;
            let byte_end = end * row_bytes;
            debug_assert!(byte_end <= bytes_len);
            unsafe {
                let bytes = std::slice::from_raw_parts(
                    (bytes_ptr as *const u8).add(byte_start),
                    byte_end - byte_start,
                );
                let x = std::slice::from_raw_parts(x_ptr as *const f32, x_len);
                let qx = std::slice::from_raw_parts(qx_ptr as *const i8, qx_blocks * 32);
                let xs = std::slice::from_raw_parts(xs_ptr as *const f32, qx_blocks);
                let out = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start);
                matvec_chunk_q8_or_f32(bytes, x, qx, xs, out, row_bytes, dtype);
            }
        }
        Job::Qkv {
            wq_ptr,
            wq_len,
            q_rows,
            q_out_ptr,
            wk_ptr,
            wk_len,
            k_rows,
            k_out_ptr,
            wv_ptr,
            wv_len,
            v_rows,
            v_out_ptr,
            x_ptr,
            x_len,
            qx_ptr,
            xs_ptr,
            qx_blocks,
            row_bytes,
            dtype,
        } => {
            let total_rows = q_rows + k_rows + v_rows;
            let g_start = (total_rows * idx) / n_total;
            let g_end = (total_rows * (idx + 1)) / n_total;
            if g_start >= g_end {
                return;
            }
            unsafe {
                let x = std::slice::from_raw_parts(x_ptr as *const f32, x_len);
                let qx = std::slice::from_raw_parts(qx_ptr as *const i8, qx_blocks * 32);
                let xs = std::slice::from_raw_parts(xs_ptr as *const f32, qx_blocks);

                let run_part = |base_row: usize,
                                rows: usize,
                                w_ptr: usize,
                                w_len: usize,
                                o_ptr: usize| {
                    let s = g_start.max(base_row);
                    let e = g_end.min(base_row + rows);
                    if s < e {
                        let ls = s - base_row;
                        let le = e - base_row;
                        let bs = ls * row_bytes;
                        let be = le * row_bytes;
                        debug_assert!(be <= w_len);
                        let bytes = std::slice::from_raw_parts((w_ptr as *const u8).add(bs), be - bs);
                        let out = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(ls), le - ls);
                        matvec_chunk_q8_or_f32(bytes, x, qx, xs, out, row_bytes, dtype);
                    }
                };
                run_part(0, q_rows, wq_ptr, wq_len, q_out_ptr);
                run_part(q_rows, k_rows, wk_ptr, wk_len, k_out_ptr);
                run_part(q_rows + k_rows, v_rows, wv_ptr, wv_len, v_out_ptr);
            }
        }
        Job::GateUpSwiglu {
            w_gate_ptr,
            w_gate_len,
            w_up_ptr,
            w_up_len,
            x_ptr,
            x_len,
            qx_ptr,
            xs_ptr,
            qx_blocks,
            hb_ptr,
            hb2_ptr,
            rows,
            row_bytes,
            dtype,
        } => {
            let start = (rows * idx) / n_total;
            let end = (rows * (idx + 1)) / n_total;
            if start >= end {
                return;
            }
            let bs = start * row_bytes;
            let be = end * row_bytes;
            debug_assert!(be <= w_gate_len && be <= w_up_len);
            unsafe {
                let x = std::slice::from_raw_parts(x_ptr as *const f32, x_len);
                let qx = std::slice::from_raw_parts(qx_ptr as *const i8, qx_blocks * 32);
                let xs = std::slice::from_raw_parts(xs_ptr as *const f32, qx_blocks);
                let gate_bytes =
                    std::slice::from_raw_parts((w_gate_ptr as *const u8).add(bs), be - bs);
                let up_bytes = std::slice::from_raw_parts((w_up_ptr as *const u8).add(bs), be - bs);
                let hb = std::slice::from_raw_parts_mut((hb_ptr as *mut f32).add(start), end - start);
                let hb2 =
                    std::slice::from_raw_parts_mut((hb2_ptr as *mut f32).add(start), end - start);
                matvec_chunk_q8_or_f32(gate_bytes, x, qx, xs, hb, row_bytes, dtype);
                matvec_chunk_q8_or_f32(up_bytes, x, qx, xs, hb2, row_bytes, dtype);
                silu_mul_in_place(hb, hb2);
            }
        }
        Job::Subset {
            bytes_ptr,
            bytes_len,
            row_ids_ptr,
            row_ids_len,
            x_ptr,
            x_len,
            qx_ptr,
            xs_ptr,
            qx_blocks,
            out_ptr,
            row_bytes,
            dtype,
        } => {
            let start = (row_ids_len * idx) / n_total;
            let end = (row_ids_len * (idx + 1)) / n_total;
            if start >= end {
                return;
            }
            unsafe {
                let bytes = std::slice::from_raw_parts(bytes_ptr as *const u8, bytes_len);
                let ids = std::slice::from_raw_parts(
                    (row_ids_ptr as *const u32).add(start),
                    end - start,
                );
                let x = std::slice::from_raw_parts(x_ptr as *const f32, x_len);
                let qx = std::slice::from_raw_parts(qx_ptr as *const i8, qx_blocks * 32);
                let xs = std::slice::from_raw_parts(xs_ptr as *const f32, qx_blocks);
                let out = std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start);
                matvec_subset_q8_or_f32(bytes, ids, x, qx, xs, out, row_bytes, dtype);
            }
        }
    }
}
