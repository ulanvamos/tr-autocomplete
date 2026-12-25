//! Pure-Rust multi-threaded `Q8_0` / `F16` / `F32` Llama inference engine with:
//! - AVX2+FMA SIMD `Q8_0` matrix-vector kernels (portable scalar fallback on non-AVX2 CPUs)
//! - Persistent incremental KV-cache prefix reuse (only newly typed tokens are evaluated!)
//! - Exact space-prefixed Turkish word masking + multi-token Turkish word completion
//! - Calibrated probability + Shannon entropy + top1-top2 margin gating (low FAR!)
//! - Zero-extra-model 384-dim contextual Turkish RAG embeddings (`embed_text`)

use std::path::Path;
use std::sync::Arc;

use core_types::tr_to_lowercase;

use crate::gguf::{f16_to_f32, GgmlDtype, GgufError, GgufFile};
use crate::pool::MatvecPool;
use crate::tokenizer::BpeTokenizer;

/// Static Llama architecture hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

/// Zero-copy matrix descriptor pointing into the memory-mapped GGUF buffer.
#[derive(Clone, Copy)]
struct MatrixRef {
    offset: usize,
    rows: usize,
    row_bytes: usize,
    dtype: GgmlDtype,
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq: MatrixRef,
    wk: MatrixRef,
    wv: MatrixRef,
    wo: MatrixRef,
    w_gate: MatrixRef,
    w_up: MatrixRef,
    w_down: MatrixRef,
}

/// Immutable, `Send + Sync` loaded Tier-1.5 Llama weights + embedded BPE tokenizer.
pub struct Tier15Model {
    gguf: GgufFile,
    pub config: LlamaConfig,
    pub tokenizer: BpeTokenizer,
    tok_embd: MatrixRef,
    lm_head: MatrixRef,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    rope_cos: Vec<f32>, // [max_seq_len * (head_dim / 2)]
    rope_sin: Vec<f32>, // [max_seq_len * (head_dim / 2)]
    /// Lowercase text and id of every token that starts a word, sorted by text.
    word_index: Vec<(String, u32)>,
    pool: MatvecPool,
}

/// A word, or the beginning of one, that may come next.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub word: String,
    /// Probability among everything that can start a new word here.
    pub prob: f32,
    /// How likely the word ends here; `None` if the model has not been asked.
    pub whole: Option<f32>,
}

/// What the model expects as the next word: a probability for every word its vocabulary starts.
#[derive(Debug, Clone, Default)]
pub struct NextWords {
    /// In the order of [`Tier15Model::word_index`].
    probs: Vec<f32>,
    /// The likeliest beginnings followed further, longer words included.
    followed: Vec<Piece>,
    /// Tokens the model had to read for this answer.
    pub tokens_read: usize,
}

/// What of [`NextWords`] agrees with the letters typed so far.
#[derive(Debug, Clone, Default)]
pub struct Fitting {
    pub pieces: Vec<Piece>,
    /// Probability of everything that fits, listed in `pieces` or not.
    pub all: f32,
    /// Probability of shorter beginnings that may still grow into a word that fits.
    pub shorter: f32,
}

/// Mutable per-session KV cache & reusable scratch buffers (zero heap allocation per step!).
pub struct InferenceState {
    pub cached_tokens: Vec<u32>,
    // Layout: [layer][pos * kv_dim + idx]
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    // Reusable scratch vectors
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    att: Vec<f32>,
    logits: Vec<f32>,
}

impl InferenceState {
    pub fn new(cfg: &LlamaConfig) -> Self {
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let k_cache = (0..cfg.num_layers)
            .map(|_| vec![0.0f32; cfg.max_seq_len * kv_dim])
            .collect();
        let v_cache = (0..cfg.num_layers)
            .map(|_| vec![0.0f32; cfg.max_seq_len * kv_dim])
            .collect();
        Self {
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            k_cache,
            v_cache,
            x: vec![0.0; cfg.hidden_size],
            xb: vec![0.0; cfg.hidden_size],
            xb2: vec![0.0; cfg.hidden_size],
            q: vec![0.0; cfg.num_heads * cfg.head_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            hb: vec![0.0; cfg.intermediate_size],
            hb2: vec![0.0; cfg.intermediate_size],
            att: vec![0.0; cfg.max_seq_len],
            logits: vec![0.0; cfg.vocab_size],
        }
    }

    /// Scores of every token after the last evaluated one.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn clear(&mut self) {
        self.cached_tokens.clear();
    }
}

impl Tier15Model {
    /// Opens a standard `.gguf` Llama model (`Q8_0`, `F16`, or `F32`) via zero-copy `mmap`.
    pub fn open(path: impl AsRef<Path>, num_threads: usize) -> Result<Arc<Self>, GgufError> {
        let gguf = GgufFile::open(path)?;
        let tokenizer = BpeTokenizer::from_gguf(&gguf)?;

        let arch = gguf.meta_str("general.architecture").unwrap_or("llama");
        if arch != "llama" {
            return Err(GgufError::Format(format!(
                "unsupported GGUF architecture '{arch}' (expected 'llama')"
            )));
        }

        let hidden_size = gguf.meta_usize("llama.embedding_length")?;
        let num_layers = gguf.meta_usize("llama.block_count")?;
        let num_heads = gguf.meta_usize("llama.attention.head_count")?;
        let num_kv_heads = gguf
            .meta_usize("llama.attention.head_count_kv")
            .unwrap_or(num_heads);
        let intermediate_size = gguf.meta_usize("llama.feed_forward_length")?;
        let max_seq_len = gguf
            .meta_usize("llama.context_length")
            .unwrap_or(512)
            .min(512);
        let rope_theta = gguf.meta_f32("llama.rope.freq_base").unwrap_or(10_000.0);
        let rms_norm_eps = gguf
            .meta_f32("llama.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-5);
        let head_dim = hidden_size / num_heads;
        let vocab_size = tokenizer.vocab_size;

        let config = LlamaConfig {
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
        };

        let tok_embd = matrix_ref(&gguf, "token_embd.weight", vocab_size, hidden_size)?;
        let lm_head = if gguf.tensors.contains_key("output.weight") {
            matrix_ref(&gguf, "output.weight", vocab_size, hidden_size)?
        } else {
            tok_embd
        };
        let output_norm = gguf.read_f32_vec("output_norm.weight")?;

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(LayerWeights {
                attn_norm: gguf.read_f32_vec(&format!("blk.{l}.attn_norm.weight"))?,
                ffn_norm: gguf.read_f32_vec(&format!("blk.{l}.ffn_norm.weight"))?,
                wq: matrix_ref(&gguf, &format!("blk.{l}.attn_q.weight"), q_dim, hidden_size)?,
                wk: matrix_ref(&gguf, &format!("blk.{l}.attn_k.weight"), kv_dim, hidden_size)?,
                wv: matrix_ref(&gguf, &format!("blk.{l}.attn_v.weight"), kv_dim, hidden_size)?,
                wo: matrix_ref(&gguf, &format!("blk.{l}.attn_output.weight"), hidden_size, q_dim)?,
                w_gate: matrix_ref(
                    &gguf,
                    &format!("blk.{l}.ffn_gate.weight"),
                    intermediate_size,
                    hidden_size,
                )?,
                w_up: matrix_ref(
                    &gguf,
                    &format!("blk.{l}.ffn_up.weight"),
                    intermediate_size,
                    hidden_size,
                )?,
                w_down: matrix_ref(
                    &gguf,
                    &format!("blk.{l}.ffn_down.weight"),
                    hidden_size,
                    intermediate_size,
                )?,
            });
        }

        // Precompute RoPE cos/sin table for all positions 0..max_seq_len
        let half = head_dim / 2;
        let mut rope_cos = vec![0.0f32; max_seq_len * half];
        let mut rope_sin = vec![0.0f32; max_seq_len * half];
        for pos in 0..max_seq_len {
            for k in 0..half {
                let freq = 1.0f32 / rope_theta.powf((2 * k) as f32 / (head_dim as f32));
                let angle = (pos as f32) * freq;
                rope_cos[pos * half + k] = angle.cos();
                rope_sin[pos * half + k] = angle.sin();
            }
        }

        let mut word_index: Vec<(String, u32)> = tokenizer
            .tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_space_word_start)
            .map(|(i, t)| (t.lower_trimmed.clone(), i as u32))
            .collect();
        word_index.sort_unstable();

        let default_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 4))
            .unwrap_or(2);
        let eff_threads = if num_threads == 0 {
            default_threads
        } else {
            num_threads.clamp(1, 8)
        };

        Ok(Arc::new(Self {
            gguf,
            config,
            tokenizer,
            tok_embd,
            lm_head,
            output_norm,
            layers,
            rope_cos,
            rope_sin,
            word_index,
            pool: MatvecPool::new(eff_threads),
        }))
    }

    pub fn new_state(&self) -> InferenceState {
        InferenceState::new(&self.config)
    }

    /// Runs a single Transformer step for `token` at `pos`, updating KV cache in `state`.
    /// When `compute_logits` is `false`, skips the final LM head (fast prompt prefill & embeddings!).
    pub fn forward_token(&self, state: &mut InferenceState, token: u32, pos: usize, compute_logits: bool) {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let head_dim = cfg.head_dim;
        let half = head_dim / 2;
        let kv_mul = cfg.num_heads / cfg.num_kv_heads;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();

        // 1. Token embedding lookup
        self.embed_lookup(token as usize, &mut state.x);

        let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];

        // 2. Transformer layers
        for l in 0..cfg.num_layers {
            let layer = &self.layers[l];

            // Pre-attention RMSNorm
            rmsnorm(&mut state.xb, &state.x, &layer.attn_norm, cfg.rms_norm_eps);

            // Q, K, V projections
            self.matvec(&layer.wq, &state.xb, &mut state.q);
            self.matvec(&layer.wk, &state.xb, &mut state.k);
            self.matvec(&layer.wv, &state.xb, &mut state.v);

            // Interleaved GGUF RoPE on Q and K
            for h in 0..cfg.num_heads {
                let qh = &mut state.q[h * head_dim..(h + 1) * head_dim];
                apply_rope_interleaved(qh, cos_row, sin_row);
            }
            for h in 0..cfg.num_kv_heads {
                let kh = &mut state.k[h * head_dim..(h + 1) * head_dim];
                apply_rope_interleaved(kh, cos_row, sin_row);
            }

            // Write K, V into cache at `pos`
            let cache_off = pos * kv_dim;
            state.k_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&state.k);
            state.v_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&state.v);

            // Multi-head Grouped-Query Attention
            let seq_len = pos + 1;
            let k_layer = &state.k_cache[l];
            let v_layer = &state.v_cache[l];
            for h in 0..cfg.num_heads {
                let qh = &state.q[h * head_dim..(h + 1) * head_dim];
                let kvh = h / kv_mul;
                let kv_off = kvh * head_dim;

                let mut max_score = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &k_layer[t * kv_dim + kv_off..t * kv_dim + kv_off + head_dim];
                    let score = dot_f32(qh, kh) * inv_sqrt_hd;
                    state.att[t] = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                // Softmax over 0..=pos
                let mut sum_exp = 0.0f32;
                for a in &mut state.att[..seq_len] {
                    let e = (*a - max_score).exp();
                    *a = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp.max(1e-12);

                let out_h = &mut state.xb[h * head_dim..(h + 1) * head_dim];
                out_h.fill(0.0);
                for t in 0..seq_len {
                    let w = state.att[t] * inv_sum;
                    let vh = &v_layer[t * kv_dim + kv_off..t * kv_dim + kv_off + head_dim];
                    axpy_f32(out_h, vh, w);
                }
            }

            // Attention output projection + residual
            self.matvec(&layer.wo, &state.xb, &mut state.xb2);
            for i in 0..d {
                state.x[i] += state.xb2[i];
            }

            // Pre-FFN RMSNorm
            rmsnorm(&mut state.xb, &state.x, &layer.ffn_norm, cfg.rms_norm_eps);

            // SwiGLU FFN: down(silu(gate(xb)) * up(xb))
            self.matvec(&layer.w_gate, &state.xb, &mut state.hb);
            self.matvec(&layer.w_up, &state.xb, &mut state.hb2);
            for i in 0..cfg.intermediate_size {
                let g = state.hb[i];
                let silu = g / (1.0 + (-g).exp());
                state.hb[i] = silu * state.hb2[i];
            }
            self.matvec(&layer.w_down, &state.hb, &mut state.xb2);
            for i in 0..d {
                state.x[i] += state.xb2[i];
            }
        }

        // 3. Final RMSNorm
        rmsnorm(&mut state.xb, &state.x, &self.output_norm, cfg.rms_norm_eps);

        // 4. Tied / untied LM head (only when requested)
        if compute_logits {
            self.matvec(&self.lm_head, &state.xb, &mut state.logits);
        }
    }

    /// Evaluates `prompt` using incremental KV-cache prefix reuse (leaving `state.logits` populated
    /// for the final token) and returns `(tokens_evaluated, last_pos)`.
    pub fn eval_prompt_incremental(
        &self,
        state: &mut InferenceState,
        prompt: &str,
    ) -> (usize, usize) {
        // Match GGUF `tokenizer.ggml.add_bos_token = false` & llama-completion parity:
        // TR-Flow-30M autocomplete runs WITHOUT prepending BOS (preventing short-doc copy bias),
        // whereas `embed_text()` prepends BOS and skips pos 0 to match InfoNCE training.
        let mut tokens = self.tokenizer.encode(prompt, false);
        let max_len = self.config.max_seq_len.saturating_sub(8).max(16);
        if tokens.len() > max_len {
            let start = tokens.len() - max_len;
            tokens = tokens[start..].to_vec();
        }
        if tokens.is_empty() {
            tokens.push(self.tokenizer.bos_id);
        }

        // Longest matching prefix with cached_tokens (keep at least 1 token to evaluate for fresh logits)
        let mut common = 0usize;
        let max_common = state.cached_tokens.len().min(tokens.len().saturating_sub(1));
        while common < max_common && state.cached_tokens[common] == tokens[common] {
            common += 1;
        }

        state.cached_tokens.truncate(common);
        let last_idx = tokens.len() - 1;
        let mut evaluated = 0usize;
        for (pos, &tok) in tokens.iter().enumerate().skip(common) {
            let need_logits = pos == last_idx;
            self.forward_token(state, tok, pos, need_logits);
            state.cached_tokens.push(tok);
            evaluated += 1;
        }
        (evaluated, last_idx)
    }

    /// What may come after `prompt`, which ends with a complete word and without the space after it.
    /// The likeliest words are followed `follow` steps further to see how they go on.
    pub fn next_words(&self, state: &mut InferenceState, prompt: &str, follow: usize) -> NextWords {
        let (tokens_read, base_pos) = self.eval_prompt_incremental(state, prompt);
        // Only words can follow the typed space, so only they share the probability.
        let ids = self.word_index.iter().map(|(_, id)| *id as usize);
        let probs = softmax(ids.map(|id| state.logits[id]));

        // (tokens after the prompt, piece), the likeliest one is followed first.
        let mut open: Vec<(Vec<u32>, Piece)> = top_indices(&probs, 8)
            .into_iter()
            .map(|i| {
                let id = self.word_index[i].1;
                let word = self.tokenizer.tokens[id as usize].text.trim_start().to_string();
                (vec![id], Piece { word, prob: probs[i], whole: None })
            })
            .collect();
        let mut followed: Vec<Piece> = Vec::new();
        let mut read: Vec<u32> = Vec::new();
        for _ in 0..follow {
            let Some(best) = (0..open.len()).max_by(|&a, &b| open[a].1.prob.total_cmp(&open[b].1.prob))
            else {
                break;
            };
            let (path, mut piece) = open.swap_remove(best);
            if base_pos + path.len() + 1 >= self.config.max_seq_len {
                break;
            }
            // Positions after the prompt are scratch space: `cached_tokens` does not cover them.
            let same = path.iter().zip(&read).take_while(|(a, b)| a == b).count().min(path.len() - 1);
            for (i, &id) in path.iter().enumerate().skip(same) {
                self.forward_token(state, id, base_pos + 1 + i, i + 1 == path.len());
            }
            read.clone_from(&path);

            let after = softmax(state.logits.iter().copied());
            let mut goes_on = 0.0f32;
            let mut longer: Vec<(usize, f32)> = Vec::new();
            for (id, token) in self.tokenizer.tokens.iter().enumerate() {
                if token.is_word_cont {
                    goes_on += after[id];
                    if after[id] >= 0.05 {
                        longer.push((id, after[id]));
                    }
                }
            }
            let whole = piece.prob * (1.0 - goes_on).clamp(0.0, 1.0);
            let all = piece.prob;
            for (id, p) in longer {
                let mut path = path.clone();
                path.push(id as u32);
                let word = format!("{}{}", piece.word, self.tokenizer.tokens[id].text);
                open.push((path, Piece { word, prob: all * p, whole: None }));
                // Listed on its own from here on.
                piece.prob -= all * p;
            }
            piece.whole = Some((whole / piece.prob.max(1e-9)).clamp(0.0, 1.0));
            followed.push(piece);
        }
        // What was opened but not followed is still known to be a possible longer word.
        followed.extend(open.into_iter().filter(|(path, _)| path.len() > 1).map(|(_, p)| p));
        NextWords { probs, followed, tokens_read }
    }

    /// The likeliest beginnings of the next word that fit the letters `typed` so far, best first.
    #[must_use]
    pub fn pieces(&self, next: &NextWords, typed: &str, limit: usize) -> Fitting {
        let typed = tr_to_lowercase(typed);
        let start = self.word_index.partition_point(|(w, _)| w.as_str() < typed.as_str());
        let end = start
            + self.word_index[start..].partition_point(|(w, _)| w.starts_with(typed.as_str()));
        if next.probs.len() != self.word_index.len() {
            return Fitting::default();
        }

        // A longer word found by following takes its share from the piece it began with.
        let mut out: Vec<Piece> = next
            .followed
            .iter()
            .filter(|p| tr_to_lowercase(&p.word).starts_with(&typed))
            .cloned()
            .collect();
        for i in top_indices(&next.probs[start..end], limit) {
            let (_, id) = &self.word_index[start + i];
            let word = self.tokenizer.tokens[*id as usize].text.trim_start();
            if !out.iter().any(|p| p.word == word) {
                out.push(Piece { word: word.to_string(), prob: next.probs[start + i], whole: None });
            }
        }
        let mut shorter = 0.0f32;
        for (at, _) in typed.char_indices().skip(1).chain([(typed.len(), ' ')]) {
            let key = &typed[..at];
            let from = self.word_index.partition_point(|(w, _)| w.as_str() < key);
            for (i, (w, _)) in self.word_index[from..].iter().enumerate() {
                if w != key {
                    break;
                }
                shorter += next.probs[from + i];
            }
        }
        out.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        Fitting { pieces: out, all: next.probs[start..end].iter().sum(), shorter }
    }

    /// Computes a unit-L2 normalized `hidden_size`-dim (384-dim) Turkish semantic embedding
    /// from the SAME 30M model (skipping the LM head, using a dedicated temporary state so the
    /// active typing KV cache is never disturbed!).
    pub fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut st = self.new_state();
        let mut tokens = self.tokenizer.encode(text, true);
        let max_len = self.config.max_seq_len.min(192);
        if tokens.len() > max_len {
            tokens.truncate(max_len);
        }
        let d = self.config.hidden_size;
        let mut mean = vec![0.0f32; d];
        let mut count = 0usize;

        for (pos, &tok) in tokens.iter().enumerate() {
            self.forward_token(&mut st, tok, pos, false);
            // Skip BOS token (pos == 0) when text has >= 2 tokens
            if pos > 0 || tokens.len() == 1 {
                for i in 0..d {
                    mean[i] += st.xb[i];
                }
                count += 1;
            }
        }

        if count > 0 {
            let inv = 1.0f32 / (count as f32);
            let mut norm2 = 0.0f32;
            for v in &mut mean {
                *v *= inv;
                norm2 += *v * *v;
            }
            let inv_norm = 1.0f32 / norm2.sqrt().max(1e-12);
            for v in &mut mean {
                *v *= inv_norm;
            }
        }
        mean
    }

    fn embed_lookup(&self, row: usize, out: &mut [f32]) {
        let m = self.tok_embd;
        let row_idx = row.min(m.rows - 1);
        let bytes = self.matrix_bytes(m);
        let row_slice = &bytes[row_idx * m.row_bytes..(row_idx + 1) * m.row_bytes];
        match m.dtype {
            GgmlDtype::F32 => {
                for (dst, chunk) in out.iter_mut().zip(row_slice.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            GgmlDtype::F16 => {
                for (dst, chunk) in out.iter_mut().zip(row_slice.chunks_exact(2)) {
                    *dst = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            GgmlDtype::Q8_0 => {
                for (blk_idx, blk) in row_slice.chunks_exact(34).enumerate() {
                    let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let base = blk_idx * 32;
                    for j in 0..32 {
                        out[base + j] = (blk[2 + j] as i8) as f32 * scale;
                    }
                }
            }
        }
    }

    #[inline]
    fn matrix_bytes(&self, m: MatrixRef) -> &[u8] {
        // Direct slice from GGUF mmap via helper on GgufFile
        self.gguf.raw_slice(m.offset, m.rows * m.row_bytes)
    }

    /// Multi-threaded SIMD matrix-vector multiply: `out[r] = dot(W[r, :], x)`.
    fn matvec(&self, m: &MatrixRef, x: &[f32], out: &mut [f32]) {
        self.pool.run_matvec(self.matrix_bytes(*m), x, out, m.row_bytes, m.dtype);
    }
}

pub(crate) fn matvec_chunk(
    bytes: &[u8],
    x: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    dtype: GgmlDtype,
) {
    match dtype {
        GgmlDtype::Q8_0 => {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() {
                    // SAFETY: the CPU features were just checked; rows hold `x.len() / 32` blocks.
                    unsafe { matvec_q8_0_avx2(bytes, x, out, row_bytes) };
                    return;
                }
            }
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                *dst = dot_q8_0_f32_scalar(row, x);
            }
        }
        GgmlDtype::F16 => {
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0.0f32;
                for (i, ch) in row.chunks_exact(2).enumerate() {
                    acc += f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])) * x[i];
                }
                *dst = acc;
            }
        }
        GgmlDtype::F32 => {
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0.0f32;
                for (i, ch) in row.chunks_exact(4).enumerate() {
                    acc += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * x[i];
                }
                *dst = acc;
            }
        }
    }
}

#[inline]
fn dot_q8_0_f32_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b_idx, blk) in row.chunks_exact(34).enumerate() {
        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let xb = &x[b_idx * 32..b_idx * 32 + 32];
        let mut bsum = 0.0f32;
        for j in 0..32 {
            bsum += (blk[2 + j] as i8) as f32 * xb[j];
        }
        sum += bsum * scale;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

/// `out[r] = dot(row r, x)` for 8-bit weights and full-precision `x`.
///
/// # Safety
/// Needs AVX2, FMA and F16C; `bytes` holds `out.len()` rows of `x.len() / 32` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_q8_0_avx2(bytes: &[u8], x: &[f32], out: &mut [f32], row_bytes: usize) {
    use std::arch::x86_64::*;

    let blocks = x.len() / 32;
    assert!(row_bytes >= blocks * 34 && bytes.len() >= out.len() * row_bytes);
    for (r, dst) in out.iter_mut().enumerate() {
        let mut p = bytes.as_ptr().add(r * row_bytes);
        let mut xp = x.as_ptr();
        // Two sums, so that one multiply-add does not have to wait for the last.
        let mut acc = [_mm256_setzero_ps(); 2];
        for b in 0..blocks {
            let scale = u16::from_le_bytes([*p, *p.add(1)]);
            let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(scale))));
            let w = p.add(2);
            let part = |i: usize| {
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(w.add(i * 8) as *const __m128i)))
            };
            let a = _mm256_mul_ps(part(0), _mm256_loadu_ps(xp));
            let c = _mm256_mul_ps(part(1), _mm256_loadu_ps(xp.add(8)));
            let a = _mm256_fmadd_ps(part(2), _mm256_loadu_ps(xp.add(16)), a);
            let c = _mm256_fmadd_ps(part(3), _mm256_loadu_ps(xp.add(24)), c);
            acc[b & 1] = _mm256_fmadd_ps(_mm256_add_ps(a, c), scale, acc[b & 1]);
            p = p.add(34);
            xp = xp.add(32);
        }
        *dst = hsum256_ps(_mm256_add_ps(acc[0], acc[1]));
    }
}

fn matrix_ref(
    gguf: &GgufFile,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<MatrixRef, GgufError> {
    let info = gguf.tensor_info(name)?;
    if info.dims.len() < 2
        || info.dims[0] != expected_cols
        || info.dims[1] != expected_rows
        || info.dims[2..].iter().any(|&d| d != 1)
    {
        return Err(GgufError::Format(format!(
            "tensor '{name}' dims {:?} != expected [{expected_cols}, {expected_rows}]",
            info.dims
        )));
    }
    let (block_bytes, block_elems) = info.dtype.block_layout();
    let row_bytes = (expected_cols / block_elems) * block_bytes;
    Ok(MatrixRef {
        offset: info.data_offset,
        rows: expected_rows,
        row_bytes,
        dtype: info.dtype,
    })
}

#[inline]
fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline]
fn apply_rope_interleaved(head: &mut [f32], cos_row: &[f32], sin_row: &[f32]) {
    let half = cos_row.len();
    for k in 0..half {
        let x0 = head[2 * k];
        let x1 = head[2 * k + 1];
        let c = cos_row[k];
        let s = sin_row[k];
        head[2 * k] = x0 * c - x1 * s;
        head[2 * k + 1] = x0 * s + x1 * c;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // Eight separate sums let the compiler use vector instructions.
    let mut sums = [0.0f32; 8];
    let (a, b) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = a.remainder().iter().zip(b.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in a.zip(b) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum::<f32>() + rest
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32) {
    for i in 0..dst.len() {
        dst[i] += src[i] * w;
    }
}

fn softmax(logits: impl Iterator<Item = f32> + Clone) -> Vec<f32> {
    let max = logits.clone().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = logits.map(|v| (v - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    out.iter_mut().for_each(|p| *p /= sum);
    out
}

/// Positions of the `n` greatest values, greatest first.
fn top_indices(values: &[f32], n: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    let by_value = |a: &usize, b: &usize| values[*b].total_cmp(&values[*a]);
    if n == 0 {
        return Vec::new();
    }
    if idx.len() > n {
        idx.select_nth_unstable_by(n - 1, by_value);
        idx.truncate(n);
    }
    idx.sort_unstable_by(by_value);
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_avx2_matches_scalar_including_i8_min() {
        let n_blocks = 4usize;
        let dim = n_blocks * 32;
        let row_bytes = n_blocks * 34;
        let rows = 5usize;
        let mut bytes = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..n_blocks {
                let off = r * row_bytes + b * 34;
                // f16 for 0.0625 = 0x2C00
                bytes[off] = 0x00;
                bytes[off + 1] = 0x2C;
                for j in 0..32 {
                    let q: i8 = if (r + b + j) % 17 == 0 {
                        -128
                    } else {
                        (((r * 31 + b * 13 + j * 7) % 255) as i32 - 127) as i8
                    };
                    bytes[off + 2 + j] = q as u8;
                }
            }
        }
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
        let mut out_simd = vec![0.0f32; rows];
        matvec_chunk(&bytes, &x, &mut out_simd, row_bytes, GgmlDtype::Q8_0);

        for r in 0..rows {
            let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
            let ref_v = dot_q8_0_f32_scalar(row, &x);
            let err = (out_simd[r] - ref_v).abs();
            assert!(
                err < 1e-4 * ref_v.abs().max(1.0),
                "row {r}: simd={} ref={} err={}",
                out_simd[r],
                ref_v,
                err
            );
        }
    }
}
