//! Pure-Rust multi-threaded `Q8_0` / `F16` / `F32` Llama inference engine with:
//! - AVX2+FMA+F16C 4-row-blocked `Q8_0 × Q8_0` integer SIMD matvec kernels (portable scalar fallback)
//! - Fused QKV, Gate+Up+SwiGLU, and `word_index`-subset LM-head parallel dispatch
//! - Persistent incremental KV-cache prefix reuse (only newly typed tokens are evaluated!)
//! - Exact space-prefixed Turkish word masking + multi-token Turkish word completion
//! - Zero-extra-model 384-dim contextual Turkish RAG embeddings (`embed_text`)

use std::path::Path;
use std::sync::Arc;

use core_types::tr_to_lowercase;

use crate::gguf::{f16_to_f32, GgmlDtype, GgufError, GgufFile};
use crate::memory::ContextualWordMemory;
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
    /// Contiguous token IDs matching `word_index` order (for subset LM-head matvec).
    word_index_ids: Vec<u32>,
    /// Contiguous token IDs where `token.is_word_cont == true`.
    word_cont_ids: Vec<u32>,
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
    /// Pre-lowercased key + the likeliest beginnings followed further, longer words included.
    followed: Vec<(String, Piece)>,
    /// Tokens the model had to read for this answer.
    pub tokens_read: usize,
    /// Unit-L2 normalized final RMSNorm hidden state (`hidden_size`-dim) right before `lm_head`,
    /// captured for free during `next_words()` for kNN-LM contextual word memory lookup & learning.
    pub context_hidden: Vec<f32>,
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
    // Pre-allocated buffers for Q8_0 activation quantization and zero-alloc softmax
    qx: Vec<i8>,
    qx_scales: Vec<f32>,
    exp_buf: Vec<f32>,
}

impl InferenceState {
    pub fn new(cfg: &LlamaConfig) -> Self {
        Self::new_compact(cfg, cfg.max_seq_len, true)
    }

    fn new_compact(cfg: &LlamaConfig, seq_cap: usize, need_logits: bool) -> Self {
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let k_cache = (0..cfg.num_layers)
            .map(|_| vec![0.0f32; seq_cap * kv_dim])
            .collect();
        let v_cache = (0..cfg.num_layers)
            .map(|_| vec![0.0f32; seq_cap * kv_dim])
            .collect();
        let max_q_dim = cfg.hidden_size.max(cfg.intermediate_size);
        let logits_len = if need_logits { cfg.vocab_size } else { 0 };
        Self {
            cached_tokens: Vec::with_capacity(seq_cap),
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
            att: vec![0.0; seq_cap],
            logits: vec![0.0; logits_len],
            qx: vec![0i8; max_q_dim],
            qx_scales: vec![0.0f32; max_q_dim / 32],
            exp_buf: vec![0.0; logits_len],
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

#[derive(Clone, Copy)]
enum LogitsMode<'a> {
    None,
    Full,
    Subset(&'a [u32]),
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
        let word_index_ids: Vec<u32> = word_index.iter().map(|(_, id)| *id).collect();
        let word_cont_ids: Vec<u32> = tokenizer
            .tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_word_cont)
            .map(|(i, _)| i as u32)
            .collect();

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
            word_index_ids,
            word_cont_ids,
            pool: MatvecPool::new(eff_threads),
        }))
    }

    pub fn new_state(&self) -> InferenceState {
        InferenceState::new(&self.config)
    }

    /// Runs a single Transformer step for `token` at `pos`, updating KV cache in `state`.
    /// When `compute_logits` is `false`, skips the final LM head (fast prompt prefill & embeddings!).
    pub fn forward_token(
        &self,
        state: &mut InferenceState,
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) {
        let mode = if compute_logits {
            LogitsMode::Full
        } else {
            LogitsMode::None
        };
        self.forward_token_mode(state, token, pos, mode);
    }

    fn forward_token_mode(
        &self,
        state: &mut InferenceState,
        token: u32,
        pos: usize,
        logits_mode: LogitsMode<'_>,
    ) {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let head_dim = cfg.head_dim;
        let half = head_dim / 2;
        let kv_mul = cfg.num_heads / cfg.num_kv_heads;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
        let d_blocks = d / 32;
        let inter_blocks = inter / 32;

        // 1. Token embedding lookup
        self.embed_lookup(token as usize, &mut state.x);

        let cos_row = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin_row = &self.rope_sin[pos * half..(pos + 1) * half];

        // 2. Transformer layers
        for l in 0..cfg.num_layers {
            let layer = &self.layers[l];

            // Pre-attention RMSNorm
            rmsnorm(&mut state.xb, &state.x, &layer.attn_norm, cfg.rms_norm_eps);

            // Fused Q, K, V projections (single activation quantize + single barrier!)
            if layer.wq.dtype == GgmlDtype::Q8_0
                && layer.wk.dtype == GgmlDtype::Q8_0
                && layer.wv.dtype == GgmlDtype::Q8_0
                && layer.wq.row_bytes == layer.wk.row_bytes
                && layer.wq.row_bytes == layer.wv.row_bytes
            {
                quantize_x_q8_0(
                    &state.xb,
                    &mut state.qx[..d],
                    &mut state.qx_scales[..d_blocks],
                );
                self.pool.run_qkv(
                    self.matrix_bytes(layer.wq),
                    self.matrix_bytes(layer.wk),
                    self.matrix_bytes(layer.wv),
                    &state.xb,
                    &state.qx[..d],
                    &state.qx_scales[..d_blocks],
                    &mut state.q,
                    &mut state.k,
                    &mut state.v,
                    layer.wq.row_bytes,
                    layer.wq.dtype,
                );
            } else {
                self.matvec_with_q(&layer.wq, &state.xb, &mut state.qx[..d], &mut state.qx_scales[..d_blocks], &mut state.q);
                self.matvec_with_q(&layer.wk, &state.xb, &mut state.qx[..d], &mut state.qx_scales[..d_blocks], &mut state.k);
                self.matvec_with_q(&layer.wv, &state.xb, &mut state.qx[..d], &mut state.qx_scales[..d_blocks], &mut state.v);
            }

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
                let sum_exp = exp_sub_max_in_place(&mut state.att[..seq_len], max_score);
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
            self.matvec_with_q(
                &layer.wo,
                &state.xb,
                &mut state.qx[..d],
                &mut state.qx_scales[..d_blocks],
                &mut state.xb2,
            );
            vec_add_in_place(&mut state.x, &state.xb2);

            // Pre-FFN RMSNorm
            rmsnorm(&mut state.xb, &state.x, &layer.ffn_norm, cfg.rms_norm_eps);

            // Fused SwiGLU FFN: gate(xb) & up(xb) + silu(gate) * up in one parallel dispatch!
            if layer.w_gate.dtype == layer.w_up.dtype && layer.w_gate.row_bytes == layer.w_up.row_bytes
            {
                if layer.w_gate.dtype == GgmlDtype::Q8_0 {
                    quantize_x_q8_0(
                        &state.xb,
                        &mut state.qx[..d],
                        &mut state.qx_scales[..d_blocks],
                    );
                }
                self.pool.run_gate_up_swiglu(
                    self.matrix_bytes(layer.w_gate),
                    self.matrix_bytes(layer.w_up),
                    &state.xb,
                    &state.qx[..d],
                    &state.qx_scales[..d_blocks],
                    &mut state.hb,
                    &mut state.hb2,
                    layer.w_gate.row_bytes,
                    layer.w_gate.dtype,
                );
            } else {
                self.matvec_with_q(&layer.w_gate, &state.xb, &mut state.qx[..d], &mut state.qx_scales[..d_blocks], &mut state.hb);
                self.matvec_with_q(&layer.w_up, &state.xb, &mut state.qx[..d], &mut state.qx_scales[..d_blocks], &mut state.hb2);
                silu_mul_in_place(&mut state.hb, &state.hb2);
            }

            self.matvec_with_q(
                &layer.w_down,
                &state.hb,
                &mut state.qx[..inter],
                &mut state.qx_scales[..inter_blocks],
                &mut state.xb2,
            );
            vec_add_in_place(&mut state.x, &state.xb2);
        }

        // 3. Final RMSNorm
        rmsnorm(&mut state.xb, &state.x, &self.output_norm, cfg.rms_norm_eps);

        // 4. Tied / untied LM head (skipped, full, or word_index subset)
        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::Full => {
                self.matvec_with_q(
                    &self.lm_head,
                    &state.xb,
                    &mut state.qx[..d],
                    &mut state.qx_scales[..d_blocks],
                    &mut state.logits,
                );
            }
            LogitsMode::Subset(ids) => {
                if self.lm_head.dtype == GgmlDtype::Q8_0 {
                    quantize_x_q8_0(
                        &state.xb,
                        &mut state.qx[..d],
                        &mut state.qx_scales[..d_blocks],
                    );
                }
                self.pool.run_matvec_subset(
                    self.matrix_bytes(self.lm_head),
                    ids,
                    &state.xb,
                    &state.qx[..d],
                    &state.qx_scales[..d_blocks],
                    &mut state.exp_buf[..ids.len()],
                    self.lm_head.row_bytes,
                    self.lm_head.dtype,
                );
            }
        }
    }

    /// Evaluates `prompt` using incremental KV-cache prefix reuse (leaving `state.logits` populated
    /// for the final token) and returns `(tokens_evaluated, last_pos)`.
    pub fn eval_prompt_incremental(
        &self,
        state: &mut InferenceState,
        prompt: &str,
    ) -> (usize, usize) {
        self.eval_prompt_with_mode(state, prompt, LogitsMode::Full)
    }

    fn eval_prompt_with_mode(
        &self,
        state: &mut InferenceState,
        prompt: &str,
        final_mode: LogitsMode<'_>,
    ) -> (usize, usize) {
        // Match GGUF `tokenizer.ggml.add_bos_token = false` & llama-completion parity:
        // TR-Flow-30M autocomplete runs WITHOUT prepending BOS (preventing short-doc copy bias),
        // whereas `embed_text()` prepends BOS and skips pos 0 to match InfoNCE training.
        let mut tokens = self.tokenizer.encode(prompt, false);
        let max_len = self.config.max_seq_len.saturating_sub(8).max(16);
        if tokens.len() > max_len {
            let start = tokens.len() - max_len;
            tokens.drain(..start);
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
            let mode = if pos == last_idx {
                final_mode
            } else {
                LogitsMode::None
            };
            self.forward_token_mode(state, tok, pos, mode);
            state.cached_tokens.push(tok);
            evaluated += 1;
        }
        (evaluated, last_idx)
    }

    /// What may come after `prompt`, which ends with a complete word and without the space after it.
    /// The likeliest words are followed `follow` steps further to see how they go on.
    pub fn next_words(&self, state: &mut InferenceState, prompt: &str, follow: usize) -> NextWords {
        // Only words can follow the typed space, so compute ONLY `word_index` rows of `lm_head`!
        let (tokens_read, base_pos) =
            self.eval_prompt_with_mode(state, prompt, LogitsMode::Subset(&self.word_index_ids));
        // Capture unit-L2 normalized final RMSNorm hidden state (`state.xb`) for kNN-LM memory
        // before follow-up steps overwrite `state.xb` — zero extra forward passes!
        let context_hidden = normalize_unit_vec(&state.xb);
        let n_words = self.word_index_ids.len();
        let mut probs = vec![0.0f32; n_words];
        softmax_slice(&state.exp_buf[..n_words], &mut probs);

        // (tokens after the prompt, piece), the likeliest one is followed first.
        let mut open: Vec<(Vec<u32>, Piece)> = top_indices(&probs, 8)
            .into_iter()
            .map(|i| {
                let id = self.word_index[i].1;
                let word = self.tokenizer.tokens[id as usize].text.trim_start().to_string();
                (vec![id], Piece { word, prob: probs[i], whole: None })
            })
            .collect();
        let mut followed: Vec<(String, Piece)> = Vec::with_capacity(follow + 8);
        let mut read: Vec<u32> = Vec::with_capacity(4);
        let mut longer: Vec<(usize, f32)> = Vec::with_capacity(16);
        for _ in 0..follow {
            let Some(best) =
                (0..open.len()).max_by(|&a, &b| open[a].1.prob.total_cmp(&open[b].1.prob))
            else {
                break;
            };
            let (path, mut piece) = open.swap_remove(best);
            if base_pos + path.len() + 1 >= self.config.max_seq_len {
                break;
            }
            // Positions after the prompt are scratch space: `cached_tokens` does not cover them.
            let same = path
                .iter()
                .zip(&read)
                .take_while(|(a, b)| a == b)
                .count()
                .min(path.len() - 1);
            for (i, &id) in path.iter().enumerate().skip(same) {
                let mode = if i + 1 == path.len() {
                    LogitsMode::Full
                } else {
                    LogitsMode::None
                };
                self.forward_token_mode(state, id, base_pos + 1 + i, mode);
            }
            read.clone_from(&path);

            softmax_slice(&state.logits, &mut state.exp_buf);
            let mut goes_on = 0.0f32;
            longer.clear();
            for &id in &self.word_cont_ids {
                let p = state.exp_buf[id as usize];
                goes_on += p;
                if p >= 0.05 {
                    longer.push((id as usize, p));
                }
            }
            let whole = piece.prob * (1.0 - goes_on).clamp(0.0, 1.0);
            let all = piece.prob;
            for &(id, p) in &longer {
                let mut next_path = path.clone();
                next_path.push(id as u32);
                let mut word = String::with_capacity(
                    piece.word.len() + self.tokenizer.tokens[id].text.len(),
                );
                word.push_str(&piece.word);
                word.push_str(&self.tokenizer.tokens[id].text);
                open.push((next_path, Piece { word, prob: all * p, whole: None }));
                // Listed on its own from here on.
                piece.prob -= all * p;
            }
            piece.whole = Some((whole / piece.prob.max(1e-9)).clamp(0.0, 1.0));
            let lower = tr_to_lowercase(&piece.word);
            followed.push((lower, piece));
        }
        // What was opened but not followed is still known to be a possible longer word.
        for (path, piece) in open {
            if path.len() > 1 {
                let lower = tr_to_lowercase(&piece.word);
                followed.push((lower, piece));
            }
        }
        NextWords { probs, followed, tokens_read, context_hidden }
    }

    /// Returns `true` if `lower` is directly represented as a single space-prefixed word token
    /// in this model's BPE vocabulary (`word_index`).
    #[must_use]
    pub fn has_word_start(&self, lower: &str) -> bool {
        let idx = self.word_index.partition_point(|(w, _)| w.as_str() < lower);
        self.word_index
            .get(idx)
            .is_some_and(|(w, _)| w.as_str() == lower)
    }

    /// Computes the unit-L2 normalized final RMSNorm hidden state at the end of `prompt`
    /// without running the LM head, reusing incremental KV cache in `state`.
    pub fn context_vector(&self, state: &mut InferenceState, prompt: &str) -> Vec<f32> {
        let trimmed = prompt.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let _ = self.eval_prompt_with_mode(state, trimmed, LogitsMode::None);
        normalize_unit_vec(&state.xb)
    }

    /// Computes the unit-L2 normalized final RMSNorm hidden state at the end of `prompt`
    /// using an isolated compact temporary state (never disturbs the active typing KV cache).
    pub fn context_vector_isolated(&self, prompt: &str) -> Vec<f32> {
        let trimmed = prompt.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let mut tokens = self.tokenizer.encode(trimmed, false);
        let max_len = self.config.max_seq_len.min(128);
        if tokens.len() > max_len {
            let start = tokens.len() - max_len;
            tokens.drain(..start);
        }
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut st = InferenceState::new_compact(&self.config, tokens.len(), false);
        for (pos, &tok) in tokens.iter().enumerate() {
            self.forward_token_mode(&mut st, tok, pos, LogitsMode::None);
        }
        normalize_unit_vec(&st.xb)
    }

    /// Like [`Self::pieces`], fused with the user's [`ContextualWordMemory`] (kNN-LM contextual
    /// interpolation at word boundaries, personal OOV prefix injection mid-word, and rejection damping).
    #[must_use]
    pub fn pieces_with_memory(
        &self,
        next: &NextWords,
        typed: &str,
        limit: usize,
        memory: Option<&ContextualWordMemory>,
        app_tag: u8,
        prev_word: Option<&str>,
    ) -> Fitting {
        let mut fitting = self.pieces(next, typed, limit);
        let Some(mem) = memory else {
            return fitting;
        };
        let typed_lower = tr_to_lowercase(typed);
        let query = mem.query(&next.context_hidden, app_tag, &typed_lower, prev_word, limit.min(16));

        // 1. Apply rejection damping to base LM pieces only when rejections actually exist (0-lock fast path!).
        if mem.has_rejections() {
            let mut removed_mass = 0.0f32;
            for piece in &mut fitting.pieces {
                let low = tr_to_lowercase(&piece.word);
                let damp = query
                    .rejections
                    .get(&low)
                    .copied()
                    .unwrap_or_else(|| mem.rejection_factor_for(&low, app_tag));
                if damp < 0.999 {
                    let next_p = piece.prob * damp;
                    removed_mass += piece.prob - next_p;
                    piece.prob = next_p;
                }
            }
            fitting.all = (fitting.all - removed_mass).max(0.0);
        }

        // 2. Fuse personal kNN-LM / OOV candidates.
        if typed_lower.is_empty() {
            if query.lambda > 0.0 && !query.candidates.is_empty() {
                let keep = 1.0 - query.lambda;
                for piece in &mut fitting.pieces {
                    piece.prob *= keep;
                }
                fitting.all *= keep;
                for cand in query.candidates {
                    let add_p = query.lambda * cand.prob;
                    if add_p <= 1e-6 {
                        continue;
                    }
                    if let Some(existing) = fitting
                        .pieces
                        .iter_mut()
                        .find(|p| tr_to_lowercase(&p.word) == cand.lower)
                    {
                        let sum = existing.prob + add_p;
                        let old_w = existing.whole.unwrap_or(0.6);
                        existing.whole = Some(((old_w * existing.prob + add_p) / sum.max(1e-9)).clamp(0.0, 1.0));
                        existing.prob = sum;
                    } else {
                        fitting.pieces.push(Piece {
                            word: cand.word,
                            prob: add_p,
                            whole: Some(1.0),
                        });
                    }
                }
                fitting.all = (fitting.all + query.lambda).min(1.0);
            }
        } else if !query.candidates.is_empty() {
            // Mid-word personal / OOV prefix completion.
            // - Base-vocabulary words are only boosted under a genuinely strong context match so
            //   a filled 1,000+ word memory never overrides the 30M model on general Turkish text.
            // - Uncontextualized OOV words only intervene when the base 30M model has neither a
            //   matching piece nor a plausible >=4-char known Turkish stem (`long_stem_mass`),
            //   separating true personal OOV terms ("PoyrazAPI", "Nihan", "VadiDB") from ordinary
            //   Turkish inflections of known stems ("güncelledim", "bağlantısını", "sunucusunda").
            let min_sim = mem.config().min_knn_sim;
            let base_all = fitting.all;
            let base_had_pieces = !fitting.pieces.is_empty();
            let mut long_stem_mass = 0.0f32;
            if next.probs.len() == self.word_index.len() {
                for (char_idx, (at, _)) in typed_lower.char_indices().enumerate() {
                    if char_idx < 4 {
                        continue;
                    }
                    let key = &typed_lower[..at];
                    let from = self.word_index.partition_point(|(w, _)| w.as_str() < key);
                    for (i, (w, _)) in self.word_index[from..].iter().enumerate() {
                        if w != key {
                            break;
                        }
                        long_stem_mass += next.probs[from + i];
                    }
                }
            }
            let base_knows_stem = base_had_pieces
                || base_all >= 0.002
                || long_stem_mass >= 0.0005
                || fitting.shorter >= 0.01;
            let mut added_prior = false;
            for cand in query.candidates {
                if cand.prob <= 1e-6 {
                    continue;
                }
                let in_vocab = self.has_word_start(&cand.lower);
                let sim_req = if cand.promoted || cand.pinned {
                    if in_vocab {
                        (min_sim + 0.18).min(0.82)
                    } else {
                        (min_sim + 0.14).min(0.78)
                    }
                } else if in_vocab {
                    0.92
                } else {
                    0.90
                };
                let has_ctx = cand.context_sim >= sim_req;
                if in_vocab && !has_ctx && !cand.pinned {
                    continue;
                }
                if !has_ctx && !cand.pinned && base_knows_stem {
                    continue;
                }
                let eff_prob = if in_vocab && !cand.pinned {
                    let ramp = ((cand.context_sim - sim_req) / (0.94 - sim_req).max(0.05))
                        .clamp(0.15, 1.0);
                    cand.prob * 0.45 * ramp
                } else {
                    cand.prob
                };
                if let Some(existing) = fitting
                    .pieces
                    .iter_mut()
                    .find(|p| tr_to_lowercase(&p.word) == cand.lower)
                {
                    let sum = existing.prob + eff_prob;
                    let old_w = existing.whole.unwrap_or(0.6);
                    existing.whole = Some(((old_w * existing.prob + eff_prob) / sum.max(1e-9)).clamp(0.0, 1.0));
                    existing.prob = sum;
                    fitting.all += eff_prob;
                } else {
                    fitting.pieces.push(Piece {
                        word: cand.word,
                        prob: eff_prob,
                        whole: Some(1.0),
                    });
                    fitting.all += eff_prob;
                    if !added_prior && !cand.pinned {
                        fitting.all += if has_ctx {
                            0.020
                        } else if cand.promoted {
                            0.045
                        } else {
                            0.075
                        };
                        added_prior = true;
                    }
                }
            }
        }

        fitting.pieces.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        if limit > 0 && fitting.pieces.len() > limit {
            fitting.pieces.truncate(limit);
        }
        fitting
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
            .filter(|(lower, _)| lower.starts_with(typed.as_str()))
            .map(|(_, p)| p.clone())
            .collect();
        for i in top_indices(&next.probs[start..end], limit) {
            let (_, id) = &self.word_index[start + i];
            let word = self.tokenizer.tokens[*id as usize].text.trim_start();
            if !out.iter().any(|p| p.word == word) {
                out.push(Piece {
                    word: word.to_string(),
                    prob: next.probs[start + i],
                    whole: None,
                });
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
        Fitting {
            pieces: out,
            all: next.probs[start..end].iter().sum(),
            shorter,
        }
    }

    /// Computes a unit-L2 normalized `hidden_size`-dim (384-dim) Turkish semantic embedding
    /// from the SAME 30M model (skipping the LM head, using a compact temporary state sized
    /// exactly to `tokens.len()` so the active typing KV cache is never disturbed!).
    pub fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut tokens = self.tokenizer.encode(text, true);
        let max_len = self.config.max_seq_len.min(192);
        if tokens.len() > max_len {
            tokens.truncate(max_len);
        }
        let seq_cap = tokens.len().max(1);
        let mut st = InferenceState::new_compact(&self.config, seq_cap, false);
        let d = self.config.hidden_size;
        let mut mean = vec![0.0f32; d];
        let mut count = 0usize;

        for (pos, &tok) in tokens.iter().enumerate() {
            self.forward_token_mode(&mut st, tok, pos, LogitsMode::None);
            // Skip BOS token (pos == 0) when text has >= 2 tokens
            if pos > 0 || tokens.len() == 1 {
                vec_add_in_place(&mut mean, &st.xb);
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
        self.gguf.raw_slice(m.offset, m.rows * m.row_bytes)
    }

    #[inline]
    fn matvec_with_q(
        &self,
        m: &MatrixRef,
        x: &[f32],
        qx: &mut [i8],
        qx_scales: &mut [f32],
        out: &mut [f32],
    ) {
        if m.dtype == GgmlDtype::Q8_0 {
            quantize_x_q8_0(x, qx, qx_scales);
        }
        self.pool
            .run_matvec(self.matrix_bytes(*m), x, qx, qx_scales, out, m.row_bytes, m.dtype);
    }
}

/// Quantizes `x` into symmetric `Q8_0` blocks (`qs in [-127, 127]`, `scale = amax / 127.0`).
#[inline]
pub(crate) fn quantize_x_q8_0(x: &[f32], qs: &mut [i8], scales: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: AVX2+FMA+F16C checked; lengths match `n_blocks * 32`.
            unsafe { quantize_x_q8_0_avx2(x, qs, scales) };
            return;
        }
    }
    quantize_x_q8_0_scalar(x, qs, scales);
}

#[inline]
fn quantize_x_q8_0_scalar(x: &[f32], qs: &mut [i8], scales: &mut [f32]) {
    for (b, chunk) in x.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        scales[b] = scale;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let dst = &mut qs[b * 32..b * 32 + 32];
        for j in 0..32 {
            dst[j] = (chunk[j] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_x_q8_0_avx2(x: &[f32], qs: &mut [i8], scales: &mut [f32]) {
    use std::arch::x86_64::*;

    let n_blocks = scales.len();
    debug_assert!(x.len() >= n_blocks * 32 && qs.len() >= n_blocks * 32);
    let sign_mask = _mm256_set1_ps(-0.0);
    let max_q = _mm256_set1_ps(127.0);
    let min_q = _mm256_set1_ps(-127.0);
    let xp = x.as_ptr();
    let qp = qs.as_mut_ptr();

    for b in 0..n_blocks {
        let base = xp.add(b * 32);
        let v0 = _mm256_loadu_ps(base);
        let v1 = _mm256_loadu_ps(base.add(8));
        let v2 = _mm256_loadu_ps(base.add(16));
        let v3 = _mm256_loadu_ps(base.add(24));

        let a01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        let a23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        let am = _mm256_max_ps(a01, a23);
        let hi = _mm256_extractf128_ps(am, 1);
        let lo = _mm256_castps256_ps128(am);
        let m128 = _mm_max_ps(lo, hi);
        let shuf = _mm_movehdup_ps(m128);
        let m2 = _mm_max_ps(m128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, m2);
        let amax = _mm_cvtss_f32(_mm_max_ss(m2, shuf2));

        let scale = amax * (1.0 / 127.0);
        *scales.get_unchecked_mut(b) = scale;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let vinv = _mm256_set1_ps(inv);

        // Round-to-nearest-even via cvtps_epi32 and pack 32 x i32 -> 32 x i8 in order!
        let i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, vinv), min_q), max_q));
        let i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, vinv), min_q), max_q));
        let i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, vinv), min_q), max_q));
        let i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, vinv), min_q), max_q));

        // Each packs_epi32 operates in-lane: [lo0(4), lo1(4) | hi0(4), hi1(4)]
        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let p0123 = _mm256_packs_epi16(p01, p23);
        // Lanes currently hold:
        // lane0: [i0_lo(4), i1_lo(4), i2_lo(4), i3_lo(4)] (bytes 0..16)
        // lane1: [i0_hi(4), i1_hi(4), i2_hi(4), i3_hi(4)] (bytes 16..32)
        // Reorder 32-bit chunks to [i0_lo, i0_hi, i1_lo, i1_hi, i2_lo, i2_hi, i3_lo, i3_hi]:
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let ordered = _mm256_permutevar8x32_epi32(p0123, perm);
        _mm256_storeu_si256(qp.add(b * 32) as *mut __m256i, ordered);
    }
}

/// Fast `Q8_0 × Q8_0` (or AVX2 `F16` / `F32`) matvec used by `MatvecPool`.
pub(crate) fn matvec_chunk_q8_or_f32(
    bytes: &[u8],
    x: &[f32],
    qx: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    dtype: GgmlDtype,
) {
    match dtype {
        GgmlDtype::Q8_0 => {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() {
                    // SAFETY: CPU features checked; `qx` has `x_scales.len() * 32` elements.
                    unsafe { matvec_q8_0_q8_0_avx2(bytes, qx, x_scales, out, row_bytes) };
                    return;
                }
            }
            matvec_q8_0_q8_0_scalar(bytes, qx, x_scales, out, row_bytes);
        }
        GgmlDtype::F16 => {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() {
                    unsafe { matvec_f16_avx2(bytes, x, out, row_bytes) };
                    return;
                }
            }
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
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() {
                    unsafe { matvec_f32_avx2(bytes, x, out, row_bytes) };
                    return;
                }
            }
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

/// Sparse subset matvec computing `out[i] = dot(W[row_ids[i], :], x)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matvec_subset_q8_or_f32(
    bytes: &[u8],
    row_ids: &[u32],
    x: &[f32],
    qx: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    row_bytes: usize,
    dtype: GgmlDtype,
) {
    match dtype {
        GgmlDtype::Q8_0 => {
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2() {
                    unsafe {
                        matvec_q8_0_q8_0_subset_avx2(bytes, row_ids, qx, x_scales, out, row_bytes)
                    };
                    return;
                }
            }
            for (dst, &rid) in out.iter_mut().zip(row_ids) {
                let off = (rid as usize) * row_bytes;
                *dst = dot_q8_0_q8_0_scalar(&bytes[off..off + row_bytes], qx, x_scales);
            }
        }
        _ => {
            for (dst, &rid) in out.iter_mut().zip(row_ids) {
                let off = (rid as usize) * row_bytes;
                let mut tmp = [0.0f32; 1];
                matvec_chunk_q8_or_f32(
                    &bytes[off..off + row_bytes],
                    x,
                    qx,
                    x_scales,
                    &mut tmp,
                    row_bytes,
                    dtype,
                );
                *dst = tmp[0];
            }
        }
    }
}

/// Exact `Q8_0 × F32` matvec chunk (kept for exact-precision tests and direct callers).
#[allow(dead_code)]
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
                    unsafe { matvec_q8_0_avx2(bytes, x, out, row_bytes) };
                    return;
                }
            }
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                *dst = dot_q8_0_f32_scalar(row, x);
            }
        }
        GgmlDtype::F16 | GgmlDtype::F32 => {
            matvec_chunk_q8_or_f32(bytes, x, &[], &[], out, row_bytes, dtype);
        }
    }
}

#[inline]
fn dot_q8_0_q8_0_scalar(row: &[u8], qx: &[i8], x_scales: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b_idx, blk) in row.chunks_exact(34).enumerate() {
        let scale_w = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qxb = &qx[b_idx * 32..b_idx * 32 + 32];
        let mut isum = 0i32;
        for j in 0..32 {
            isum += (blk[2 + j] as i8) as i32 * (qxb[j] as i32);
        }
        sum += (isum as f32) * (scale_w * x_scales[b_idx]);
    }
    sum
}

fn matvec_q8_0_q8_0_scalar(
    bytes: &[u8],
    qx: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    row_bytes: usize,
) {
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
        *dst = dot_q8_0_q8_0_scalar(row, qx, x_scales);
    }
}

#[inline]
#[allow(dead_code)]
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
#[inline]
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

/// 4-way horizontal sum of 4 `__m256` accumulators into 4 packed floats in one `__m128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum4_256_ps(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let s01 = _mm256_hadd_ps(v0, v1); // [a0+a1, a2+a3, b0+b1, b2+b3 | a4+a5, a6+a7, b4+b5, b6+b7]
    let s23 = _mm256_hadd_ps(v2, v3); // [c0+c1, c2+c3, d0+d1, d2+d3 | c4+c5, c6+c7, d4+d5, d6+d7]
    let s0123 = _mm256_hadd_ps(s01, s23); // [a_lo, b_lo, c_lo, d_lo | a_hi, b_hi, c_hi, d_hi]
    _mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

/// Ultra-fast 4-row-blocked `Q8_0 × Q8_0` AVX2+FMA+F16C matvec using `_mm256_maddubs_epi16`.
///
/// # Safety
/// Needs AVX2, FMA and F16C; `qx` values MUST be in `[-127, 127]` so `_mm256_sign_epi8(qx, qw)`
/// never overflows `i8` even when `qw == -128` (`128 * 127 * 2 = 32512 <= 32767`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_q8_0_q8_0_avx2(
    bytes: &[u8],
    qx: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    row_bytes: usize,
) {
    use std::arch::x86_64::*;

    let blocks = x_scales.len();
    let rows = out.len();
    assert!(row_bytes >= blocks * 34 && bytes.len() >= rows * row_bytes && qx.len() >= blocks * 32);

    let ones16 = _mm256_set1_epi16(1);
    let base_ptr = bytes.as_ptr();
    let qx_ptr = qx.as_ptr();
    let xs_ptr = x_scales.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut r = 0usize;
    while r + 4 <= rows {
        let mut p0 = base_ptr.add(r * row_bytes);
        let mut p1 = p0.add(row_bytes);
        let mut p2 = p1.add(row_bytes);
        let mut p3 = p2.add(row_bytes);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..blocks {
            let vx = _mm256_loadu_si256(qx_ptr.add(b * 32) as *const __m256i);
            let sx = _mm_load_ss(xs_ptr.add(b));

            // Row 0
            let sw0 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p0, *p0.add(1)]))));
            let vw0 = _mm256_loadu_si256(p0.add(2) as *const __m256i);
            let d0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)),
                ones16,
            );
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_broadcastss_ps(_mm_mul_ss(sw0, sx)), acc0);

            // Row 1
            let sw1 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p1, *p1.add(1)]))));
            let vw1 = _mm256_loadu_si256(p1.add(2) as *const __m256i);
            let d1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)),
                ones16,
            );
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_broadcastss_ps(_mm_mul_ss(sw1, sx)), acc1);

            // Row 2
            let sw2 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p2, *p2.add(1)]))));
            let vw2 = _mm256_loadu_si256(p2.add(2) as *const __m256i);
            let d2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)),
                ones16,
            );
            acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_broadcastss_ps(_mm_mul_ss(sw2, sx)), acc2);

            // Row 3
            let sw3 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p3, *p3.add(1)]))));
            let vw3 = _mm256_loadu_si256(p3.add(2) as *const __m256i);
            let d3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)),
                ones16,
            );
            acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_broadcastss_ps(_mm_mul_ss(sw3, sx)), acc3);

            p0 = p0.add(34);
            p1 = p1.add(34);
            p2 = p2.add(34);
            p3 = p3.add(34);
        }

        _mm_storeu_ps(out_ptr.add(r), hsum4_256_ps(acc0, acc1, acc2, acc3));
        r += 4;
    }

    while r < rows {
        let mut p = base_ptr.add(r * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for b in 0..blocks {
            let vx = _mm256_loadu_si256(qx_ptr.add(b * 32) as *const __m256i);
            let sx = _mm_load_ss(xs_ptr.add(b));
            let sw = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p, *p.add(1)]))));
            let vw = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let d = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw)),
                ones16,
            );
            let sc = _mm256_broadcastss_ps(_mm_mul_ss(sw, sx));
            if (b & 1) == 0 {
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sc, acc0);
            } else {
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sc, acc1);
            }
            p = p.add(34);
        }
        *out_ptr.add(r) = hsum256_ps(_mm256_add_ps(acc0, acc1));
        r += 1;
    }
}

/// 4-row-blocked `Q8_0 × Q8_0` AVX2+FMA+F16C sparse-subset matvec for `word_index` LM-head rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_q8_0_q8_0_subset_avx2(
    bytes: &[u8],
    row_ids: &[u32],
    qx: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    row_bytes: usize,
) {
    use std::arch::x86_64::*;

    let blocks = x_scales.len();
    let count = row_ids.len();
    assert!(out.len() >= count && row_bytes >= blocks * 34 && qx.len() >= blocks * 32);

    let ones16 = _mm256_set1_epi16(1);
    let base_ptr = bytes.as_ptr();
    let max_row = bytes.len() / row_bytes;
    let qx_ptr = qx.as_ptr();
    let xs_ptr = x_scales.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut i = 0usize;
    while i + 4 <= count {
        let r0 = row_ids[i] as usize;
        let r1 = row_ids[i + 1] as usize;
        let r2 = row_ids[i + 2] as usize;
        let r3 = row_ids[i + 3] as usize;
        assert!(r0 < max_row && r1 < max_row && r2 < max_row && r3 < max_row);

        let mut p0 = base_ptr.add(r0 * row_bytes);
        let mut p1 = base_ptr.add(r1 * row_bytes);
        let mut p2 = base_ptr.add(r2 * row_bytes);
        let mut p3 = base_ptr.add(r3 * row_bytes);

        if i + 8 <= count {
            let nr0 = row_ids[i + 4] as usize;
            let nr1 = row_ids[i + 5] as usize;
            if nr0 < max_row {
                _mm_prefetch(base_ptr.add(nr0 * row_bytes) as *const i8, _MM_HINT_T0);
            }
            if nr1 < max_row {
                _mm_prefetch(base_ptr.add(nr1 * row_bytes) as *const i8, _MM_HINT_T0);
            }
        }

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..blocks {
            let vx = _mm256_loadu_si256(qx_ptr.add(b * 32) as *const __m256i);
            let sx = _mm_load_ss(xs_ptr.add(b));

            let sw0 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p0, *p0.add(1)]))));
            let vw0 = _mm256_loadu_si256(p0.add(2) as *const __m256i);
            let d0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)),
                ones16,
            );
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_broadcastss_ps(_mm_mul_ss(sw0, sx)), acc0);

            let sw1 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p1, *p1.add(1)]))));
            let vw1 = _mm256_loadu_si256(p1.add(2) as *const __m256i);
            let d1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)),
                ones16,
            );
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_broadcastss_ps(_mm_mul_ss(sw1, sx)), acc1);

            let sw2 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p2, *p2.add(1)]))));
            let vw2 = _mm256_loadu_si256(p2.add(2) as *const __m256i);
            let d2 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)),
                ones16,
            );
            acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_broadcastss_ps(_mm_mul_ss(sw2, sx)), acc2);

            let sw3 = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p3, *p3.add(1)]))));
            let vw3 = _mm256_loadu_si256(p3.add(2) as *const __m256i);
            let d3 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)),
                ones16,
            );
            acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_broadcastss_ps(_mm_mul_ss(sw3, sx)), acc3);

            p0 = p0.add(34);
            p1 = p1.add(34);
            p2 = p2.add(34);
            p3 = p3.add(34);
        }

        _mm_storeu_ps(out_ptr.add(i), hsum4_256_ps(acc0, acc1, acc2, acc3));
        i += 4;
    }

    while i < count {
        let r = row_ids[i] as usize;
        assert!(r < max_row);
        let mut p = base_ptr.add(r * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for b in 0..blocks {
            let vx = _mm256_loadu_si256(qx_ptr.add(b * 32) as *const __m256i);
            let sx = _mm_load_ss(xs_ptr.add(b));
            let sw = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*p, *p.add(1)]))));
            let vw = _mm256_loadu_si256(p.add(2) as *const __m256i);
            let d = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw)),
                ones16,
            );
            let sc = _mm256_broadcastss_ps(_mm_mul_ss(sw, sx));
            if (b & 1) == 0 {
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sc, acc0);
            } else {
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sc, acc1);
            }
            p = p.add(34);
        }
        *out_ptr.add(i) = hsum256_ps(_mm256_add_ps(acc0, acc1));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_f16_avx2(bytes: &[u8], x: &[f32], out: &mut [f32], row_bytes: usize) {
    use std::arch::x86_64::*;

    let cols = x.len();
    let chunks = cols / 8;
    assert!(row_bytes >= cols * 2 && bytes.len() >= out.len() * row_bytes);
    let base = bytes.as_ptr();
    let xp = x.as_ptr();

    for (r, dst) in out.iter_mut().enumerate() {
        let rp = base.add(r * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for c in 0..chunks {
            let w = _mm256_cvtph_ps(_mm_loadu_si128(rp.add(c * 16) as *const __m128i));
            let xv = _mm256_loadu_ps(xp.add(c * 8));
            if (c & 1) == 0 {
                acc0 = _mm256_fmadd_ps(w, xv, acc0);
            } else {
                acc1 = _mm256_fmadd_ps(w, xv, acc1);
            }
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        for i in (chunks * 8)..cols {
            let p = rp.add(i * 2);
            sum += f16_to_f32(u16::from_le_bytes([*p, *p.add(1)])) * *xp.add(i);
        }
        *dst = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_f32_avx2(bytes: &[u8], x: &[f32], out: &mut [f32], row_bytes: usize) {
    use std::arch::x86_64::*;

    let cols = x.len();
    let chunks = cols / 8;
    assert!(row_bytes >= cols * 4 && bytes.len() >= out.len() * row_bytes);
    let base = bytes.as_ptr();
    let xp = x.as_ptr();

    for (r, dst) in out.iter_mut().enumerate() {
        let rp = base.add(r * row_bytes);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for c in 0..chunks {
            let w = _mm256_loadu_ps(rp.add(c * 32) as *const f32);
            let xv = _mm256_loadu_ps(xp.add(c * 8));
            if (c & 1) == 0 {
                acc0 = _mm256_fmadd_ps(w, xv, acc0);
            } else {
                acc1 = _mm256_fmadd_ps(w, xv, acc1);
            }
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        for i in (chunks * 8)..cols {
            let p = rp.add(i * 4);
            sum += f32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]) * *xp.add(i);
        }
        *dst = sum;
    }
}

/// `out[r] = dot(row r, x)` for 8-bit weights and full-precision `x`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(dead_code)]
unsafe fn matvec_q8_0_avx2(bytes: &[u8], x: &[f32], out: &mut [f32], row_bytes: usize) {
    use std::arch::x86_64::*;

    let blocks = x.len() / 32;
    assert!(row_bytes >= blocks * 34 && bytes.len() >= out.len() * row_bytes);
    for (r, dst) in out.iter_mut().enumerate() {
        let mut p = bytes.as_ptr().add(r * row_bytes);
        let mut xp = x.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 2];
        for b in 0..blocks {
            let scale = u16::from_le_bytes([*p, *p.add(1)]);
            let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(scale))));
            let w = p.add(2);
            let part = |i: usize| {
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    w.add(i * 8) as *const __m128i,
                )))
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

/// Fast AVX2 8-wide `exp(x)` accurate to `< 2e-7` relative error on `[-88, 88]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp256_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.376_26)), _mm256_set1_ps(-88.376_26));
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_4);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);

    let fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite range reduction: r = x - fx * ln(2)
    let r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    // Degree-5 minimax polynomial for exp(r) on [-ln(2)/2, ln(2)/2]
    let c5 = _mm256_set1_ps(1.987_569_1e-4);
    let c4 = _mm256_set1_ps(1.398_199_9e-3);
    let c3 = _mm256_set1_ps(8.333_452e-3);
    let c2 = _mm256_set1_ps(4.166_579_6e-2);
    let c1 = _mm256_set1_ps(1.666_666_6e-1);
    let c0 = _mm256_set1_ps(5.0e-1);
    let one = _mm256_set1_ps(1.0);

    let r2 = _mm256_mul_ps(r, r);
    let mut y = _mm256_fmadd_ps(c5, r, c4);
    y = _mm256_fmadd_ps(y, r, c3);
    y = _mm256_fmadd_ps(y, r, c2);
    y = _mm256_fmadd_ps(y, r, c1);
    y = _mm256_fmadd_ps(y, r, c0);
    y = _mm256_fmadd_ps(y, r2, _mm256_add_ps(r, one));

    // Scale by 2^k via IEEE-754 exponent bits
    let k = _mm256_cvtps_epi32(fx);
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(y, pow2k)
}

#[inline]
pub(crate) fn silu_mul_in_place(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe { silu_mul_in_place_avx2(gate, up) };
            return;
        }
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        *g = (gv / (1.0 + (-gv).exp())) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_in_place_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;

    let n = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_ptr = up.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gp.add(i));
        let u = _mm256_loadu_ps(up_ptr.add(i));
        let neg_g = _mm256_sub_ps(zero, g);
        let denom = _mm256_add_ps(one, exp256_ps(neg_g));
        let res = _mm256_div_ps(_mm256_mul_ps(g, u), denom);
        _mm256_storeu_ps(gp.add(i), res);
        i += 8;
    }
    while i < n {
        let gv = *gp.add(i);
        *gp.add(i) = (gv / (1.0 + (-gv).exp())) * *up_ptr.add(i);
        i += 1;
    }
}

#[inline]
fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe { rmsnorm_avx2(out, x, weight, eps) };
            return;
        }
    }
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_avx2(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    use std::arch::x86_64::*;

    let n = x.len();
    debug_assert!(out.len() >= n && weight.len() >= n);
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        let v1 = _mm256_loadu_ps(xp.add(i + 8));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let v = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(v, v, acc0);
        i += 8;
    }
    let mut ss = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        let v = *xp.add(i);
        ss += v * v;
        i += 1;
    }

    let inv = 1.0f32 / (ss / (n as f32) + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    let mut j = 0usize;
    while j + 8 <= n {
        let xv = _mm256_loadu_ps(xp.add(j));
        let wv = _mm256_loadu_ps(wp.add(j));
        _mm256_storeu_ps(op.add(j), _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
        j += 8;
    }
    while j < n {
        *op.add(j) = *xp.add(j) * inv * *wp.add(j);
        j += 1;
    }
}

#[inline]
fn vec_add_in_place(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe { vec_add_in_place_avx2(dst, src) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_add_in_place_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;

    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dp.add(i));
        let s = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d, s));
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i);
        i += 1;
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
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe { axpy_f32_avx2(dst, src, w) };
            return;
        }
    }
    for i in 0..dst.len() {
        dst[i] += src[i] * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;

    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dp.add(i));
        let s = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(s, vw, d));
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i) * w;
        i += 1;
    }
}

#[inline]
fn exp_sub_max_in_place(vals: &mut [f32], max: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && vals.len() >= 8 {
            return unsafe { exp_sub_max_in_place_avx2(vals, max) };
        }
    }
    let mut sum = 0.0f32;
    for a in vals.iter_mut() {
        let e = (*a - max).exp();
        *a = e;
        sum += e;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sub_max_in_place_avx2(vals: &mut [f32], max: f32) -> f32 {
    use std::arch::x86_64::*;

    let n = vals.len();
    let p = vals.as_mut_ptr();
    let vmax = _mm256_set1_ps(max);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(p.add(i));
        let e = exp256_ps(_mm256_sub_ps(v, vmax));
        _mm256_storeu_ps(p.add(i), e);
        acc = _mm256_add_ps(acc, e);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        let e = (*p.add(i) - max).exp();
        *p.add(i) = e;
        sum += e;
        i += 1;
    }
    sum
}

/// Zero-allocation vectorized softmax from `logits` into `out` (same length).
fn softmax_slice(logits: &[f32], out: &mut [f32]) {
    debug_assert_eq!(logits.len(), out.len());
    if logits.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe { softmax_slice_avx2(logits, out) };
            return;
        }
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (o, &l) in out.iter_mut().zip(logits.iter()) {
        let e = (l - max).exp();
        *o = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for o in out.iter_mut() {
        *o *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_slice_avx2(logits: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = logits.len();
    let lp = logits.as_ptr();
    let op = out.as_mut_ptr();

    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(lp.add(i)));
        i += 8;
    }
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehdup_ps(m128);
    let m2 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, m2);
    let mut max = _mm_cvtss_f32(_mm_max_ss(m2, shuf2));
    while i < n {
        let v = *lp.add(i);
        if v > max {
            max = v;
        }
        i += 1;
    }

    let vmax = _mm256_set1_ps(max);
    let mut acc = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= n {
        let e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(lp.add(j)), vmax));
        _mm256_storeu_ps(op.add(j), e);
        acc = _mm256_add_ps(acc, e);
        j += 8;
    }
    let mut sum = hsum256_ps(acc);
    while j < n {
        let e = (*lp.add(j) - max).exp();
        *op.add(j) = e;
        sum += e;
        j += 1;
    }

    let inv = 1.0f32 / sum;
    let vinv = _mm256_set1_ps(inv);
    let mut k = 0usize;
    while k + 8 <= n {
        let v = _mm256_loadu_ps(op.add(k));
        _mm256_storeu_ps(op.add(k), _mm256_mul_ps(v, vinv));
        k += 8;
    }
    while k < n {
        *op.add(k) *= inv;
        k += 1;
    }
}

/// Positions of the `n` greatest values, greatest first — O(len) scan with O(n) memory!
fn top_indices(values: &[f32], n: usize) -> Vec<usize> {
    if n == 0 || values.is_empty() {
        return Vec::new();
    }
    let cap = n.min(values.len());
    // Maintain a tiny descending-sorted buffer of at most `cap` (val, idx) entries.
    // For typical n <= 40 over 10k values, >99% of elements fail the `val <= threshold` check in 1 cycle!
    let mut top: Vec<(f32, usize)> = Vec::with_capacity(cap + 1);
    let mut threshold = f32::NEG_INFINITY;
    for (idx, &val) in values.iter().enumerate() {
        if top.len() == cap && val <= threshold {
            continue;
        }
        // Insertion-sort descending into tiny `top` buffer
        let mut pos = top.len();
        while pos > 0 && top[pos - 1].0 < val {
            pos -= 1;
        }
        top.insert(pos, (val, idx));
        if top.len() > cap {
            top.pop();
        }
        if top.len() == cap {
            threshold = top[cap - 1].0;
        }
    }
    top.into_iter().map(|(_, i)| i).collect()
}

/// Returns a unit-L2 normalized copy of `v`, or an empty vector if `v` has near-zero norm.
fn normalize_unit_vec(v: &[f32]) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    let norm2: f32 = v.iter().map(|&x| x * x).sum();
    let norm = norm2.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Vec::new();
    }
    let inv = 1.0 / norm;
    v.iter().map(|&x| x * inv).collect()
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

        // Also verify Q8_0 x Q8_0 4-row blocked AVX2 kernel matches Q8_0 x Q8_0 scalar exactly!
        let mut qx = vec![0i8; dim];
        let mut x_scales = vec![0.0f32; n_blocks];
        quantize_x_q8_0(&x, &mut qx, &mut x_scales);
        let mut out_q8 = vec![0.0f32; rows];
        matvec_chunk_q8_or_f32(&bytes, &x, &qx, &x_scales, &mut out_q8, row_bytes, GgmlDtype::Q8_0);
        for r in 0..rows {
            let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
            let ref_q8 = dot_q8_0_q8_0_scalar(row, &qx, &x_scales);
            let err = (out_q8[r] - ref_q8).abs();
            assert!(
                err < 1e-4 * ref_q8.abs().max(1.0),
                "q8_0 x q8_0 row {r}: simd={} ref={} err={}",
                out_q8[r],
                ref_q8,
                err
            );
        }
    }
}
