//! Pure-Rust in-process Tier-1.5 Turkish Autocomplete & Embedded RAG Engine.
//!
//! Runs a ~30M parameter Llama-architecture GGUF (`Q8_0` / `F16` / `F32`) directly inside
//! the TR Flow Rust process on CPU — with ZERO `llama-server.exe`, ZERO HTTP/TCP overhead,
//! ZERO GPU/CUDA/Vulkan requirements, exact space-prefixed Turkish word masking, entropy/margin
//! gating, and built-in 384-dim Turkish RAG note embeddings from the exact same weights.

// Rows of weights are read in fixed-size chunks everywhere; the plain form is easier to follow.
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod gguf;
pub mod memory;
pub mod model;
mod pool;
pub mod rag;
pub mod rag_lexical;
pub mod tokenizer;

pub use gguf::{GgmlDtype, GgufError, GgufFile};
pub use memory::{
    sanitize_memory_word, MemoryCandidate, MemoryConfig, MemoryQueryResult, WordEntry, WordMemory,
    WordMemorySnapshot, WordMemorySummaryItem, MEMORY_MIN_SESSIONS_FOR_PROMOTION,
};
pub use model::{Fitting, InferenceState, LlamaConfig, NextWords, Piece, Tier15Model};
pub use rag::{cosine_similarity, rag_lexical_overlap, EmbeddedRagNote, EmbeddedRagStore};
pub use rag_lexical::Bm25CharNgramStore;
pub use tokenizer::{pretokenize_llama3, BpeTokenizer, TokenMeta};
