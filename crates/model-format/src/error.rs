use core_types::CoreError;
use thiserror::Error;

/// Errors produced when building, validating, or memory-mapping model bundle files.
#[derive(Debug, Error)]
pub enum ModelFormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("FST error: {0}")]
    Fst(#[from] fst::Error),

    #[error("invalid magic header in {file}")]
    InvalidMagic { file: &'static str },

    #[error("unsupported format version {found} in {file} (expected {expected})")]
    UnsupportedVersion {
        file: &'static str,
        found: u32,
        expected: u32,
    },

    #[error("corrupted or truncated binary section: {0}")]
    Corrupted(String),

    #[error("unaligned binary section: {0}")]
    Unaligned(String),

    #[error("vocabulary size {size} exceeds maximum {max}")]
    VocabTooLarge { size: usize, max: usize },

    #[error("duplicate vocabulary key: {0}")]
    DuplicateKey(String),

    #[error("invalid word_id {word_id} for vocab_size {vocab_size}")]
    InvalidWordId { word_id: u32, vocab_size: usize },

    #[error("big-endian host architecture is not supported for zero-copy mmap")]
    UnsupportedEndian,
}

impl From<ModelFormatError> for CoreError {
    fn from(err: ModelFormatError) -> Self {
        match err {
            ModelFormatError::Io(io_err) => CoreError::Io(io_err),
            other => CoreError::InvalidFormat(other.to_string()),
        }
    }
}
