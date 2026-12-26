//! Privacy-hardened, per-application Turkish style profile store.
//!
//! Combines:
//! - [`pii`]: strict PII, financial identifier, URL/email, OTP, and high-entropy secret filtering.
//! - [`dpapi`]: Windows DPAPI (`CryptProtectData` / `CryptUnprotectData`) encryption wrapper.
//! - [`store`]: 3-session promotion gate and adaptive per-app n-gram weighting backed by
//!   encrypted `redb` persistence.

pub mod background;
pub mod dpapi;
pub mod learnable;
pub mod pii;
pub mod store;

pub use background::BackgroundWrite;
pub use dpapi::{protect, unprotect};
pub use learnable::{context_of_chunk, learnable_words, password_may_follow, LearnableWord};
pub use pii::{
    is_sensitive_chunk, is_sensitive_or_pii, is_valid_luhn_card, is_valid_tckn, is_valid_tr_iban,
    holds_the_named_password, names_a_password, shannon_entropy,
};
pub use store::{
    LocalStyleProfile, PromotedEntry, StagingEntry, StyleProfileError, MIN_SESSIONS_FOR_PROMOTION,
};
