//! Offline Turkish corpus builder library: cleaning, synthetic TR+EN tech generation,
//! OOM-safe two-pass 64-shard counting, offline bootstrap seed corpus, and strict 4-gate QA.

pub mod clean;
pub mod seed;
pub mod sharded;
pub mod tech_synth;
pub mod verify;
