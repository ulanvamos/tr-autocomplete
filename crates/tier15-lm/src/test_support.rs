//! Models for tests. The real model is not part of the repository, so whatever does not depend on
//! what it predicts is tested with [`tiny_model`]. Not used by the application.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::tokenizer::build_gpt2_byte_tables;

/// Finds the real model from `manifest_dir`, also from a git worktree below the repository. The
/// variable `TRFLOW_TEST_MODEL` can name one that is somewhere else.
/// Without it says on the screen that `test` is skipped; a passing test's own output is hidden.
#[must_use]
pub fn real_model(manifest_dir: &str, test: &str) -> Option<PathBuf> {
    let file = "artifacts/tier15/trflow-30m-q8_0.gguf";
    let named = std::env::var_os("TRFLOW_TEST_MODEL").map(PathBuf::from);
    let found = named
        .into_iter()
        .chain(Path::new(manifest_dir).ancestors().map(|dir| dir.join(file)))
        .find(|path| path.is_file());
    if found.is_none() {
        let _ = writeln!(std::io::stderr(), "ATLANDI (model dosyası yok): {test}");
    }
    found
}

/// A model that loads and answers like any other but finds everything equally likely. All tests
/// share one small file in the temporary folder, because a loaded model cannot be deleted.
#[must_use]
pub fn tiny_model() -> PathBuf {
    static WRITTEN: OnceLock<PathBuf> = OnceLock::new();
    WRITTEN
        .get_or_init(|| {
            let bytes = tiny_model_bytes();
            let path = std::env::temp_dir().join(format!("trflow-test-model-{}.gguf", bytes.len()));
            if std::fs::read(&path).ok().as_ref() != Some(&bytes) {
                let own = path.with_extension(format!("{}.tmp", std::process::id()));
                std::fs::write(&own, &bytes).expect("temporary folder is writable");
                if std::fs::rename(&own, &path).is_err() {
                    // Another test program was faster and has the same file open.
                    let _ = std::fs::remove_file(&own);
                }
            }
            path
        })
        .clone()
}

fn tiny_model_bytes() -> Vec<u8> {
    const DIM: u64 = 32;
    let (byte_to_char, _) = build_gpt2_byte_tables();
    let mut tokens: Vec<String> = ["<unk>", "<s>", "</s>"].map(String::from).to_vec();
    tokens.extend(byte_to_char.iter().map(|c| c.to_string()));
    tokens.extend(["ve", "bir", "merhaba"].map(|w| format!("\u{0120}{w}")));
    let vocab = tokens.len() as u64;

    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    let numbers = [
        ("llama.embedding_length", DIM as u32),
        ("llama.block_count", 1),
        ("llama.attention.head_count", 2),
        ("llama.feed_forward_length", DIM as u32),
        ("llama.context_length", 512),
    ];
    let matrices = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![DIM, vocab]),
        ("output_norm.weight".into(), vec![DIM]),
        ("blk.0.attn_norm.weight".into(), vec![DIM]),
        ("blk.0.ffn_norm.weight".into(), vec![DIM]),
    ];
    tensors.extend(matrices.map(|m| (format!("blk.0.{m}.weight"), vec![DIM, DIM])));

    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((numbers.len() as u64 + 1).to_le_bytes());
    for (key, value) in numbers {
        text(&mut out, key);
        out.extend(4u32.to_le_bytes()); // u32
        out.extend(value.to_le_bytes());
    }
    text(&mut out, "tokenizer.ggml.tokens");
    out.extend(9u32.to_le_bytes()); // array
    out.extend(8u32.to_le_bytes()); // of strings
    out.extend(vocab.to_le_bytes());
    for token in &tokens {
        text(&mut out, token);
    }
    let mut size = 0u64;
    for (name, dims) in &tensors {
        text(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(0u32.to_le_bytes()); // f32
        out.extend(size.to_le_bytes());
        size += dims.iter().product::<u64>() * 4;
    }
    out.resize(out.len().next_multiple_of(32) + size as usize, 0);
    out
}

#[cfg(test)]
mod tests {
    use crate::Tier15Model;

    #[test]
    fn the_tiny_model_loads_and_answers() {
        let model = Tier15Model::open(super::tiny_model(), 1).unwrap();
        let next = model.next_words(&mut model.new_state(), "Bugün hava", 2);
        assert_eq!(model.pieces(&next, "mer", 5).pieces[0].word, "merhaba");
    }
}
