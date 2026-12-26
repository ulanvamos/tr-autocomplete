//! Pure-Rust ByteLevel BPE tokenizer loaded directly from GGUF header metadata
//! (`tokenizer.ggml.tokens` & `tokenizer.ggml.merges`), with precomputed Turkish
//! word-start / word-continuation token masks for zero-overhead space-boundary decoding.

use std::borrow::Cow;
use std::collections::HashMap;

use core_types::{is_apostrophe, tr_to_lowercase};
use unicode_normalization::{is_nfc_quick, IsNormalized, UnicodeNormalization};

use crate::gguf::{GgufError, GgufFile, MetadataValue};

/// Precomputed per-token classification for ultra-fast Turkish autocomplete decoding.
#[derive(Debug, Clone)]
pub struct TokenMeta {
    /// Decoded UTF-8 string for this token (lossy if single incomplete UTF-8 byte).
    pub text: String,
    /// Raw bytes represented by this token.
    pub raw_bytes: Vec<u8>,
    /// True when this token begins with ASCII space `' '` followed by a Turkish/Latin letter
    /// and contains only word characters (`letters / digits / word-internal apostrophe`).
    pub is_space_word_start: bool,
    /// True when this token has NO leading whitespace and consists solely of letters or
    /// apostrophe (valid suffix continuation of a multi-token Turkish word).
    pub is_word_cont: bool,
    /// Turkish-lowercased trimmed text (used for fast mid-word prefix matching).
    pub lower_trimmed: String,
    /// True for special/control tokens (`<s>`, `</s>`, `<pad>`, `<|...|>`).
    pub is_special: bool,
}

/// Pure-Rust GPT-2 / Llama-3 ByteLevel BPE tokenizer built directly from a `.gguf` file.
pub struct BpeTokenizer {
    pub vocab_size: usize,
    pub bos_id: u32,
    pub eos_id: u32,
    pub tokens: Vec<TokenMeta>,
    /// Direct raw-UTF8-bytes -> token ID map for zero-alloc whole-piece fast path.
    raw_bytes_to_id: HashMap<Vec<u8>, u32>,
    /// Direct byte value (0..=255) -> single-byte BPE token ID.
    byte_to_id: [u32; 256],
    /// Integer-keyed BPE merge table: `(left_id, right_id) -> (rank, merged_id)`.
    merge_ranks: HashMap<(u32, u32), (u32, u32)>,
}

impl BpeTokenizer {
    /// Loads the BPE vocabulary and merges directly from GGUF metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let raw_tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_string_array)
            .ok_or_else(|| GgufError::MissingMetadata("tokenizer.ggml.tokens".into()))?;

        let raw_merges: &[String] = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(MetadataValue::as_string_array)
            .unwrap_or(&[]);

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(MetadataValue::as_u32)
            .unwrap_or(1);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(MetadataValue::as_u32)
            .unwrap_or(2);

        let token_types: Option<&[i32]> = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| match v {
                MetadataValue::I32Array(a) => Some(a.as_slice()),
                _ => None,
            });

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        let vocab_size = raw_tokens.len();
        let mut tokens = Vec::with_capacity(vocab_size);
        let mut token_to_id: HashMap<&str, u32> = HashMap::with_capacity(vocab_size * 2);
        let mut raw_bytes_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_size * 2);

        for (idx, tok_str) in raw_tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok_str.as_str(), id);
            let is_ctrl_type = token_types
                .and_then(|tt| tt.get(idx))
                .is_some_and(|&t| t == 3 || t == 4); // GGML_TOKEN_TYPE_CONTROL=3, USER_DEFINED=4
            let is_special = is_ctrl_type
                || id == bos_id
                || id == eos_id
                || (tok_str.starts_with('<') && tok_str.ends_with('>') && tok_str.len() >= 3);

            let (raw_bytes, text) = if is_special {
                (tok_str.as_bytes().to_vec(), tok_str.clone())
            } else {
                let bytes = decode_gpt2_piece(tok_str, &char_to_byte);
                let s = String::from_utf8_lossy(&bytes).into_owned();
                raw_bytes_to_id.entry(bytes.clone()).or_insert(id);
                (bytes, s)
            };

            let (is_space_word_start, is_word_cont, lower_trimmed) = if is_special {
                (false, false, String::new())
            } else {
                classify_token_text(&text)
            };

            tokens.push(TokenMeta {
                text,
                raw_bytes,
                is_space_word_start,
                is_word_cont,
                lower_trimmed,
                is_special,
            });
        }

        let mut byte_to_id = [u32::MAX; 256];
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = byte_to_char[b].encode_utf8(&mut char_buf);
            if let Some(&id) = token_to_id.get(s) {
                byte_to_id[b] = id;
            }
        }

        let mut merge_ranks: HashMap<(u32, u32), (u32, u32)> =
            HashMap::with_capacity(raw_merges.len() * 2);
        let mut merged_buf = String::with_capacity(64);
        for (rank, line) in raw_merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
                    merged_buf.clear();
                    merged_buf.push_str(a);
                    merged_buf.push_str(b);
                    if let Some(&merged_id) = token_to_id.get(merged_buf.as_str()) {
                        merge_ranks.insert((id_a, id_b), (rank as u32, merged_id));
                    }
                }
            }
        }

        Ok(Self {
            vocab_size,
            bos_id,
            eos_id,
            tokens,
            raw_bytes_to_id,
            byte_to_id,
            merge_ranks,
        })
    }

    /// Encodes a UTF-8 Turkish string into BPE token IDs (optionally prepending `bos_id`).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let nfc: Cow<'_, str> = if text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes
        {
            Cow::Borrowed(text)
        } else {
            Cow::Owned(text.nfc().collect())
        };
        let mut out = Vec::with_capacity(nfc.len() / 3 + 2);
        let mut scratch = Vec::with_capacity(32);
        if add_bos {
            out.push(self.bos_id);
        }
        for piece in pretokenize_llama3(&nfc) {
            self.encode_piece(piece, &mut scratch, &mut out);
        }
        out
    }

    /// Decodes a sequence of token IDs back into a lossless UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(meta) = self.tokens.get(id as usize) {
                if !meta.is_special {
                    bytes.extend_from_slice(&meta.raw_bytes);
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn encode_piece(&self, piece: &str, syms: &mut Vec<u32>, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return;
        }
        // Fast path: whole pre-tokenized piece is already a single vocab token (zero allocations!)
        if let Some(&id) = self.raw_bytes_to_id.get(bytes) {
            out.push(id);
            return;
        }

        syms.clear();
        for &b in bytes {
            let id = self.byte_to_id[b as usize];
            if id != u32::MAX {
                syms.push(id);
            }
        }
        if syms.is_empty() {
            return;
        }

        // Standard BPE greedy lowest-rank merge loop using pure u32 integer IDs (zero heap allocs!)
        while syms.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..(syms.len() - 1) {
                if let Some(&(r, merged_id)) = self.merge_ranks.get(&(syms[i], syms[i + 1])) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                        best_merged = merged_id;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            syms[best_idx] = best_merged;
            syms.remove(best_idx + 1);
        }

        out.extend_from_slice(syms);
    }
}

/// Classifies a decoded UTF-8 token piece for Turkish autocomplete decoding.
fn classify_token_text(text: &str) -> (bool, bool, String) {
    if text.is_empty() || text.contains('\u{FFFD}') {
        return (false, false, String::new());
    }
    let mut chars = text.chars();
    let first = match chars.next() {
        Some(c) => c,
        None => return (false, false, String::new()),
    };

    if first == ' ' {
        let rest = &text[1..];
        if rest.is_empty() {
            return (false, false, String::new());
        }
        let mut rchars = rest.chars();
        let Some(c0) = rchars.next() else {
            return (false, false, String::new());
        };
        if !c0.is_alphabetic() {
            return (false, false, String::new());
        }
        let all_word = rest
            .chars()
            .all(|c| c.is_alphanumeric() || is_apostrophe(c));
        if all_word {
            return (true, false, tr_to_lowercase(rest));
        }
        return (false, false, String::new());
    }

    if first.is_whitespace() {
        return (false, false, String::new());
    }

    let is_cont = text
        .chars()
        .all(|c| c.is_alphabetic() || is_apostrophe(c));
    let lower = if is_cont {
        tr_to_lowercase(text)
    } else {
        String::new()
    };
    (false, is_cont, lower)
}

/// Llama-3 / Turkish Unicode pre-tokenizer matching:
/// `[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`
pub fn pretokenize_llama3(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let ch = text[i..].chars().next().unwrap();
        let clen = ch.len_utf8();

        // Case 1: Optional single non-(CR/LF/letter/digit) prefix followed by 1+ Unicode letters
        // (This keeps a single leading space `' '` glued onto the start of each word!)
        if ch.is_alphabetic() {
            let start = i;
            i += clen;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        if ch != '\r' && ch != '\n' && !ch.is_numeric() {
            let next_i = i + clen;
            if next_i < len {
                let nch = text[next_i..].chars().next().unwrap();
                if nch.is_alphabetic() {
                    let start = i;
                    i = next_i + nch.len_utf8();
                    while i < len {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
            }
        }

        // Case 2: 1..=3 digits
        if ch.is_numeric() {
            let start = i;
            let mut count = 0;
            while i < len && count < 3 {
                let c = text[i..].chars().next().unwrap();
                if c.is_numeric() {
                    i += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // Case 3: Newline run or whitespace ending in newline
        if ch == '\r' || ch == '\n' {
            let start = i;
            i += clen;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c == '\r' || c == '\n' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // Case 4: Optional single space + 1+ punctuation/symbols + optional newlines
        if ch == ' ' {
            let next_i = i + 1;
            if next_i < len {
                let nch = text[next_i..].chars().next().unwrap();
                if !nch.is_whitespace() && !nch.is_alphanumeric() {
                    let start = i;
                    i = next_i + nch.len_utf8();
                    while i < len {
                        let c = text[i..].chars().next().unwrap();
                        if !c.is_whitespace() && !c.is_alphanumeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    while i < len {
                        let c = text[i..].chars().next().unwrap();
                        if c == '\r' || c == '\n' {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
            }
        }

        // Case 5: Punctuation / symbols without leading space
        if !ch.is_whitespace() && !ch.is_alphanumeric() {
            let start = i;
            i += clen;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphanumeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c == '\r' || c == '\n' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // Case 6: Whitespace runs (preserving final space for next word if followed by non-ws)
        let start = i;
        let mut j = i;
        while j < len {
            let c = text[j..].chars().next().unwrap();
            if c.is_whitespace() {
                if c == '\r' || c == '\n' {
                    j += c.len_utf8();
                    i = j;
                    pieces.push(&text[start..i]);
                    break;
                }
                j += c.len_utf8();
            } else {
                break;
            }
        }
        if i == start {
            // Pure horizontal whitespace run of length j - start
            if j < len && j - start > 1 {
                // Leave last single space attached to the following token
                let prev_end = j - 1;
                pieces.push(&text[start..prev_end]);
                i = prev_end;
            } else {
                pieces.push(&text[start..j]);
                i = j;
            }
        }
    }

    pieces
}

/// Standard GPT-2 `bytes_to_unicode()` bijection mapping every byte `0..=255` to a printable char.
pub(crate) fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(33u32..=126);
    bs.extend(161u32..=172);
    bs.extend(174u32..=255);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

fn decode_gpt2_piece(piece: &str, char_to_byte: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(&b) = char_to_byte.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            out.extend_from_slice(s.as_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_keeps_leading_space_on_turkish_words() {
        let pieces = pretokenize_llama3("Bugün hava çok güzel, docker'da 1234 çalışıyor.");
        assert_eq!(pieces[0], "Bugün");
        assert_eq!(pieces[1], " hava");
        assert_eq!(pieces[2], " çok");
        assert_eq!(pieces[3], " güzel");
        assert_eq!(pieces[4], ",");
        assert_eq!(pieces[5], " docker");
        assert_eq!(pieces[6], "'da");
        assert_eq!(pieces[7], " ");
        assert_eq!(pieces[8], "123");
        assert_eq!(pieces[9], "4");
        assert_eq!(pieces[10], " çalışıyor");
        assert_eq!(pieces[11], ".");
    }

    #[test]
    fn byte_tables_are_bijection() {
        let (b2c, c2b) = build_gpt2_byte_tables();
        assert_eq!(c2b.len(), 256);
        for b in 0u8..=255 {
            assert_eq!(c2b[&b2c[b as usize]], b);
        }
        assert_eq!(b2c[b' ' as usize], 'Ġ');
    }
}
