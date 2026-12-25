//! Reads from a GGUF model file how its tokenizer handles the space between words.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::answer::SpaceStyle;

/// GPT-2 style vocabularies write a space as UTF-8 `Ġ` (`0xC4 0xA0`).
const SPACE_UTF8: &[u8; 2] = b"\xC4\xA0";
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
/// No text in a model's header is longer than this; a damaged file is not read further.
const MAX_TEXT: u64 = 16 * 1024 * 1024;

/// Where the word pieces of the model at `path` carry the space. [`SpaceStyle::First`], the usual
/// case, if the file cannot be read.
#[must_use]
pub fn space_style(path: &Path) -> SpaceStyle {
    match File::open(path).and_then(|f| read_space_style(BufReader::with_capacity(64 * 1024, f))) {
        Ok(Some(style)) => style,
        _ => SpaceStyle::First,
    }
}

fn read_space_style<R: Read + Seek>(mut r: R) -> io::Result<Option<SpaceStyle>> {
    if &read_bytes::<4, _>(&mut r)? != b"GGUF" {
        return Ok(None);
    }
    let _version = read_u32(&mut r)?;
    let _tensors = read_u64(&mut r)?;
    let entries = read_u64(&mut r)?;
    let mut scratch = Vec::with_capacity(256);
    for _ in 0..entries {
        read_text_into(&mut r, &mut scratch)?;
        let kind = read_u32(&mut r)?;
        if scratch.as_slice() == b"tokenizer.ggml.tokens" && kind == TYPE_ARRAY {
            let _strings = read_u32(&mut r)?;
            let count = read_u64(&mut r)?;
            let (mut first, mut last) = (0u64, 0u64);
            for _ in 0..count {
                read_text_into(&mut r, &mut scratch)?;
                let b = scratch.as_slice();
                // Skip tokens made exclusively of `Ġ` characters.
                let all_space = !b.is_empty()
                    && b.len().is_multiple_of(2)
                    && b.as_chunks::<2>().0.iter().all(|c| c == SPACE_UTF8);
                if !all_space {
                    first += u64::from(b.starts_with(SPACE_UTF8));
                    last += u64::from(b.ends_with(SPACE_UTF8));
                }
            }
            let style = if last > first { SpaceStyle::Last } else { SpaceStyle::First };
            return Ok(Some(style));
        }
        skip_value(&mut r, kind)?;
    }
    Ok(None)
}

fn skip_value<R: Read + Seek>(r: &mut R, kind: u32) -> io::Result<()> {
    if kind == TYPE_STRING {
        let len = read_u64(r)?;
        if len > MAX_TEXT {
            return Err(io::ErrorKind::InvalidData.into());
        }
        return skip(r, len);
    }
    if kind != TYPE_ARRAY {
        return skip(r, size_of(kind)?);
    }
    let of = read_u32(r)?;
    let count = read_u64(r)?;
    if of == TYPE_STRING {
        for _ in 0..count {
            let len = read_u64(r)?;
            if len > MAX_TEXT {
                return Err(io::ErrorKind::InvalidData.into());
            }
            skip(r, len)?;
        }
        return Ok(());
    }
    skip(r, size_of(of)?.checked_mul(count).ok_or(io::ErrorKind::InvalidData)?)
}

fn size_of(kind: u32) -> io::Result<u64> {
    Ok(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return Err(io::ErrorKind::InvalidData.into()),
    })
}

fn skip<R: Seek>(r: &mut R, bytes: u64) -> io::Result<()> {
    let bytes = i64::try_from(bytes).map_err(|_| io::ErrorKind::InvalidData)?;
    r.seek(SeekFrom::Current(bytes)).map(drop)
}

fn read_text_into<R: Read>(r: &mut R, buf: &mut Vec<u8>) -> io::Result<()> {
    let len = read_u64(r)?;
    if len > MAX_TEXT {
        return Err(io::ErrorKind::InvalidData.into());
    }
    buf.resize(len as usize, 0);
    r.read_exact(buf)
}

fn read_bytes<const N: usize, R: Read>(r: &mut R) -> io::Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    read_bytes(r).map(u32::from_le_bytes)
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    read_bytes(r).map(u64::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(pieces: &[&str]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        text(&mut b, "general.name");
        b.extend(TYPE_STRING.to_le_bytes());
        text(&mut b, "deneme");
        text(&mut b, "numbers");
        b.extend(TYPE_ARRAY.to_le_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend([0; 8]);
        text(&mut b, "tokenizer.ggml.tokens");
        b.extend(TYPE_ARRAY.to_le_bytes());
        b.extend(TYPE_STRING.to_le_bytes());
        b.extend((pieces.len() as u64).to_le_bytes());
        for p in pieces {
            text(&mut b, p);
        }
        b
    }

    #[test]
    fn the_vocabulary_tells_where_the_space_is() {
        let style = |pieces: &[&str]| read_space_style(io::Cursor::new(model(pieces))).unwrap();
        assert_eq!(style(&["Ġ", "en", "Ġbir", "Ġve"]), Some(SpaceStyle::First));
        assert_eq!(style(&["Ġ", "enĠ", "birĠ", "Ġve"]), Some(SpaceStyle::Last));
        assert!(read_space_style(io::Cursor::new(b"GGUF\x03".to_vec())).is_err());
        assert_eq!(space_style(Path::new("yok.gguf")), SpaceStyle::First);
    }
}
