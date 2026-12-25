//! Reads from a zip how much space its files take.

/// Sum of the unpacked file sizes, or 0 if `zip` is not a plain zip file.
#[must_use]
pub fn unpacked_size(zip: &[u8]) -> u64 {
    sum(zip).unwrap_or(0)
}

fn sum(zip: &[u8]) -> Option<u64> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(zip.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(zip.get(at..at + 4)?.try_into().ok()?));
    // The directory's end record is the last thing in the file, before an optional comment.
    let end = (0..=zip.len().checked_sub(22)?)
        .rev()
        .take(66_000)
        .find(|&i| zip[i..].starts_with(b"PK\x05\x06"))?;
    let mut at = u32_at(end + 16)? as usize;
    let mut total = 0;
    for _ in 0..u16_at(end + 10)? {
        if !zip.get(at..)?.starts_with(b"PK\x01\x02") {
            return None;
        }
        total += u64::from(u32_at(at + 24)?);
        let texts = [28, 30, 32].map(|o| u16_at(at + o).map(usize::from));
        at += 46 + texts.into_iter().sum::<Option<usize>>()?;
    }
    Some(total)
}

#[cfg(test)]
mod tests {
    use super::unpacked_size;

    #[test]
    fn sizes_come_from_the_directory() {
        let mut zip = b"file data".to_vec();
        let start = zip.len() as u32;
        for (name, size) in [("a.txt", 1000u32), ("folder/b.bin", 234)] {
            let mut entry = vec![0u8; 46];
            entry[..4].copy_from_slice(b"PK\x01\x02");
            entry[24..28].copy_from_slice(&size.to_le_bytes());
            entry[28..30].copy_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend(entry);
            zip.extend(name.as_bytes());
        }
        let mut end = vec![0u8; 22];
        end[..4].copy_from_slice(b"PK\x05\x06");
        end[10..12].copy_from_slice(&2u16.to_le_bytes());
        end[16..20].copy_from_slice(&start.to_le_bytes());
        zip.extend(end);
        assert_eq!(unpacked_size(&zip), 1234);
        assert_eq!(unpacked_size(b""), 0);
        assert_eq!(unpacked_size(&zip[..30]), 0);
    }
}
