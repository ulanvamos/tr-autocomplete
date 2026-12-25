//! The innermost loop of the model for Apple Silicon and other 64-bit ARM processors.

use std::arch::aarch64::*;

use crate::gguf::f16_to_f32;

/// Bytes of a `Q8_0` block: a half-precision scale and 32 weights.
const BLOCK: usize = 34;

/// Dot product of a `Q8_0` row with an input quantised in blocks of 32.
pub(crate) fn dot_q8_0_q8_0(row: &[u8], qx: &[i8], x_scales: &[f32]) -> f32 {
    let blocks = row.len() / BLOCK;
    assert!(qx.len() >= blocks * 32 && x_scales.len() >= blocks);
    let mut sum = 0.0;
    for (b, block) in row.chunks_exact(BLOCK).enumerate() {
        // SAFETY: Every processor of this kind has NEON. The block has 32 weights after its scale,
        // and the length of `qx` was checked above.
        let dot = unsafe {
            let (w, x) = (block.as_ptr().add(2).cast::<i8>(), qx.as_ptr().add(b * 32));
            let half = |at: usize| {
                let (w, x) = (vld1q_s8(w.add(at)), vld1q_s8(x.add(at)));
                // The products fit 16 bits, their sums in pairs need 32.
                let low = vmull_s8(vget_low_s8(w), vget_low_s8(x));
                vpadalq_s16(vpaddlq_s16(low), vmull_high_s8(w, x))
            };
            vaddvq_s32(vaddq_s32(half(0), half(16)))
        };
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        sum += dot as f32 * (scale * x_scales[b]);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_loop_agrees_with_plain_arithmetic() {
        // Every pair of extremes, and values without a pattern.
        let weights: Vec<i8> = (0..96_i32)
            .map(|i| [-128, 127, -1, (i * 37 % 251 - 125) as i8][i as usize % 4])
            .collect();
        let input: Vec<i8> = (0..96_i32)
            .map(|i| [127, -127, (i * 91 % 253 - 126) as i8][i as usize % 3])
            .collect();
        let (half, scales) = (0x3800_u16, [0.25_f32, 2.0, 0.5]);
        let mut row = Vec::new();
        for block in weights.chunks(32) {
            row.extend(half.to_le_bytes());
            row.extend(block.iter().map(|w| *w as u8));
        }
        let expected: f32 = (0..3)
            .map(|b| {
                let at = b * 32..b * 32 + 32;
                let dot: i32 = at.map(|i| i32::from(weights[i]) * i32::from(input[i])).sum();
                dot as f32 * (0.5 * scales[b])
            })
            .sum();
        assert_eq!(dot_q8_0_q8_0(&row, &input, &scales), expected);
    }
}
