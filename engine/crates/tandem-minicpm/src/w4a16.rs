//! Compressed-tensors INT4 W4A16 group-128 layout helpers.
//!
//! Checkpoint tensor `weight_packed` is `I32 [N, K/8]`; each int32 packs 8
//! consecutive K nibbles for one output row (`k = 8*w + j` in bits
//! `4*j..4*j+3`, little-endian). Its little-endian bytes are already the
//! runtime `[N, K/2]` uint8 layout with low nibble = even k, high nibble = odd
//! k, so a Tandem aligned pack can map the payload without bit shuffling.
//! Symmetric zero point is 8 (`value = (nibble - 8) * scale`), with one BF16
//! scale per 128 K elements and output channel (`weight_scale` is `[N, K/128]`).
use tandem_core::bf16::bf16_to_f32;

pub const GROUP_SIZE: usize = 128;
pub const ZERO_POINT: i8 = 8;
pub const VALUES_PER_I32: usize = 8;
pub const ALIGN: u64 = 256;

/// Signed int4 values for `k = word_index*8 + j` (range -8..=7).
pub fn unpack_i32_word(word: i32) -> [i8; VALUES_PER_I32] {
    let mut out = [0i8; VALUES_PER_I32];
    for (j, o) in out.iter_mut().enumerate() {
        let nibble = ((word >> (4 * j)) & 0xF) as i8;
        *o = nibble - ZERO_POINT;
    }
    out
}

/// Signed int4 values for the runtime uint8 layout (low nibble = even k, high = odd k).
pub fn unpack_u8_byte(byte: u8) -> [i8; 2] {
    [(byte & 0xF) as i8 - ZERO_POINT, (byte >> 4) as i8 - ZERO_POINT]
}

/// Runtime uint8 bytes for a checkpoint int32 row (lossless byte copy).
pub fn row_i32_to_u8_bytes(row_words: &[i32]) -> Vec<u8> {
    row_words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub fn is_aligned_256(offset: u64) -> bool {
    offset % ALIGN == 0
}

/// Dequantize one checkpoint row into f32 (`x` is not applied).
pub fn dequant_row_i32(row_words: &[i32], scales_bf16: &[u16], k: usize) -> Result<Vec<f32>, String> {
    let want_words = k / VALUES_PER_I32;
    let want_scales = k / GROUP_SIZE;
    if k % GROUP_SIZE != 0 || row_words.len() != want_words || scales_bf16.len() != want_scales {
        return Err(format!(
            "dequant_row_i32: k={k} row_words={} scales={} (want {want_words}, {want_scales})",
            row_words.len(), scales_bf16.len()));
    }
    let mut out = vec![0f32; k];
    for (w, &word) in row_words.iter().enumerate() {
        let vals = unpack_i32_word(word);
        for (j, &v) in vals.iter().enumerate() {
            let kk = w * VALUES_PER_I32 + j;
            let scale = bf16_to_f32(scales_bf16[kk / GROUP_SIZE]);
            out[kk] = v as f32 * scale;
        }
    }
    Ok(out)
}

/// Dequantize one row from the runtime `[N, K/2]` uint8 layout.
pub fn dequant_row_u8(row_bytes: &[u8], scales_bf16: &[u16], k: usize) -> Result<Vec<f32>, String> {
    let want_bytes = k / 2;
    let want_scales = k / GROUP_SIZE;
    if k % GROUP_SIZE != 0 || row_bytes.len() != want_bytes || scales_bf16.len() != want_scales {
        return Err(format!(
            "dequant_row_u8: k={k} row_bytes={} scales={} (want {want_bytes}, {want_scales})",
            row_bytes.len(), scales_bf16.len()));
    }
    let mut out = vec![0f32; k];
    for (b, &byte) in row_bytes.iter().enumerate() {
        let vals = unpack_u8_byte(byte);
        for (j, &v) in vals.iter().enumerate() {
            let kk = b * 2 + j;
            let scale = bf16_to_f32(scales_bf16[kk / GROUP_SIZE]);
            out[kk] = v as f32 * scale;
        }
    }
    Ok(out)
}

/// Reference dot product of one W4A16 row with an f32 vector (oracle for HIP kernels).
pub fn gemv_ref_row(row_words: &[i32], scales_bf16: &[u16], x: &[f32]) -> Result<f32, String> {
    let row = dequant_row_i32(row_words, scales_bf16, x.len())?;
    Ok(row.iter().zip(x).map(|(w, v)| w * v).sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tandem_core::bf16::f32_to_bf16;

    #[test]
    fn unpack_word_nibble_order() {
        // nibbles 0..7 -> signed -8..-1
        assert_eq!(unpack_i32_word(0x7654_3210u32 as i32), [-8, -7, -6, -5, -4, -3, -2, -1]);
        // nibbles 8..15 -> signed 0..7
        assert_eq!(unpack_i32_word(0xFEDC_BA98u32 as i32), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(unpack_u8_byte(0x10), [-8, -7]);
        assert_eq!(unpack_u8_byte(0xFE), [6, 7]);
    }

    #[test]
    fn row_bytes_and_dequant_match_between_layouts() {
        let k = 256;
        let words: Vec<i32> = (0..k / 8).map(|i| {
            ((i * 7) as u32).wrapping_mul(0x1111_1111).wrapping_add(0x89AB_CDEF) as i32
        }).collect();
        let scales: Vec<u16> = (0..k / GROUP_SIZE).map(|i| f32_to_bf16(0.01 * (i as f32 + 1.0))).collect();
        let bytes = row_i32_to_u8_bytes(&words);
        assert_eq!(bytes.len(), k / 2);
        let d_words = dequant_row_i32(&words, &scales, k).unwrap();
        let d_bytes = dequant_row_u8(&bytes, &scales, k).unwrap();
        assert_eq!(d_words, d_bytes);
        // word layout must equal LE byte layout
        for (w, &word) in words.iter().enumerate() {
            let le = word.to_le_bytes();
            assert_eq!(&bytes[w * 4..w * 4 + 4], &le);
        }
        // first k=0 value: nibble 0 of word 0, scale group 0
        let v0 = unpack_i32_word(words[0])[0] as f32 * bf16_to_f32(scales[0]);
        assert!((d_words[0] - v0).abs() < 1e-9);
    }

    #[test]
    fn gemv_ref_row_applies_group_scales() {
        let k = 128;
        // all values = 1 (nibble 9) -> dequant = scale for all k
        let word = 0x9999_9999u32 as i32;
        let words = vec![word; k / 8];
        let scales = vec![f32_to_bf16(0.5)];
        let x = vec![1.0f32; k];
        let y = gemv_ref_row(&words, &scales, &x).unwrap();
        assert!((y - 64.0).abs() < 1e-3); // 128 * 1 * 0.5
    }

    #[test]
    fn alignment_helper() {
        assert!(is_aligned_256(0));
        assert!(is_aligned_256(524288));
        assert!(!is_aligned_256(524280));
    }
}
