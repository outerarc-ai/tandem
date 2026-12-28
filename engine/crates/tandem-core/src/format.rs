//! 395-native W8A8 ConvRot format (see `docs/model.md`).
//!
//! - rotation: group-256 regular Hadamard `H_256 = h4^{⊗4}` (4 radix-4 stages,
//!   strides 64,16,4,1), scaled by 1/16. NOT the Sylvester FWHT;
//! - weights: `scale = max(|row|, 1e-8) / 127`, round-away-from-zero of `r/scale`;
//! - activations: `scale = max(|row|, 1e-6) / 127`, `round_away(r * (1/scale))`;
//! - NPU packed B: `pack_b_i8_ws` layout with per-chunk f32 weight scales.
use crate::bf16::bf16_to_f32;
pub const GROUP: usize = 256;
/// Base 4x4 regular Hadamard matrix (symmetric: `h4^T == h4`).
const H4: [[f32; 4]; 4] = [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]];
/// In-place normalized 256-point regular Hadamard transform.
#[inline]
pub fn hadamard256_inplace(v: &mut [f32; GROUP]) {
    for &s in &[64usize, 16, 4, 1] {
        for base in (0..GROUP).step_by(4 * s) {
            for j in 0..s {
                let (x0, x1, x2, x3) = (v[base + j], v[base + s + j], v[base + 2 * s + j], v[base + 3 * s + j]);
                for (r, row) in H4.iter().enumerate() {
                    v[base + r * s + j] = row[0] * x0 + row[1] * x1 + row[2] * x2 + row[3] * x3; } } } }
    for x in v.iter_mut() {
        *x *= 1.0 / 16.0; }
}
/// Rotate each row of an `[rows, k]` f32 matrix in place (k % 256 == 0).
pub fn rotate_rows_inplace(x: &mut [f32], rows: usize, k: usize) {
    assert_eq!(x.len(), rows * k, "rotate_rows_inplace: shape mismatch");
    assert!(k % GROUP == 0, "rotate_rows_inplace: k must be a multiple of 256");
    for row in x.chunks_exact_mut(k) {
        for g in row.chunks_exact_mut(GROUP) {
            hadamard256_inplace(g.try_into().expect("chunk is 256 wide")); } }
}
/// Python-style round-away-from-zero: `where(v>=0, floor(v+0.5), ceil(v-0.5))`.
#[inline]
pub fn round_away(v: f32) -> f32 {
    if v >= 0.0 { (v + 0.5).floor() } else { (v - 0.5).ceil() }
}
#[inline]
fn quant_one(v: f32) -> i8 {
    round_away(v).clamp(-127.0, 127.0) as i8
}
fn quant_rows(xr: &[f32], rows: usize, k: usize, div: bool, floor: f32) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(xr.len(), rows * k, "quant_rows: shape mismatch");
    let (mut q, mut scales) = (vec![0i8; rows * k], vec![0f32; rows]);
    for r in 0..rows {
        let row = &xr[r * k..(r + 1) * k];
        let amax = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let scale = if div { amax.max(floor) / 127.0 } else { amax.max(floor) * (1.0 / 127.0) };
        scales[r] = scale;
        for (o, &v) in q[r * k..(r + 1) * k].iter_mut().zip(row) {
            *o = quant_one(if div { v / scale } else { v * (1.0 / scale) }); } }
    (q, scales)
}
/// Rotate + per-row quantize an `[rows, k]` f32 activation matrix (Triton reference).
pub fn rotate_quantize_activation(x: &[f32], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(x.len(), rows * k, "rotate_quantize_activation: shape mismatch");
    let mut rot = x.to_vec();
    rotate_rows_inplace(&mut rot, rows, k);
    quant_rows(&rot, rows, k, false, 1e-6)
}
/// Quantize an already-rotated `[rows, k]` matrix per row (weight reference).
pub fn quantize_rotated_rows(xr: &[f32], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    quant_rows(xr, rows, k, true, 1e-8)
}
/// Rotate a bf16 `[n, k]` weight and quantize per output channel.
pub fn rotate_quantize_weight_bf16(w_bf16: &[u16], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w_bf16.len(), n * k, "rotate_quantize_weight_bf16: shape mismatch");
    let mut w: Vec<f32> = w_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    rotate_rows_inplace(&mut w, n, k);
    quantize_rotated_rows(&w, n, k)
}
/// Pack `(W_nk [n, k] int8, ws [n] f32)` into the NPU B stream (mirrors
/// `pack_b_i8_ws` in `npu/iron_i8/op.py`): per `(n_block, k_iter, k_chunk)`
/// chunk, `ct_k * n_tile` int8 values in consumption order then `n_tile` f32 scales.
#[allow(clippy::too_many_arguments)]
pub fn pack_b_i8_ws(w_nk: &[i8], ws: &[f32], n: usize, k: usize, k_tile: usize, n_tile: usize, s: usize, t: usize, ct_k: usize) -> Vec<u8> {
    assert_eq!(w_nk.len(), n * k, "pack_b_i8_ws: weight shape mismatch");
    assert_eq!(ws.len(), n, "pack_b_i8_ws: scale length mismatch");
    assert!(k % k_tile == 0 && n % n_tile == 0 && k_tile % ct_k == 0 && ct_k % s == 0 && n_tile % t == 0);
    let (n_blocks, k_iters, kb) = (n / n_tile, k / k_tile, k_tile / ct_k);
    let (col_a, nt_t) = (ct_k / s, n_tile / t);
    let (data_bytes, chunk_bytes) = (ct_k * n_tile, ct_k * n_tile + n_tile * 4);
    let mut out = vec![0u8; n_blocks * k_iters * kb * chunk_bytes];
    for nb in 0..n_blocks {
        for ki in 0..k_iters {
            for kbi in 0..kb {
                let chunk = ((nb * k_iters + ki) * kb + kbi) * chunk_bytes;
                let mut off = 0;
                for ti in 0..nt_t {
                    for ca in 0..col_a {
                        for si in 0..s {
                            let kk = ki * k_tile + kbi * ct_k + ca * s + si;
                            for t_i in 0..t {
                                out[chunk + off] = w_nk[(nb * n_tile + ti * t + t_i) * k + kk] as u8;
                                off += 1; } } } }
                debug_assert_eq!(off, data_bytes);
                for j in 0..n_tile {
                    let dst = chunk + data_bytes + j * 4;
                    out[dst..dst + 4].copy_from_slice(&ws[nb * n_tile + j].to_le_bytes()); } } } }
    out
}
/// Number of packed bytes for a `(k, n)` weight at a given tiling.
pub fn packed_b_size(k: usize, n: usize, k_tile: usize, n_tile: usize, ct_k: usize) -> usize {
    assert!(k % k_tile == 0 && n % n_tile == 0 && k_tile % ct_k == 0);
    (n / n_tile) * (k / ct_k) * (ct_k * n_tile + n_tile * 4)
}
#[cfg(test)]
mod tests {
    use super::*;
    /// Explicit `kron` recursion matching `_hadamard_matrix` in the reference.
    fn regular_hadamard(group: usize) -> Vec<f32> {
        let mut h = H4.to_vec().into_iter().flatten().collect::<Vec<f32>>();
        let mut m = 4usize;
        while m < group {
            let mut next = vec![0f32; m * 16 * m];
            for i in 0..m {
                for j in 0..m {
                    let v = h[i * m + j];
                    for a in 0..4 {
                        for b in 0..4 {
                            next[(i * 4 + a) * (m * 4) + (j * 4 + b)] = v * H4[a][b]; } } } }
            h = next;
            m *= 4; }
        let inv = 1.0 / (group as f32).sqrt();
        h.iter().map(|&v| v * inv).collect()
    }
    #[test]
    fn hadamard_matches_regular_matrix() {
        let h = regular_hadamard(GROUP);
        let mut state = 0x1234_5678u32;
        let mut x = [0f32; GROUP];
        for v in x.iter_mut() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *v = (state as f32 / u32::MAX as f32) * 2.0 - 1.0; }
        let orig = x;
        hadamard256_inplace(&mut x);
        for i in 0..GROUP {
            let acc: f32 = (0..GROUP).map(|j| h[i * GROUP + j] * orig[j]).sum();
            assert!((acc - x[i]).abs() < 1e-4, "row {i}: {acc} vs {}", x[i]); }
        let mut y = x;
        hadamard256_inplace(&mut y);
        for i in 0..GROUP {
            assert!((y[i] - orig[i]).abs() < 1e-4, "roundtrip {i}: {} vs {}", y[i], orig[i]); } }
    #[test]
    fn regular_differs_from_sylvester() {
        let h = regular_hadamard(GROUP);
        assert_eq!((h[63], h[0], h[GROUP - 1]), (-1.0 / 16.0, 1.0 / 16.0, 1.0 / 16.0)); }
    #[test]
    fn pack_size_matches_formula() {
        let bytes = packed_b_size(5376, 21504, 768, 64, 128);
        assert_eq!(bytes, (21504 / 64) * (5376 / 128) * (128 * 64 + 64 * 4));
        assert_eq!(bytes, 119_218_176); }
    #[test]
    fn round_away_matches_python() {
        assert_eq!(round_away(0.5), 1.0);
        assert_eq!(round_away(-0.5), -1.0);
        assert_eq!(round_away(0.49), 0.0);
        assert_eq!(round_away(-0.49), 0.0);
        assert_eq!(round_away(2.5), 3.0); }
}
