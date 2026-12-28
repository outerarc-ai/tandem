//! CPU reference kernels for the H3 DiT block (bf16 / f32 semantics matching
//! the PyTorch eager reference: fp32 accumulation with bf16 round-to-nearest-
//! even at the same points).
use std::sync::atomic::{AtomicUsize, Ordering};
use tandem_core::bf16::{bf16_to_f32, f32_to_bf16, round_bf16};
#[inline]
fn bf(x: f32) -> f32 { round_bf16(x) }
fn nthreads(work: usize) -> usize {
    std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(work.max(1))
}
/// `y[i] = f(i)` for `i in 0..n`, run on up to `nthreads(n)` threads.
fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if n == 0 { return Vec::new(); }
    let threads = nthreads(n);
    if threads <= 1 { return (0..n).map(f).collect(); }
    let per = n.div_ceil(threads);
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        for (ci, part) in slots.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || for (k, slot) in part.iter_mut().enumerate() { *slot = Some(f(ci * per + k)); }); }
    });
    slots.into_iter().map(|v| v.unwrap()).collect()
}
/// RMSNorm over rows of bf16 data with bf16 weight, fp32 reduction, one bf16
/// rounding at the end (matches `torch.nn.functional.rms_norm`).
pub fn rmsnorm_bf16(x: &[u16], w: &[u16], rows: usize, cols: usize, eps: f32) -> Vec<u16> {
    assert_eq!(x.len(), rows * cols);
    assert_eq!(w.len(), cols);
    let wf: Vec<f32> = w.iter().map(|&b| bf16_to_f32(b)).collect();
    par_map(rows, |r| {
        let row = &x[r * cols..(r + 1) * cols];
        let ss: f32 = row.iter().map(|&v| bf16_to_f32(v).powi(2)).sum();
        let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
        row.iter().zip(&wf).map(|(&v, &w)| f32_to_bf16(bf16_to_f32(v) * inv * w)).collect::<Vec<u16>>()
    })
    .concat()
}
/// RMSNorm (bf16 out) then `bf16(h * (1 + scale[idx]) + shift[idx])` in fp32.
#[allow(clippy::too_many_arguments)]
pub fn modulate_rmsnorm(x: &[u16], w: &[u16], shift: &[f32], scale: &[f32], indices: &[usize], rows: usize, cols: usize, eps: f32) -> Vec<u16> {
    let h = rmsnorm_bf16(x, w, rows, cols, eps);
    par_map(rows, |r| {
        let m = indices[r];
        (0..cols).map(|c| f32_to_bf16(bf16_to_f32(h[r * cols + c]) * (1.0 + scale[m * cols + c]) + shift[m * cols + c])).collect::<Vec<u16>>()
    })
    .concat()
}
/// `bf16(x + gate[idx] * other)` in fp32; gate `[mod, cols]`.
pub fn gate_residual(x: &[u16], gate: &[f32], other: &[u16], indices: &[usize], rows: usize, cols: usize) -> Vec<u16> {
    par_map(rows, |r| {
        let m = indices[r];
        (0..cols).map(|c| f32_to_bf16(bf16_to_f32(x[r * cols + c]) + gate[m * cols + c] * bf16_to_f32(other[r * cols + c]))).collect::<Vec<u16>>()
    })
    .concat()
}
/// `silu(gate) * up` with bf16 rounding after silu and after the multiply.
pub fn silu_mul_bf16(hidden: &[u16], rows: usize, half: usize) -> Vec<u16> {
    assert_eq!(hidden.len(), rows * 2 * half);
    par_map(rows, |r| {
        let base = r * 2 * half;
        (0..half)
            .map(|c| {
                let g = bf16_to_f32(hidden[base + c]);
                let u = bf16_to_f32(hidden[base + half + c]);
                f32_to_bf16(bf(bf(g / (1.0 + (-g).exp()))) * u)
            })
            .collect::<Vec<u16>>()
    })
    .concat()
}
/// `y[m, n] = sum_k x[m, k] * w[n, k] + bias[n]` in f32 (w is [N, K]).
pub fn linear_f32(x: &[f32], w: &[f32], bias: Option<&[f32]>, m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    par_map(m, |i| {
        let xrow = &x[i * k..(i + 1) * k];
        (0..n).map(|j| (0..k).map(|t| xrow[t] * w[j * k + t]).sum::<f32>() + bias.map_or(0.0, |b| b[j])).collect::<Vec<f32>>()
    })
    .concat()
}
/// bf16 cos/sin cache `[S, 96]` from `(t, h, w)` positions and `inv_freq[16]`.
pub fn rope_cos_sin_cache(positions: &[[f64; 3]], inv_freq: &[f32]) -> Vec<u16> {
    assert_eq!(inv_freq.len(), 16);
    let mut cache = vec![0u16; positions.len() * 96];
    for (i, p) in positions.iter().enumerate() {
        for axis in 0..3 {
            for f in 0..16 {
                let angle = p[axis] as f32 * inv_freq[f];
                cache[i * 96 + axis * 16 + f] = f32_to_bf16(angle.cos());
                cache[i * 96 + 48 + axis * 16 + f] = f32_to_bf16(angle.sin()); } } }
    cache
}
/// In-place mRoPE on q or k `[S, heads, 128]` bf16 using cache `[S, 96]`.
pub fn apply_rope_bf16(x: &mut [u16], cos_sin: &[u16], s: usize, heads: usize) {
    assert_eq!(x.len(), s * heads * 128);
    assert_eq!(cos_sin.len(), s * 96);
    for i in 0..s {
        let cache = &cos_sin[i * 96..(i + 1) * 96];
        for h in 0..heads {
            let base = (i * heads + h) * 128;
            for f in 0..48 {
                let (c, sn) = (bf16_to_f32(cache[f]), bf16_to_f32(cache[48 + f]));
                let (x0, x1) = (bf16_to_f32(x[base + f]), bf16_to_f32(x[base + 48 + f]));
                x[base + f] = f32_to_bf16(bf(bf(x0 * c) + bf(-x1 * sn)));
                x[base + 48 + f] = f32_to_bf16(bf(bf(x1 * c) + bf(x0 * sn))); } } }
}
/// Standard (non-mRoPE) bf16 cos/sin cache for `head_dim` 128.
pub fn rope_cos_sin_standard(positions: &[f32], inv_freq: &[f32]) -> (Vec<u16>, Vec<u16>) {
    let half = inv_freq.len();
    let (mut cos, mut sin) = (vec![0u16; positions.len() * half], vec![0u16; positions.len() * half]);
    for (i, &p) in positions.iter().enumerate() {
        for f in 0..half {
            let angle = p * inv_freq[f];
            cos[i * half + f] = f32_to_bf16(angle.cos());
            sin[i * half + f] = f32_to_bf16(angle.sin()); } }
    (cos, sin)
}
/// In-place neox-style RoPE on `[S, heads, head_dim]` bf16.
pub fn apply_rope_standard_bf16(x: &mut [u16], cos: &[u16], sin: &[u16], s: usize, heads: usize, head_dim: usize) {
    let half = head_dim / 2;
    assert_eq!(x.len(), s * heads * head_dim);
    assert_eq!(cos.len(), s * half);
    for i in 0..s {
        for h in 0..heads {
            let base = (i * heads + h) * head_dim;
            for f in 0..half {
                let (c, sn) = (bf16_to_f32(cos[i * half + f]), bf16_to_f32(sin[i * half + f]));
                let (x0, x1) = (bf16_to_f32(x[base + f]), bf16_to_f32(x[base + half + f]));
                x[base + f] = f32_to_bf16(bf(bf(x0 * c) - bf(x1 * sn)));
                x[base + half + f] = f32_to_bf16(bf(bf(x1 * c) + bf(x0 * sn))); } } }
}
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
/// Shared attention core: q/k/v `[S, heads|kv_heads, 128]` bf16 -> `[S, heads*128]`.
/// Non-causal when `causal` is false; `cu_seqlens` splits documents (GQA when
/// `kv_heads < heads`). Softmax scale `1/sqrt(128)`, f32 math.
fn attention_core(q: &[u16], k: &[u16], v: &[u16], cu_seqlens: &[usize], heads: usize, kv_heads: usize, causal: bool) -> Vec<u16> {
    let head_dim = 128usize;
    let s = q.len() / (heads * head_dim);
    assert_eq!(q.len(), s * heads * head_dim);
    let group = heads / kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut tasks = Vec::new();
    for d in 0..cu_seqlens.len().saturating_sub(1) {
        let (start, end) = (cu_seqlens[d], cu_seqlens[d + 1]);
        if end > start {
            for h in 0..heads {
                tasks.push((start, end, h)); } } }
    let mut out = vec![0u16; s * heads * head_dim];
    let out_ptr = SendPtr(out.as_mut_ptr());
    let threads = nthreads(tasks.len());
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let (out_ref, next_ref, tasks_ref) = (&out_ptr, &next, &tasks);
            scope.spawn(move || {
                let mut logits: Vec<f32> = Vec::new();
                loop {
                    let ti = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ti >= tasks_ref.len() { break; }
                    let (start, end, h) = tasks_ref[ti];
                    let kvh = h / group;
                    let len = end - start;
                    logits.resize(len, 0f32);
                    for i in 0..len {
                        let qi = ((start + i) * heads + h) * head_dim;
                        let klen = if causal { i + 1 } else { len };
                        let mut max = f32::NEG_INFINITY;
                        for j in 0..klen {
                            let kj = ((start + j) * kv_heads + kvh) * head_dim;
                            let acc: f32 = (0..head_dim).map(|d| bf16_to_f32(q[qi + d]) * bf16_to_f32(k[kj + d])).sum();
                            logits[j] = acc * scale;
                            max = max.max(logits[j]); }
                        let mut sum = 0f32;
                        for l in logits.iter_mut().take(klen) {
                            *l = (*l - max).exp();
                            sum += *l; }
                        let inv = 1.0f32 / sum;
                        for d in 0..head_dim {
                            let mut acc = 0f32;
                            for j in 0..klen {
                                acc += logits[j] * inv * bf16_to_f32(v[((start + j) * kv_heads + kvh) * head_dim + d]); }
                            unsafe { *out_ref.0.add(qi + d) = f32_to_bf16(acc) }; } } }
            }); }
    });
    out
}
/// Causal GQA attention (text encoder): q `[S, heads, 128]`, k/v `[S, kv_heads, 128]`.
pub fn attention_causal_gqa(q: &[u16], k: &[u16], v: &[u16], s: usize, heads: usize, kv_heads: usize) -> Vec<u16> {
    attention_core(q, k, v, &[0, s], heads, kv_heads, true)
}
/// Packed non-causal attention over `cu_seqlens` documents (DiT).
pub fn attention_packed(q: &[u16], k: &[u16], v: &[u16], cu_seqlens: &[usize], heads: usize) -> Vec<u16> {
    attention_core(q, k, v, cu_seqlens, heads, heads, false)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rmsnorm_matches_formula() {
        let f = |v: f32| f32_to_bf16(v);
        let x: Vec<u16> = [1.0f32, -2.0, 3.0, -4.0].iter().map(|&v| f(v)).collect();
        let y = rmsnorm_bf16(&x, &vec![f(1.0); 4], 1, 4, 1e-5);
        let inv = 1.0 / ((1.0 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-5f32).sqrt();
        for (i, &v) in [1.0f32, -2.0, 3.0, -4.0].iter().enumerate() {
            assert_eq!(y[i], f32_to_bf16(v * inv)); } }
    #[test]
    fn rope_preserves_pass_dims() {
        let mut x = vec![0u16; 128];
        for d in 96..128 { x[d] = f32_to_bf16(d as f32); }
        let inv: Vec<f32> = (0..16).map(|i| 1.0 / 100.0f32.powf(i as f32 / 16.0)).collect();
        apply_rope_bf16(&mut x, &rope_cos_sin_cache(&[[0.0, 0.0, 0.0]], &inv), 1, 1);
        for d in 96..128 { assert_eq!(x[d], f32_to_bf16(d as f32)); } }
}
