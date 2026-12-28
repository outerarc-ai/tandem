use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use tandem_core::bf16::{bf16_to_f32, f32_to_bf16};
use tandem_core::safetensors::SafeTensors;
use crate::ops::silu_mul_bf16;
pub const VAE_DIM: usize = 1024;
pub const VAE_HEADS: usize = 16;
pub const VAE_HEAD_DIM: usize = 64;
pub const VAE_FFN: usize = 4096;
pub const VAE_LAYERS: usize = 24;
pub const VAE_CHANNELS: usize = 24;
pub const VAE_PATCH: usize = 16;
pub const VAE_EPS: f32 = 1e-5;
pub const VAE_REGISTER: usize = 4;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Per-channel latent statistics from `vae/config.json`: `raw = latent * std + mean`.
pub const LATENTS_MEAN: [f32; 24] = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949,
    -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736,
    0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
    0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
];
pub const LATENTS_STD: [f32; 24] = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833,
    2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114,
    1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
    0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
];
/// Patchified DiT latent rows `[img_rows, 96]` -> raw latent `[24, lh, lw]`.
pub fn unpatchify_latent(rows: &[f32], latent_h: usize, latent_w: usize) -> Vec<f32> {
    let (ph, pw) = (latent_h / 2, latent_w / 2);
    assert_eq!(rows.len(), ph * pw * 96);
    let mut out = vec![0f32; 24 * latent_h * latent_w];
    for ty in 0..ph {
        for tx in 0..pw {
            let row = &rows[(ty * pw + tx) * 96..(ty * pw + tx + 1) * 96];
            for c in 0..24 {
                for py in 0..2 {
                    for px in 0..2 { out[(c * latent_h + ty * 2 + py) * latent_w + tx * 2 + px] = row[c * 4 + py * 2 + px]; } } } } }
    out
}
pub struct VaeBlockWeights {
    pub norm1: Vec<u16>, pub norm2: Vec<u16>, pub scale1: Vec<u16>, pub scale2: Vec<u16>,
    pub qkv_w: Vec<f32>, pub qkv_b: Vec<f32>, pub out_w: Vec<f32>, pub out_b: Vec<f32>,
    pub w1_w: Vec<f32>, pub w1_b: Vec<f32>, pub w2_w: Vec<f32>, pub w2_b: Vec<f32>,
}
pub struct VaeWeights {
    pub x_embedder_w: Vec<f32>, pub x_embedder_b: Vec<f32>, pub register_tokens: Vec<f32>,
    pub blocks: Vec<VaeBlockWeights>,
    pub norm_out_w: Vec<f32>, pub norm_out_b: Vec<f32>,
    pub proj_out_w: Vec<f32>, pub proj_out_b: Vec<f32>,
    pub post_quant_w: Vec<f32>, // [24, 24] (1x1 conv as matmul)
    pub post_quant_b: Vec<f32>,
}
impl VaeWeights {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let st = SafeTensors::open(path)?;
        let f = |n: &str| st.read_f16_as_f32(n);
        let bf = |n: &str| -> Result<Vec<u16>, String> { Ok(st.read_f16_as_f32(n)?.iter().map(|&v| f32_to_bf16(v)).collect()) };
        let mut blocks = Vec::with_capacity(VAE_LAYERS);
        for i in 0..VAE_LAYERS {
            let p = format!("decoder.transformer_blocks.{i}");
            let g = |suffix: &str| format!("{p}.{suffix}");
            blocks.push(VaeBlockWeights {
                norm1: bf(&g("norm1.weight"))?, norm2: bf(&g("norm2.weight"))?,
                scale1: bf(&g("scale1"))?, scale2: bf(&g("scale2"))?,
                qkv_w: f(&g("attn.to_qkv.weight"))?, qkv_b: f(&g("attn.to_qkv.bias"))?,
                out_w: f(&g("attn.to_out.weight"))?, out_b: f(&g("attn.to_out.bias"))?,
                w1_w: f(&g("ff.w1.weight"))?, w1_b: f(&g("ff.w1.bias"))?,
                w2_w: f(&g("ff.w2.weight"))?, w2_b: f(&g("ff.w2.bias"))?,
            }); }
        Ok(Self {
            x_embedder_w: f("decoder.x_embedder.weight")?, x_embedder_b: f("decoder.x_embedder.bias")?,
            register_tokens: f("decoder.register_tokens")?, blocks,
            norm_out_w: f("decoder.norm_out.weight")?, norm_out_b: f("decoder.norm_out.bias")?,
            proj_out_w: f("decoder.proj_out.weight")?, proj_out_b: f("decoder.proj_out.bias")?,
            post_quant_w: f("post_quant_conv.weight")?, post_quant_b: f("post_quant_conv.bias")?,
        })
    }
}
fn linear_bf16(x: &[u16], w: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<u16> {
    let xf: Vec<f32> = x.iter().map(|&v| bf16_to_f32(v)).collect();
    crate::ops::linear_f32(&xf, w, Some(b), m, n, k).iter().map(|&v| f32_to_bf16(v)).collect()
}
/// LayerNorm (bf16 in/out, fp32 stats, affine in f32).
pub fn layernorm_bf16(x: &[u16], w: &[f32], b: &[f32], rows: usize, cols: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean = row.iter().map(|&v| bf16_to_f32(v)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (row.iter().map(|&v| (bf16_to_f32(v) - mean).powi(2)).sum::<f32>() / cols as f32 + eps).sqrt();
        for c in 0..cols { out[r * cols + c] = f32_to_bf16((bf16_to_f32(row[c]) - mean) * inv * w[c] + b[c]); } }
    out
}
/// RMSNorm over rows (bf16 in/out, fp32 reduction); optional bf16 weight.
pub fn rmsnorm_rows(x: &[u16], w: Option<&[u16]>, rows: usize, cols: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let inv = 1.0 / (row.iter().map(|&v| bf16_to_f32(v).powi(2)).sum::<f32>() / cols as f32 + eps).sqrt();
        for c in 0..cols { out[r * cols + c] = f32_to_bf16(bf16_to_f32(row[c]) * inv * w.map_or(1.0, |w| bf16_to_f32(w[c]))); } }
    out
}
/// RMSNorm without affine.
pub fn rmsnorm_no_affine(x: &[u16], rows: usize, cols: usize, eps: f32) -> Vec<u16> { rmsnorm_rows(x, None, rows, cols, eps) }
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
/// Non-causal attention over `s` tokens, 16 heads x 64 dim, f32 softmax.
pub fn vae_attention(q: &[u16], k: &[u16], v: &[u16], s: usize) -> Vec<u16> {
    let (hd, heads) = (VAE_HEAD_DIM, VAE_HEADS);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut out = vec![0u16; s * heads * hd];
    let (ptr, next) = (SendPtr(out.as_mut_ptr()), AtomicUsize::new(0));
    let (pref, nref) = (&ptr, &next);
    let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1).min(heads);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(move || {
                let mut logits = vec![0f32; s];
                loop {
                    let h = nref.fetch_add(1, Ordering::Relaxed);
                    if h >= heads { break; }
                    for i in 0..s {
                        let qi = (i * heads + h) * hd;
                        let mut max = f32::NEG_INFINITY;
                        for j in 0..s {
                            let acc: f32 = (0..hd).map(|d| bf16_to_f32(q[qi + d]) * bf16_to_f32(k[(j * heads + h) * hd + d])).sum();
                            logits[j] = acc * scale;
                            max = max.max(logits[j]); }
                        let sum: f32 = logits.iter_mut().map(|l| { *l = (*l - max).exp(); *l }).sum();
                        let inv = 1.0 / sum;
                        for d in 0..hd {
                            let mut acc = 0f32;
                            for j in 0..s { acc += logits[j] * inv * bf16_to_f32(v[(j * heads + h) * hd + d]); }
                            unsafe { *pref.0.add(qi + d) = f32_to_bf16(acc) }; } } }
            }); }
    });
    out
}
/// 2D length-normalized coords (bf16 rounding like `create_token_ids`) for an `(h, w)` grid.
pub fn token_coords_2d(h: usize, w: usize) -> Vec<(f32, f32)> {
    let axis = |dim: usize| -> Vec<f32> {
        (0..dim).map(|i| {
            let a = f32_to_bf16((i as f32) + 0.5);
            let b = f32_to_bf16(bf16_to_f32(a) / dim as f32);
            let c = f32_to_bf16(bf16_to_f32(b) * 2.0);
            bf16_to_f32(f32_to_bf16(bf16_to_f32(c) - 1.0))
        }).collect()
    };
    let (hs, ws) = (axis(h), axis(w));
    (0..h * w).map(|i| (hs[i / w], ws[i % w])).collect()
}
/// VAE 2D RoPE in place on `[s, 16, 64]` (dims 0..32, neox pairs (i, i+16)).
pub fn vae_apply_rope(x: &mut [u16], coords: &[(f32, f32)]) {
    let inv_freq: [f32; 8] = std::array::from_fn(|i| 1.0 / 100f32.powf(i as f32 * 0.125));
    let two_pi = 2.0f32 * std::f32::consts::PI;
    let bf = |v: f32| bf16_to_f32(f32_to_bf16(v));
    for (t, &(ch, cw)) in coords.iter().enumerate() {
        for h in 0..VAE_HEADS {
            let base = (t * VAE_HEADS + h) * VAE_HEAD_DIM;
            for i in 0..16 {
                let (coord, f) = if i < 8 { (ch, i) } else { (cw, i - 8) };
                let angle = two_pi * coord * inv_freq[f];
                let (c, sn) = (bf(angle.cos()), bf(angle.sin()));
                let (x0, x1) = (bf16_to_f32(x[base + i]), bf16_to_f32(x[base + i + 16]));
                x[base + i] = f32_to_bf16(bf(bf(x0 * c) - bf(x1 * sn)));
                x[base + i + 16] = f32_to_bf16(bf(bf(x1 * c) + bf(x0 * sn))); } } }
}
impl VaeWeights {
    /// Decode one latent tile `[24, lh, lw]` (post post_quant) to pixels
    /// `[3, lh*16, lw*16]` in [0, 1] (ImageNet denorm + clamp applied).
    pub fn decode_tile(&self, z: &[f32], lh: usize, lw: usize) -> Result<Vec<f32>, String> {
        let n_img = lh * lw;
        let mut zq = vec![0f32; n_img * VAE_CHANNELS];
        for p in 0..n_img {
            for o in 0..VAE_CHANNELS {
                let acc = self.post_quant_b[o]
                    + (0..VAE_CHANNELS).map(|i| self.post_quant_w[o * VAE_CHANNELS + i] * z[i * n_img + p]).sum::<f32>();
                zq[p * VAE_CHANNELS + o] = bf16_to_f32(f32_to_bf16(acc)); } }
        let emb = crate::ops::linear_f32(&zq, &self.x_embedder_w, Some(&self.x_embedder_b), n_img, VAE_DIM, VAE_CHANNELS);
        let s = n_img + VAE_REGISTER + 1;
        let mut x = vec![0u16; s * VAE_DIM];
        for i in 0..n_img * VAE_DIM { x[i] = f32_to_bf16(emb[i]); }
        for r in 0..VAE_REGISTER {
            x[(n_img + r) * VAE_DIM..(n_img + r + 1) * VAE_DIM]
                .iter_mut().zip(&self.register_tokens[r * VAE_DIM..(r + 1) * VAE_DIM])
                .for_each(|(o, &v)| *o = f32_to_bf16(v)); }
        let mut coords = token_coords_2d(lh, lw);
        coords.resize(s, (0.0, 0.0));
        let add_scaled = |dst: &mut [u16], add: &[u16], sc: &[u16], n: usize| {
            for i in 0..n {
                let prod = bf16_to_f32(f32_to_bf16(bf16_to_f32(add[i]) * bf16_to_f32(sc[i % VAE_DIM])));
                dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + prod); }
        };
        for blk in &self.blocks {
            let norm = rmsnorm_rows(&x, Some(&blk.norm1), s, VAE_DIM, VAE_EPS);
            let qkv = linear_bf16(&norm, &blk.qkv_w, &blk.qkv_b, s, 3 * VAE_DIM, VAE_DIM);
            let (hd, mut q, mut k, mut v) = (VAE_HEAD_DIM, vec![0u16; s * VAE_DIM], vec![0u16; s * VAE_DIM], vec![0u16; s * VAE_DIM]);
            for t in 0..s {
                for h in 0..VAE_HEADS {
                    let (src, dst) = (t * 3 * VAE_DIM + h * 3 * hd, (t * VAE_HEADS + h) * hd);
                    q[dst..dst + hd].copy_from_slice(&qkv[src..src + hd]);
                    k[dst..dst + hd].copy_from_slice(&qkv[src + hd..src + 2 * hd]);
                    v[dst..dst + hd].copy_from_slice(&qkv[src + 2 * hd..src + 3 * hd]); } }
            q = rmsnorm_rows(&q, None, s * VAE_HEADS, hd, VAE_EPS);
            k = rmsnorm_rows(&k, None, s * VAE_HEADS, hd, VAE_EPS);
            vae_apply_rope(&mut q, &coords);
            vae_apply_rope(&mut k, &coords);
            let attn = vae_attention(&q, &k, &v, s);
            let o = linear_bf16(&attn, &blk.out_w, &blk.out_b, s, VAE_DIM, VAE_DIM);
            add_scaled(&mut x, &o, &blk.scale1, s * VAE_DIM);
            let norm2 = rmsnorm_rows(&x, Some(&blk.norm2), s, VAE_DIM, VAE_EPS);
            let mid = silu_mul_bf16(&linear_bf16(&norm2, &blk.w1_w, &blk.w1_b, s, 2 * VAE_FFN, VAE_DIM), s, VAE_FFN);
            let ff = linear_bf16(&mid, &blk.w2_w, &blk.w2_b, s, VAE_DIM, VAE_FFN);
            add_scaled(&mut x, &ff, &blk.scale2, s * VAE_DIM); }
        let normed = layernorm_bf16(&x, &self.norm_out_w, &self.norm_out_b, s, VAE_DIM, VAE_EPS);
        let proj = linear_bf16(&normed[..n_img * VAE_DIM], &self.proj_out_w, &self.proj_out_b, n_img, 768, VAE_DIM);
        let (out_h, out_w) = (lh * VAE_PATCH, lw * VAE_PATCH);
        let mut pixels = vec![0f32; 3 * out_h * out_w];
        for ty in 0..lh {
            for tx in 0..lw {
                let tok = ty * lw + tx;
                for c in 0..3 {
                    for py in 0..VAE_PATCH {
                        for px in 0..VAE_PATCH {
                            let v = bf16_to_f32(proj[tok * 768 + c * 256 + py * VAE_PATCH + px]);
                            pixels[(c * out_h + ty * VAE_PATCH + py) * out_w + tx * VAE_PATCH + px] = (v * IMAGENET_STD[c] + IMAGENET_MEAN[c]).clamp(0.0, 1.0); } } } } }
        Ok(pixels)
    }
}
/// Reference tile split (matches `split_tiles(input_len, is_decoder=True)`).
pub fn split_tiles(input_len: usize, tile_size: usize, overlap_min: usize, ratio: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if tile_size >= input_len { return (vec![0], vec![input_len], Vec::new()); }
    let mut n = (input_len + tile_size - 1) / tile_size;
    let (mut overlaps, remaining) = loop {
        let remaining = tile_size * n - overlap_min * (n - 1);
        if remaining >= input_len { break (vec![overlap_min; n - 1], remaining); }
        n += 1;
    };
    for i in 0..(remaining - input_len) / ratio { overlaps[i % (n - 1)] += ratio; }
    let mut starts = vec![0usize; n];
    for i in 0..n - 1 { starts[i + 1] = starts[i] + tile_size - overlaps[i]; }
    (starts, vec![tile_size; n], overlaps)
}
/// Full reference decode: raw latent `[24, lh, lw]` -> pixels `[3, lh*16, lw*16]`.
pub fn decode_latent(z: &[f32], lh: usize, lw: usize, weights: &VaeWeights) -> Result<Vec<f32>, String> {
    decode_latent_batched(z, lh, lw, 1, |tiles, ly, lx| tiles.iter().map(|t| weights.decode_tile(t, ly, lx)).collect())
}
/// Tiled decode where up to `max_batch` equal-shaped tiles are decoded together.
pub fn decode_latent_batched<F>(z: &[f32], lh: usize, lw: usize, max_batch: usize, mut decode_batch: F) -> Result<Vec<f32>, String>
where
    F: FnMut(&[Vec<f32>], usize, usize) -> Result<Vec<Vec<f32>>, String>,
{
    if lh == 0 || lw == 0 || z.len() != VAE_CHANNELS * lh * lw {
        return Err(format!("decode_latent: bad latent shape {}x{} (z len {})", lh, lw, z.len())); }
    if max_batch == 0 { return Err("decode_latent: max_batch must be > 0".into()); }
    let (tile_size, overlap_min, ratio) = (256usize, 64usize, 16usize);
    let (ys, ylens, yov) = split_tiles(lh * ratio, tile_size, overlap_min, ratio);
    let (xs, xlens, xov) = split_tiles(lw * ratio, tile_size, overlap_min, ratio);
    let (i_max, j_max) = (ys.len(), xs.len());
    let mut pixels: Vec<Option<Vec<f32>>> = vec![None; i_max * j_max];
    let mut k = 0usize;
    while k < i_max * j_max {
        let (ly, lx) = (ylens[k / j_max] / ratio, xlens[k % j_max] / ratio);
        let (mut batch, mut idxs) = (Vec::new(), Vec::new());
        while k < i_max * j_max && batch.len() < max_batch {
            let (ii, jj) = (k / j_max, k % j_max);
            if ylens[ii] / ratio != ly || xlens[jj] / ratio != lx { break; }
            let (y0, x0) = (ys[ii] / ratio, xs[jj] / ratio);
            let mut tile = vec![0f32; VAE_CHANNELS * ly * lx];
            for c in 0..VAE_CHANNELS {
                for y in 0..ly {
                    let (src, dst) = ((c * lh + y0 + y) * lw + x0, (c * ly + y) * lx);
                    tile[dst..dst + lx].copy_from_slice(&z[src..src + lx]); } }
            batch.push(tile);
            idxs.push(k);
            k += 1; }
        let outs = decode_batch(&batch, ly, lx)?;
        if outs.len() != batch.len() { return Err(format!("decode_latent: {} tiles for {} inputs", outs.len(), batch.len())); }
        for (idx, px) in idxs.into_iter().zip(outs) { pixels[idx] = Some(px); } }
    let mut tiles: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(i_max * j_max);
    for (idx, p) in pixels.into_iter().enumerate() {
        tiles.push((p.ok_or_else(|| format!("decode_latent: missing tile {idx}"))?, ylens[idx / j_max], xlens[idx % j_max])); }
    let trim_h = |i: usize| tiles[i * j_max].1 - if i + 1 < i_max { yov[i] } else { 0 };
    let trim_w = |j: usize| tiles[j].2 - if j + 1 < j_max { xov[j] } else { 0 };
    let (out_h, out_w) = ((0..i_max).map(trim_h).sum::<usize>(), (0..j_max).map(trim_w).sum::<usize>());
    let mut out = vec![0f32; 3 * out_h * out_w];
    let mut y_offset = 0usize;
    for i in 0..i_max {
        let mut x_offset = 0usize;
        for j in 0..j_max {
            let (tile, th, tw) = &tiles[i * j_max + j];
            let (th, tw) = (*th, *tw);
            let (mut cur, mut cur_h, mut cur_w) = (tile.clone(), th, tw);
            if i > 0 {
                let (prev, prev_h, _) = &tiles[(i - 1) * j_max + j];
                let be = yov[i - 1].min(*prev_h).min(cur_h);
                for c in 0..3 {
                    for kk in 0..be {
                        let wb = kk as f32 / be as f32;
                        for x in 0..cur_w {
                            let a = prev[(c * *prev_h + (*prev_h - be + kk)) * tw + x];
                            let b = cur[(c * cur_h + kk) * cur_w + x];
                            cur[(c * cur_h + kk) * cur_w + x] = a * (1.0 - wb) + b * wb; } } } }
            if j > 0 {
                let (prev, _, prev_w) = &tiles[i * j_max + (j - 1)];
                let be = xov[j - 1].min(*prev_w).min(cur_w);
                for c in 0..3 {
                    for y in 0..cur_h {
                        for kk in 0..be {
                            let wb = kk as f32 / be as f32;
                            let a = prev[(c * th + y) * *prev_w + (*prev_w - be + kk)];
                            let b = cur[(c * cur_h + y) * cur_w + kk];
                            cur[(c * cur_h + y) * cur_w + kk] = a * (1.0 - wb) + b * wb; } } } }
            if i + 1 < i_max { cur_h -= yov[i]; }
            if j + 1 < j_max { cur_w -= xov[j]; }
            for c in 0..3 {
                for y in 0..cur_h {
                    let (src, dst) = ((c * th + y) * tw, (c * out_h + y_offset + y) * out_w + x_offset);
                    out[dst..dst + cur_w].copy_from_slice(&cur[src..src + cur_w]); } }
            x_offset += cur_w; }
        y_offset += trim_h(i); }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tile_split_matches_reference() {
        let (starts, lens, ov) = split_tiles(2048, 256, 64, 16);
        assert_eq!((starts.len(), lens.iter().all(|&l| l == 256)), (11, true));
        assert_eq!((&ov[..8], &ov[8..]), (&[80; 8][..], &[64, 64][..]));
        assert_eq!(split_tiles(64, 256, 64, 16), (vec![0], vec![64], Vec::new())); }
}
