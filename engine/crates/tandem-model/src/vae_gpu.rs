//! GPU (iGPU) VAE decoder: bf16 rocWMMA linears, bf16 attention and fused
//! elementwise kernels over device-local memory; batched tiles share one
//! pass over the weights. Mirrors `ref_vae.py` semantics.
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use tandem_core::bf16::{bf16_to_f32, f32_to_bf16};
use tandem_core::safetensors::{f16_to_f32, SafeTensors};
use tandem_igpu::{IgpuBuffer, IgpuContext};
use crate::vae::{
    decode_latent_batched, token_coords_2d, VAE_CHANNELS, VAE_DIM, VAE_EPS, VAE_FFN, VAE_HEAD_DIM,
    VAE_HEADS, VAE_LAYERS, VAE_PATCH, VAE_REGISTER,
};
pub const VAE_MAX_S: usize = 261;
pub const VAE_MAX_BATCH: usize = 16;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Reads an F16 tensor and converts it to bf16 bits (via f32, RNE).
fn read_f16_bf16(st: &SafeTensors, name: &str, want_elems: usize) -> Result<Vec<u16>, String> {
    let info = st.info(name)?;
    let elems: usize = info.shape.iter().product();
    if info.dtype != "F16" || elems != want_elems {
        return Err(format!("{name}: expected F16/{want_elems} elems, got {} {:?}", info.dtype, info.shape)); }
    Ok(st.read_raw(name)?.chunks_exact(2).map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]])))).collect())
}
/// Converts all requested F16 tensors in parallel.
fn read_f16_bf16_batch(st: &SafeTensors, specs: &[(String, usize)]) -> Result<Vec<Vec<u16>>, String> {
    let n = specs.len();
    let slots: Mutex<Vec<Option<Vec<u16>>>> = Mutex::new(vec![None; n]);
    let next = AtomicUsize::new(0);
    let threads = 16.min(n.max(1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n { break; }
                let (name, want) = &specs[i];
                if let Ok(v) = read_f16_bf16(st, name, *want) {
                    slots.lock().unwrap()[i] = Some(v); }
            }); }
    });
    let (mut out, mut slots) = (Vec::with_capacity(n), slots.into_inner().unwrap());
    for (i, slot) in slots.iter_mut().enumerate() {
        out.push(slot.take().ok_or_else(|| read_f16_bf16(st, &specs[i].0, specs[i].1).err().unwrap_or_else(|| format!("{}: failed to load", specs[i].0)))?); }
    Ok(out)
}
fn alloc_bf16<'a>(ctx: &'a IgpuContext, data: &[u16]) -> Result<IgpuBuffer<'a>, String> {
    let b = ctx.alloc_device(data.len() * 2)?;
    unsafe { ctx.copy_h2d(b.as_ptr(), data.as_ptr() as *const std::ffi::c_void, data.len() * 2)? };
    Ok(b)
}
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
/// Packs a row-major `[n, k]` bf16 weight into tile-major `[n/256][k/32][256][32]`
/// so each GEMM block streams contiguous 16KB weight tiles.
fn repack_tiled(w: &[u16], n: usize, k: usize) -> Vec<u16> {
    assert!(n % 256 == 0 && k % 32 == 0 && w.len() == n * k, "repack_tiled: bad shape ({n},{k})");
    let nk = k / 32;
    let mut out = vec![0u16; w.len()];
    let out_ptr = SendPtr(out.as_mut_ptr());
    let threads = 16.min(n);
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (r0, r1) = (t * per, ((t + 1) * per).min(n));
            let op = &out_ptr;
            scope.spawn(move || {
                for r in r0..r1 {
                    let (nb, rr) = (r / 256, r % 256);
                    let src = &w[r * k..(r + 1) * k];
                    for kb in 0..nk {
                        let dst = (nb * nk + kb) * 8192 + rr * 32;
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(kb * 32), op.0.add(dst), 32); } } }
            });
        }
    });
    out
}
pub struct VaeGpuBlock<'a> {
    norm1: IgpuBuffer<'a>,
    norm2: IgpuBuffer<'a>,
    scale1: IgpuBuffer<'a>,
    scale2: IgpuBuffer<'a>,
    qkv_w: IgpuBuffer<'a>,
    qkv_b: IgpuBuffer<'a>,
    out_w: IgpuBuffer<'a>,
    out_b: IgpuBuffer<'a>,
    w1_w: IgpuBuffer<'a>,
    w1_b: IgpuBuffer<'a>,
    w2_w: IgpuBuffer<'a>,
    w2_b: IgpuBuffer<'a>,
}
/// Tensor list for one VAE checkpoint load (name, element count).
fn vae_specs() -> Vec<(String, usize)> {
    let d = VAE_DIM;
    let mut s: Vec<(String, usize)> = [
        ("post_quant_conv.weight", VAE_CHANNELS * VAE_CHANNELS),
        ("post_quant_conv.bias", VAE_CHANNELS),
        ("decoder.register_tokens", VAE_REGISTER * d),
        ("decoder.x_embedder.weight", d * VAE_CHANNELS),
        ("decoder.x_embedder.bias", d),
    ]
    .iter()
    .map(|(n, l)| (n.to_string(), *l))
    .collect();
    for i in 0..VAE_LAYERS {
        let p = format!("decoder.transformer_blocks.{i}");
        for (suffix, len) in [
            ("norm1.weight", d), ("norm2.weight", d), ("scale1", d), ("scale2", d),
            ("attn.to_qkv.weight", 3 * d * d), ("attn.to_qkv.bias", 3 * d),
            ("attn.to_out.weight", d * d), ("attn.to_out.bias", d),
            ("ff.w1.weight", 2 * VAE_FFN * d), ("ff.w1.bias", 2 * VAE_FFN),
            ("ff.w2.weight", d * VAE_FFN), ("ff.w2.bias", d),
        ] {
            s.push((format!("{p}.{suffix}"), len)); } }
    for (suffix, len) in [
        ("decoder.norm_out.weight", d),
        ("decoder.norm_out.bias", d),
        ("decoder.proj_out.weight", VAE_PATCH * VAE_PATCH * 3 * d),
        ("decoder.proj_out.bias", VAE_PATCH * VAE_PATCH * 3),
    ] {
        s.push((suffix.to_string(), len)); }
    s
}
pub struct VaeGpuRunner<'a> {
    ctx: &'a IgpuContext,
    pq_w: Vec<u16>,
    pq_b: Vec<u16>,
    register_tokens: Vec<u16>,
    xe_w: IgpuBuffer<'a>,
    xe_b: IgpuBuffer<'a>,
    blocks: Vec<VaeGpuBlock<'a>>,
    norm_out_w: IgpuBuffer<'a>,
    norm_out_b: IgpuBuffer<'a>,
    proj_w: IgpuBuffer<'a>,
    proj_b: IgpuBuffer<'a>,
    max_batch: usize,
    x: IgpuBuffer<'a>,
    h1: IgpuBuffer<'a>,
    qkv: IgpuBuffer<'a>,
    q: IgpuBuffer<'a>,
    k: IgpuBuffer<'a>,
    v: IgpuBuffer<'a>,
    attn: IgpuBuffer<'a>,
    o: IgpuBuffer<'a>,
    big: IgpuBuffer<'a>,
    mid: IgpuBuffer<'a>,
    proj: IgpuBuffer<'a>,
    zq: IgpuBuffer<'a>,
    cos_t: IgpuBuffer<'a>,
    sin_t: IgpuBuffer<'a>,
}
impl<'a> VaeGpuRunner<'a> {
    pub fn load(ctx: &'a IgpuContext, vae_path: impl AsRef<Path>) -> Result<Self, String> {
        let st = SafeTensors::open(vae_path)?;
        let vals = read_f16_bf16_batch(&st, &vae_specs())?;
        let d = VAE_DIM;
        let mut it = vals.into_iter();
        let mut next = || it.next().ok_or_else(|| "vae_specs/vals mismatch".to_string());
        let (pq_w, pq_b, register_tokens) = (next()?, next()?, next()?);
        let (xe_w, xe_b) = (alloc_bf16(ctx, &next()?)?, alloc_bf16(ctx, &next()?)?);
        let mut blocks = Vec::with_capacity(VAE_LAYERS);
        for _ in 0..VAE_LAYERS {
            blocks.push(VaeGpuBlock {
                norm1: alloc_bf16(ctx, &next()?)?, norm2: alloc_bf16(ctx, &next()?)?,
                scale1: alloc_bf16(ctx, &next()?)?, scale2: alloc_bf16(ctx, &next()?)?,
                qkv_w: alloc_bf16(ctx, &repack_tiled(&next()?, 3 * d, d))?, qkv_b: alloc_bf16(ctx, &next()?)?,
                out_w: alloc_bf16(ctx, &repack_tiled(&next()?, d, d))?, out_b: alloc_bf16(ctx, &next()?)?,
                w1_w: alloc_bf16(ctx, &repack_tiled(&next()?, 2 * VAE_FFN, d))?, w1_b: alloc_bf16(ctx, &next()?)?,
                w2_w: alloc_bf16(ctx, &repack_tiled(&next()?, d, VAE_FFN))?, w2_b: alloc_bf16(ctx, &next()?)?,
            }); }
        let (norm_out_w, norm_out_b) = (alloc_bf16(ctx, &next()?)?, alloc_bf16(ctx, &next()?)?);
        let (proj_w, proj_b) = (alloc_bf16(ctx, &repack_tiled(&next()?, VAE_PATCH * VAE_PATCH * 3, d))?, alloc_bf16(ctx, &next()?)?);
        debug_assert!(it.next().is_none());
        // 9 measured fastest for the 2K tile grid (121 tiles): the 512-row GEMM
        // tile then fits 5 M-blocks with 13 full batches, where 8 pays the same
        // padding for one more batch and 11 (a divisor) thrashes L2. See
        // See docs/architecture.md.
        let max_batch = std::env::var("H3_VAE_BATCH").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&b| b >= 1).unwrap_or(9).min(VAE_MAX_BATCH);
        let max_rows = max_batch * VAE_MAX_S;
        let dev = |n: usize| ctx.alloc_device(n * 2);
        let (x, h1, qkv) = (dev(max_rows * d)?, dev(max_rows * d)?, dev(max_rows * 3 * d)?);
        let head = VAE_HEADS * VAE_HEAD_DIM;
        let (q, k, v) = (dev(max_rows * head)?, dev(max_rows * head)?, dev(max_rows * head)?);
        let (attn, o, big) = (dev(max_rows * d)?, dev(max_rows * d)?, dev(max_rows * 2 * VAE_FFN)?);
        let (mid, proj) = (dev(max_rows * VAE_FFN)?, dev(max_rows * VAE_PATCH * VAE_PATCH * 3)?);
        let (zq, cos_t, sin_t) = (dev(max_rows * VAE_CHANNELS)?, dev(max_rows * 16)?, dev(max_rows * 16)?);
        ctx.sync()?; // ensure all weight uploads (from temporary host Vecs) completed
        Ok(Self {
            ctx, pq_w, pq_b, register_tokens, xe_w, xe_b, blocks, norm_out_w, norm_out_b, proj_w, proj_b,
            max_batch, x, h1, qkv, q, k, v, attn, o, big, mid, proj, zq, cos_t, sin_t,
        })
    }
    fn build_rope_tables(&self, lh: usize, lw: usize, s: usize) -> (Vec<u16>, Vec<u16>) {
        let mut coords = token_coords_2d(lh, lw);
        coords.resize(s, (0.0, 0.0));
        let inv_freq: [f32; 8] = std::array::from_fn(|i| 1.0 / 100f32.powf((i as f32) * (4.0 / 32.0)));
        let two_pi = 2.0f32 * std::f32::consts::PI;
        let (mut cos, mut sin) = (vec![0u16; s * 16], vec![0u16; s * 16]);
        for t in 0..s {
            let (ch, cw) = coords[t];
            for i in 0..16 {
                let (coord, f) = if i < 8 { (ch, i) } else { (cw, i - 8) };
                let angle = two_pi * coord * inv_freq[f];
                cos[t * 16 + i] = f32_to_bf16(angle.cos());
                sin[t * 16 + i] = f32_to_bf16(angle.sin()); } }
        (cos, sin)
    }
    /// Decode one latent tile `[24, lh, lw]` f32 -> pixels `[3, lh*16, lw*16]`.
    pub fn decode_tile(&mut self, z: &[f32], lh: usize, lw: usize) -> Result<Vec<f32>, String> {
        let tiles = [z.to_vec()];
        let mut out = self.decode_batch(&tiles, lh, lw)?;
        Ok(out.remove(0))
    }
    /// Decode `batch` equal-shaped latent tiles `[24, lh, lw]` together and
    /// return pixels per tile in input order.
    pub fn decode_batch(&mut self, tiles: &[Vec<f32>], lh: usize, lw: usize) -> Result<Vec<Vec<f32>>, String> {
        let batch = tiles.len();
        if batch == 0 { return Ok(Vec::new()); }
        if batch > self.max_batch {
            return Err(format!("decode_batch: {batch} > max_batch {}", self.max_batch)); }
        let n_img = lh * lw;
        let s = n_img + VAE_REGISTER + 1;
        if s > VAE_MAX_S {
            return Err(format!("decode_batch: s={s} > {VAE_MAX_S}")); }
        for (b, z) in tiles.iter().enumerate() {
            if z.len() != VAE_CHANNELS * n_img {
                return Err(format!("decode_batch: tile {b} z len {} != {} * {n_img}", z.len(), VAE_CHANNELS)); } }
        let rows = batch * s;
        let mut zq_host = vec![0u16; rows * VAE_CHANNELS];
        for (b, z) in tiles.iter().enumerate() {
            let base = b * s;
            for p in 0..n_img {
                let zb: Vec<f32> = (0..VAE_CHANNELS).map(|i| bf16_to_f32(f32_to_bf16(z[i * n_img + p]))).collect();
                for o in 0..VAE_CHANNELS {
                    let wrow = &self.pq_w[o * VAE_CHANNELS..(o + 1) * VAE_CHANNELS];
                    let mut acc = 0f32;
                    for i in 0..VAE_CHANNELS { acc += zb[i] * bf16_to_f32(wrow[i]); }
                    acc += bf16_to_f32(self.pq_b[o]);
                    zq_host[(base + p) * VAE_CHANNELS + o] = f32_to_bf16(acc); } } }
        let (cos1, sin1) = self.build_rope_tables(lh, lw, s);
        let (mut cos_host, mut sin_host) = (Vec::with_capacity(rows * 16), Vec::with_capacity(rows * 16));
        for _ in 0..batch {
            cos_host.extend_from_slice(&cos1);
            sin_host.extend_from_slice(&sin1); }
        let mut suffix = vec![0u16; (VAE_REGISTER + 1) * VAE_DIM];
        suffix[..VAE_REGISTER * VAE_DIM].copy_from_slice(&self.register_tokens);
        let ctx = self.ctx;
        unsafe {
            ctx.copy_h2d(self.zq.as_ptr(), zq_host.as_ptr() as *const std::ffi::c_void, zq_host.len() * 2)?;
            ctx.copy_h2d(self.cos_t.as_ptr(), cos_host.as_ptr() as *const std::ffi::c_void, cos_host.len() * 2)?;
            ctx.copy_h2d(self.sin_t.as_ptr(), sin_host.as_ptr() as *const std::ffi::c_void, sin_host.len() * 2)?; }
        let (x, h1, qkv, q, k, v) = (self.x.as_ptr(), self.h1.as_ptr(), self.qkv.as_ptr(), self.q.as_ptr(), self.k.as_ptr(), self.v.as_ptr());
        let (attn, o, big, mid) = (self.attn.as_ptr(), self.o.as_ptr(), self.big.as_ptr(), self.mid.as_ptr());
        let (zq, cos_t, sin_t) = (self.zq.as_ptr(), self.cos_t.as_ptr(), self.sin_t.as_ptr());
        let prof = std::env::var("H3_PROFILE").map(|v| !v.is_empty() && v != "0").unwrap_or(false);
        let (mut t_gemm, mut t_attn, mut t_misc) = (0.0f64, 0.0f64, 0.0f64);
        macro_rules! step {
            ($acc:expr, $call:expr) => {{
                let t0 = std::time::Instant::now();
                $call?;
                if prof {
                    ctx.sync()?;
                    $acc += t0.elapsed().as_secs_f64() * 1e3; }
            }}; }
        unsafe {
            step!(t_gemm, ctx.bf16_linear(zq, self.xe_w.as_ptr(), self.xe_b.as_ptr(), x, rows, VAE_DIM, VAE_CHANNELS));
            for b in 0..batch {
                let off = (b * s + n_img) * VAE_DIM * 2;
                ctx.copy_h2d((self.x.as_ptr() as *mut u8).add(off) as *mut std::ffi::c_void, suffix.as_ptr() as *const std::ffi::c_void, suffix.len() * 2)?; }
            for blk in &self.blocks {
                step!(t_misc, ctx.rmsnorm(x, blk.norm1.as_ptr(), h1, rows, VAE_DIM, VAE_EPS));
                step!(t_gemm, ctx.bf16_linear_tw(h1, blk.qkv_w.as_ptr(), blk.qkv_b.as_ptr(), qkv, rows, 3 * VAE_DIM, VAE_DIM));
                step!(t_attn, ctx.vae_qkv_rope(qkv, cos_t, sin_t, q, k, v, rows, VAE_HEADS, VAE_EPS));
                step!(t_attn, ctx.vae_attention(q, k, v, attn, s, VAE_HEADS, batch));
                step!(t_gemm, ctx.bf16_linear_tw(attn, blk.out_w.as_ptr(), blk.out_b.as_ptr(), o, rows, VAE_DIM, VAE_DIM));
                step!(t_misc, ctx.scale_residual(x, o, blk.scale1.as_ptr(), x, rows, VAE_DIM));
                step!(t_misc, ctx.rmsnorm(x, blk.norm2.as_ptr(), h1, rows, VAE_DIM, VAE_EPS));
                step!(t_gemm, ctx.bf16_linear_tw(h1, blk.w1_w.as_ptr(), blk.w1_b.as_ptr(), big, rows, 2 * VAE_FFN, VAE_DIM));
                step!(t_misc, ctx.silu_mul(big, mid, rows, VAE_FFN));
                step!(t_gemm, ctx.bf16_linear_tw(mid, blk.w2_w.as_ptr(), blk.w2_b.as_ptr(), o, rows, VAE_DIM, VAE_FFN));
                step!(t_misc, ctx.scale_residual(x, o, blk.scale2.as_ptr(), x, rows, VAE_DIM)); }
            step!(t_misc, ctx.layernorm(x, self.norm_out_w.as_ptr(), self.norm_out_b.as_ptr(), h1, rows, VAE_DIM, VAE_EPS));
            step!(t_gemm, ctx.bf16_linear_tw(h1, self.proj_w.as_ptr(), self.proj_b.as_ptr(), self.proj.as_ptr(), rows, VAE_PATCH * VAE_PATCH * 3, VAE_DIM)); }
        if prof {
            eprintln!("[tandem] vae_batch prof ms: gemm={t_gemm:.2} attn+rope={t_attn:.2} misc={t_misc:.2} batch={batch} s={s}"); }
        let n_proj = rows * 768;
        let mut proj_bf = vec![0u16; n_proj];
        unsafe { ctx.copy_d2h(proj_bf.as_mut_ptr() as *mut std::ffi::c_void, self.proj.as_ptr(), n_proj * 2)? };
        ctx.sync()?;
        let (out_h, out_w) = (lh * VAE_PATCH, lw * VAE_PATCH);
        let mut results = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut pixels = vec![0f32; 3 * out_h * out_w];
            let base = b * s;
            for ty in 0..lh {
                for tx in 0..lw {
                    let tok = base + ty * lw + tx;
                    for c in 0..3 {
                        for py in 0..VAE_PATCH {
                            for px in 0..VAE_PATCH {
                                let vv = bf16_to_f32(proj_bf[tok * 768 + c * 256 + py * VAE_PATCH + px]);
                                pixels[(c * out_h + ty * VAE_PATCH + py) * out_w + tx * VAE_PATCH + px] = (vv * IMAGENET_STD[c] + IMAGENET_MEAN[c]).clamp(0.0, 1.0); } } } } }
            results.push(pixels); }
        Ok(results)
    }
    /// Full tiled decode of raw latent `[24, lh, lw]` -> pixels `[3, H, W]`.
    pub fn decode_latent(&mut self, z: &[f32], lh: usize, lw: usize) -> Result<Vec<f32>, String> {
        let max_batch = self.max_batch;
        decode_latent_batched(z, lh, lw, max_batch, |tiles, ly, lx| self.decode_batch(tiles, ly, lx))
    }
}
