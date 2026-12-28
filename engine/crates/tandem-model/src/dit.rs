use std::path::Path;
use tandem_core::bf16::{bf16_to_f32, f32_to_bf16};
use tandem_core::safetensors::SafeTensors;
use tandem_igpu::{IgpuBuffer, IgpuContext};
use crate::block::{build_tiles, GpuScratch, PinnedBlock};
use crate::dit_weights::*;
use crate::linear::{HostRegion, PinnedLoader, map_tensor};
use crate::ops::*;
/// PDD image sigma grid from `pdd_config.json`.
pub const PDD_IMAGE_SIGMAS: [f32; 7] = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0];
pub fn bf16_add(a: &[u16], b: &[u16]) -> Vec<u16> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| f32_to_bf16(bf16_to_f32(x) + bf16_to_f32(y))).collect()
}
/// Packed-sequence positions, `cu_seqlens` and `seq_len` for a text-only +
/// image t2i request (latent_t = 1).
pub struct PackedLayout {
    pub positions: Vec<[f64; 3]>,
    pub cu_seqlens: Vec<usize>,
    pub img_rows: usize,
    pub seq_len: usize,
}
pub fn packed_layout(text_len: usize, latent_h: usize, latent_w: usize) -> Result<PackedLayout, String> {
    if latent_h < 2 || latent_w < 2 || latent_h % 2 != 0 || latent_w % 2 != 0 {
        return Err(format!("latent dims {latent_h}x{latent_w} must be even and >= 2")); }
    let (ph, pw) = (latent_h / 2, latent_w / 2);
    let img_rows = ph * pw;
    let used = text_len + img_rows;
    let seq_len = (used + 63) / 64 * 64;
    let mut positions = vec![[0f64; 3]; seq_len];
    for (i, p) in positions.iter_mut().enumerate().take(text_len) {
        *p = [i as f64, 0.0, 0.0]; }
    let sqrt_area = ((latent_h * latent_w) as f64).sqrt();
    let axis = |dim: usize, patch: usize| -> Vec<f64> {
        let (n, ratio) = (dim / patch, dim as f64 / sqrt_area);
        let (left, right) = ((1.0 - ratio) / 2.0, (1.0 + ratio) / 2.0);
        (0..n).map(|i| (left + (right - left) * i as f64 / n as f64) * 32.0).collect()
    };
    let (h_grid, w_grid) = (axis(latent_h, 2), axis(latent_w, 2));
    for r in 0..img_rows {
        positions[text_len + r] = [text_len as f64, h_grid[r / pw], w_grid[r % pw]]; }
    Ok(PackedLayout { positions, cu_seqlens: vec![0, used, seq_len], img_rows, seq_len })
}
fn alloc_f32<'a>(ctx: &'a IgpuContext, data: &[f32]) -> Result<IgpuBuffer<'a>, String> {
    let mut b = ctx.alloc(data.len() * 4)?;
    b.as_f32_mut().copy_from_slice(data);
    Ok(b)
}
/// Allocates an uninitialized pinned bf16 buffer and queues its read.
fn pin_bf16<'a>(ctx: &'a IgpuContext, loader: &mut PinnedLoader<'_>, name: &str, shape: &[usize]) -> Result<IgpuBuffer<'a>, String> {
    let elems: usize = shape.iter().product();
    let buf = ctx.alloc_uninit(elems * 2)?;
    loader.add(&buf, name, Some("BF16"), Some(shape))?;
    Ok(buf)
}
struct PinnedRefinerBlock<'a> {
    norm1: IgpuBuffer<'a>,
    norm2: IgpuBuffer<'a>,
    q_norm: IgpuBuffer<'a>,
    k_norm: IgpuBuffer<'a>,
    qkv_w: IgpuBuffer<'a>,
    out_w: IgpuBuffer<'a>,
    fc1_w: IgpuBuffer<'a>,
    fc2_w: IgpuBuffer<'a>,
}
struct PinnedMeta<'a> {
    cond_w: IgpuBuffer<'a>,
    cond_b: IgpuBuffer<'a>,
    refiner: Vec<PinnedRefinerBlock<'a>>,
    video_w: IgpuBuffer<'a>,
    video_b: IgpuBuffer<'a>,
    pdd_w: IgpuBuffer<'a>,
    pdd_b: IgpuBuffer<'a>,
}
/// Full DiT runner holding the pinned blocks, model meta, PDD heads and the
/// shared GPU scratch (all buffers host-pinned).
pub struct DitRunner<'a> {
    /// Dropped first: joins the NPU packer and frees NPU BOs that point into
    /// `scratch`/`blocks`, before those buffers are released.
    dual: Option<crate::dual::DualRunner>,
    pub scratch: GpuScratch<'a>,
    pub meta: ModelMeta,
    pub blocks: Vec<PinnedBlock<'a>>,
    pm: PinnedMeta<'a>,
    final_norm: IgpuBuffer<'a>,
    refine_final_norm: IgpuBuffer<'a>,
    fshift: IgpuBuffer<'a>,
    fscale: IgpuBuffer<'a>,
    fidx: IgpuBuffer<'a>,
    adaln_w_gpu: IgpuBuffer<'a>,
    adaln_b_gpu: IgpuBuffer<'a>,
    text_in: IgpuBuffer<'a>,
    latent_in: IgpuBuffer<'a>,
    logits: IgpuBuffer<'a>,
    n_blocks: usize,
    pdd_steps: usize,
    _region: Option<HostRegion<'a>>,
}
impl<'a> Drop for DitRunner<'a> {
    fn drop(&mut self) {
        // Explicitly tear down the dual runner while the pinned scratch and
        // block buffers it borrows are still alive.
        self.dual.take();
    }
}
impl<'a> DitRunner<'a> {
    pub fn load(ctx: &'a IgpuContext, ckpt_path: impl AsRef<Path>, pdd_path: impl AsRef<Path>, max_rows: usize, block_limit: usize) -> Result<Self, String> {
        let path = ckpt_path.as_ref();
        let st = SafeTensors::open(path)?;
        let meta = ModelMeta::load(&st)?;
        let n_blocks = block_limit.min(NUM_BLOCKS);
        let mut names = PinnedBlock::pack_names(n_blocks);
        names.push("condition_proj.weight".into());
        names.push("video_patch_proj.weight".into());
        for i in 0..TOKEN_REFINER_LAYERS {
            let p = format!("token_refiner.blocks.{i}");
            for suffix in ["norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight", "attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"] {
                names.push(format!("{p}.{suffix}")); } }
        names.push("final_layer.norm.weight".into());
        names.push("token_refiner.final_norm.weight".into());
        let region: Option<HostRegion<'a>> = if st.data_start() % 256 == 0 && crate::linear::pack_aligned(&st, &names).is_ok() {
            match HostRegion::map_raw(ctx, path) {
                Ok(r) => { eprintln!("[tandem] DiT weights: zero-copy mapped ({} tensors)", names.len()); Some(r) }
                Err(e) => { eprintln!("[tandem] DiT mmap failed ({e}); copying weights"); None } }
        } else { None };
        struct SendReg<'a>(&'a IgpuContext, *mut std::ffi::c_void, usize);
        impl SendReg<'_> {
            fn go(&self) -> Result<(), String> {
                let t0 = std::time::Instant::now();
                self.0.host_register(self.1, self.2)?;
                if std::env::var("H3_PROFILE").map(|v| !v.is_empty() && v != "0").unwrap_or(false) { eprintln!("[tandem] mmap register {:.1} GB in {:.3}s", self.2 as f64 / 1e9, t0.elapsed().as_secs_f64()); }
                Ok(()) } }
        unsafe impl Send for SendReg<'_> {}
        // host_register of the 21 GB mapping runs concurrently with NPU weight
        // allocation/packing and meta copies (all CPU-side or driver calls on
        // independent resources).
        std::thread::scope(|scope| -> Result<Self, String> {
        let reg_handle = region.as_ref().map(|r| {
            let (p, n) = r.raw();
            let sr = SendReg(r.ctx(), p, n);
            scope.spawn(move || sr.go()) });
        let (mut blocks, mut loader) = (Vec::with_capacity(n_blocks), PinnedLoader::new(&st));
        for i in 0..n_blocks {
            let w = BlockWeights::load_meta(&st, i)?;
            let b = match &region {
                Some(r) => PinnedBlock::map_pinned(ctx, w, &st, r, i)?,
                None => { let b = PinnedBlock::alloc_pinned(ctx, w)?; b.queue_weights(&mut loader, i)?; b } };
            blocks.push(b); }
        let nb_alloc = n_blocks.max(1);
        let (mut adaln_w_gpu, mut adaln_b_gpu) = (ctx.alloc(nb_alloc * ADALN_OUT * ADALN_DIM * 4)?, ctx.alloc(nb_alloc * ADALN_OUT * 4)?);
        {
            let (wdst, bdst) = (adaln_w_gpu.as_f32_mut(), adaln_b_gpu.as_f32_mut());
            for (i, b) in blocks.iter_mut().enumerate() {
                let (wo, bo) = (i * ADALN_OUT * ADALN_DIM, i * ADALN_OUT);
                wdst[wo..wo + ADALN_OUT * ADALN_DIM].copy_from_slice(&b.w.adaln_w);
                bdst[bo..bo + ADALN_OUT].copy_from_slice(&b.w.adaln_b);
                b.w.adaln_w = Vec::new();
                b.w.adaln_b = Vec::new(); } }
        let cond_w = match &region {
            Some(r) => map_tensor(ctx, &st, r, "condition_proj.weight", "BF16", &[HIDDEN, TEXT_DIM])?,
            None => { let b = ctx.alloc_uninit(HIDDEN * TEXT_DIM * 2)?; loader.add(&b, "condition_proj.weight", Some("BF16"), Some(&[HIDDEN, TEXT_DIM]))?; b } };
        let cond_b = alloc_f32(ctx, &meta.condition_proj_b)?;
        let mut refiner = Vec::with_capacity(TOKEN_REFINER_LAYERS);
        for i in 0..TOKEN_REFINER_LAYERS {
            let p = format!("token_refiner.blocks.{i}");
            let mut pin = |suffix: &str, shape: &[usize]| -> Result<IgpuBuffer, String> {
                let name = format!("{p}.{suffix}");
                match &region {
                    Some(r) => map_tensor(ctx, &st, r, &name, "BF16", shape),
                    None => pin_bf16(ctx, &mut loader, &name, shape) } };
            refiner.push(PinnedRefinerBlock {
                norm1: pin("norm1.weight", &[HIDDEN])?, norm2: pin("norm2.weight", &[HIDDEN])?,
                q_norm: pin("attn.q_norm.weight", &[HEAD_DIM])?, k_norm: pin("attn.k_norm.weight", &[HEAD_DIM])?,
                qkv_w: pin("attn.qkv_proj.weight", &[3 * INNER, HIDDEN])?,
                out_w: pin("attn.out_proj.weight", &[HIDDEN, INNER])?,
                fc1_w: pin("mlp.fc1.weight", &[2 * FFN, HIDDEN])?,
                fc2_w: pin("mlp.fc2.weight", &[HIDDEN, FFN])?, }); }
        let (final_norm, refine_final_norm) = if let Some(r) = &region {
            (map_tensor(ctx, &st, r, "final_layer.norm.weight", "BF16", &[HIDDEN])?,
             map_tensor(ctx, &st, r, "token_refiner.final_norm.weight", "BF16", &[HIDDEN])?)
        } else {
            (pin_bf16(ctx, &mut loader, "final_layer.norm.weight", &[HIDDEN])?,
             pin_bf16(ctx, &mut loader, "token_refiner.final_norm.weight", &[HIDDEN])?) };
        let video_w = match &region {
            Some(r) => map_tensor(ctx, &st, r, "video_patch_proj.weight", "F32", &[HIDDEN, PATCH_DIM])?,
            None => { let b = ctx.alloc_uninit(HIDDEN * PATCH_DIM * 4)?; loader.add(&b, "video_patch_proj.weight", Some("F32"), Some(&[HIDDEN, PATCH_DIM]))?; b } };
        let video_b = alloc_f32(ctx, &meta.video_patch_proj_b)?;
        let pdd = PddHeads::load(pdd_path)?;
        let (pdd_w, pdd_b) = (alloc_f32(ctx, &pdd.weight)?, alloc_f32(ctx, &pdd.bias)?);
        loader.run()?;
        eprintln!("[tandem] loaded {n_blocks} DiT blocks + meta");
        let pm = PinnedMeta { cond_w, cond_b, refiner, video_w, video_b, pdd_w, pdd_b };
        let scratch = GpuScratch::new(ctx, max_rows, n_blocks)?;
        // Safety: `scratch` and `blocks` outlive `dual` (field order + Drop).
        let dual = match unsafe { crate::dual::DualRunner::load(
            max_rows, scratch.qx.as_ptr(), scratch.qx.bytes(),
            scratch.qx_out.as_ptr(), scratch.qx_out.bytes(),
            scratch.qx_fc2.as_ptr(), scratch.qx_fc2.bytes(), &blocks,
        ) } {
            Ok(d) => d,
            Err(e) => { eprintln!("[tandem] dual disabled: {e}; using iGPU only"); None } };
        let out = Self {
            fshift: ctx.alloc(HIDDEN * 4)?, fscale: ctx.alloc(HIDDEN * 4)?,
            fidx: ctx.alloc((max_rows + 128) * 4)?,
            text_in: ctx.alloc(max_rows * TEXT_DIM * 2)?,
            latent_in: ctx.alloc(max_rows * PATCH_DIM * 4)?,
            logits: ctx.alloc(max_rows * PATCH_DIM * 4)?,
            scratch, meta, blocks, pm, final_norm, refine_final_norm, adaln_w_gpu, adaln_b_gpu,
            n_blocks, pdd_steps: pdd.steps, dual, _region: region,
        };
        if let Some(h) = reg_handle { h.join().map_err(|_| "DiT register thread panicked".to_string())??; }
        Ok(out)
        })
    }
    /// GPU `refine_prompt_embeds`: condition_proj + 2 dense token-refiner
    /// blocks + final_norm. `text_bf16` is `[t_len, 5120]`, returns `[t_len, 5376]`.
    fn refine_text_gpu(&mut self, text_bf16: &[u16], t_len: usize) -> Result<Vec<u16>, String> {
        if text_bf16.len() != t_len * TEXT_DIM {
            return Err(format!("refine_text: text len {} != t_len {t_len} * {TEXT_DIM}", text_bf16.len())); }
        if t_len > self.scratch.rows {
            return Err(format!("refine_text: t_len {t_len} > scratch rows {}", self.scratch.rows)); }
        if t_len == 0 {
            return Ok(Vec::new()); }
        self.scratch.ctx.sync()?;
        self.text_in.as_u16_mut()[..t_len * TEXT_DIM].copy_from_slice(text_bf16);
        self.scratch.tile_desc.as_i32_mut()[..3].copy_from_slice(&[0, 0, t_len as i32]);
        let (ctx, g) = (self.scratch.ctx, &self.scratch);
        let (x0, x1, h, big, mid) = (g.x0.as_ptr(), g.x1.as_ptr(), g.h.as_ptr(), g.big.as_ptr(), g.mid.as_ptr());
        let null_bias = std::ptr::null();
        unsafe {
            ctx.f32_linear(self.text_in.as_ptr(), true, self.pm.cond_w.as_ptr(), true, self.pm.cond_b.as_ptr(), x0, true, t_len, HIDDEN, TEXT_DIM)?;
            for blk in &self.pm.refiner {
                ctx.rmsnorm(x0, blk.norm1.as_ptr(), h, t_len, HIDDEN, NORM_EPS)?;
                ctx.f32_linear(h, true, blk.qkv_w.as_ptr(), true, null_bias, big, true, t_len, 3 * INNER, HIDDEN)?;
                ctx.qk_norm_rope(big, blk.q_norm.as_ptr(), blk.k_norm.as_ptr(), std::ptr::null(), t_len, NUM_HEADS, INNER, QK_NORM_EPS, false)?;
                let vtt = t_len.div_ceil(32).max(1);
                ctx.v_transpose(big, g.vt.as_ptr(), t_len, NUM_HEADS, 3 * INNER, 2 * INNER)?;
                ctx.attention_packed(big, g.vt.as_ptr(), mid, g.tile_desc.as_ptr(), 1, NUM_HEADS, 3 * INNER, INNER, INNER, 2 * INNER, vtt)?;
                ctx.f32_linear(mid, true, blk.out_w.as_ptr(), true, null_bias, x1, true, t_len, HIDDEN, INNER)?;
                ctx.add_bf16(x0, x1, x0, t_len * HIDDEN)?;
                ctx.rmsnorm(x0, blk.norm2.as_ptr(), h, t_len, HIDDEN, NORM_EPS)?;
                ctx.f32_linear(h, true, blk.fc1_w.as_ptr(), true, null_bias, big, true, t_len, 2 * FFN, HIDDEN)?;
                ctx.silu_mul(big, mid, t_len, FFN)?;
                ctx.f32_linear(mid, true, blk.fc2_w.as_ptr(), true, null_bias, x1, true, t_len, HIDDEN, FFN)?;
                ctx.add_bf16(x0, x1, x0, t_len * HIDDEN)?; }
            ctx.rmsnorm(x0, self.refine_final_norm.as_ptr(), h, t_len, HIDDEN, FINAL_NORM_EPS)?; }
        ctx.sync()?;
        Ok(self.scratch.h.as_u16()[..t_len * HIDDEN].to_vec())
    }
    /// Runs all loaded blocks on a packed sequence `[rows, 5376]` bf16.
    pub fn run_blocks(&mut self, x: &[u16], adaln_input: &[f32], combined: &[usize], cos_sin: &[u16], cu_seqlens: &[usize]) -> Result<Vec<u16>, String> {
        if x.len() % HIDDEN != 0 {
            return Err(format!("run_blocks: x len {} % {HIDDEN} != 0", x.len())); }
        let rows = x.len() / HIDDEN;
        if rows > self.scratch.rows {
            return Err(format!("rows {rows} > scratch rows {}", self.scratch.rows)); }
        if combined.len() < rows || cos_sin.len() < rows * 96 {
            return Err(format!("run_blocks: combined {} / cos_sin {} too short for {rows} rows", combined.len(), cos_sin.len())); }
        if cu_seqlens.len() < 2 || cu_seqlens.windows(2).any(|w| w[0] > w[1]) || *cu_seqlens.last().unwrap() > rows {
            return Err(format!("run_blocks: invalid cu_seqlens {cu_seqlens:?} for {rows} rows")); }
        let tiles = build_tiles(cu_seqlens);
        let num_tiles = tiles.len() / 3;
        if num_tiles > self.scratch.tile_desc.bytes() / 12 {
            return Err(format!("run_blocks: num_tiles {num_tiles} exceeds scratch capacity")); }
        self.scratch.ctx.sync()?;
        self.scratch.x0.as_u16_mut()[..rows * HIDDEN].copy_from_slice(x);
        for (i, slot) in self.scratch.idx.as_i32_mut().iter_mut().enumerate().take(rows) {
            *slot = combined[i] as i32; }
        self.scratch.cos_sin.as_u16_mut()[..rows * 96].copy_from_slice(&cos_sin[..rows * 96]);
        self.scratch.tile_desc.as_i32_mut()[..tiles.len()].copy_from_slice(&tiles);
        self.scratch.adaln_in.as_f32_mut()[..8].copy_from_slice(adaln_input);
        let ctx = self.scratch.ctx;
        unsafe {
            ctx.adaln_all(self.scratch.adaln_in.as_ptr(), self.adaln_w_gpu.as_ptr(), self.adaln_b_gpu.as_ptr(), self.scratch.adaln.as_ptr(), self.n_blocks)?; }
        for (bi, b) in self.blocks.iter().enumerate() {
            let prev_ws = if bi > 0 { self.blocks[bi - 1].fc2_ws_ptr() } else { std::ptr::null() };
            b.forward_device(&mut self.scratch, bi, rows, num_tiles, None, bi > 0, bi + 1 == self.blocks.len(), prev_ws)?; }
        self.scratch.ctx.sync()?;
        Ok(self.scratch.x0.as_u16()[..rows * HIDDEN].to_vec())
    }
    /// 6-step image denoise loop (PDD heads + Euler update on target rows).
    #[allow(clippy::too_many_arguments)]
    pub fn image_denoise(&mut self, text_bf16: &[u16], text_len: usize, latent_init: &[f32], latent_h: usize, latent_w: usize, sigmas: &[f32], dump_steps: bool) -> Result<(Vec<f32>, Vec<u16>, PackedLayout), String> {
        if sigmas.len() < 2 || sigmas.len() - 1 > self.pdd_steps {
            return Err(format!("image_denoise: sigmas len {} needs 2..={} (pdd steps {})", sigmas.len(), self.pdd_steps + 1, self.pdd_steps)); }
        if text_len > self.scratch.rows {
            return Err(format!("image_denoise: text_len {text_len} > scratch rows {}", self.scratch.rows)); }
        let layout = packed_layout(text_len, latent_h, latent_w)?;
        if latent_init.len() != layout.img_rows * PATCH_DIM {
            return Err(format!("latent_init len {} != img_rows {} * {PATCH_DIM}", latent_init.len(), layout.img_rows)); }
        let rows = layout.seq_len;
        if rows > self.scratch.rows {
            return Err(format!("seq_len {rows} > scratch rows {}", self.scratch.rows)); }
        let refined = self.refine_text_gpu(text_bf16, text_len)?;
        let cos_sin = rope_cos_sin_cache(&layout.positions, &self.meta.rope_inv_freq);
        // Row tiles for the iGPU/NPU tile pipeline (`H3_TILES`, default 4);
        // their descriptors are the concatenation of the per-tile attention
        // descriptors, so `tile_desc` holds the same entries as `build_tiles`.
        let n_tiles: usize = std::env::var("H3_TILES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let (row_tiles, tiled_desc) = crate::block::row_tiles(&layout.cu_seqlens, n_tiles.max(1));
        // Opt-in (`H3_TILE_PIPE=1`, with `H3_FC1_G=14336 H3_FC1_U=8448`): the
        // tile pipeline is correct but measured slower than the phase-balanced
        // schedule on the 395 (see docs/architecture.md), so it stays off by default.
        let mut tile_pipe = row_tiles.len() > 1
            && std::env::var("H3_TILE_PIPE").map(|v| v == "1").unwrap_or(false);
        let (tiles, num_tiles) = if tile_pipe {
            let n: usize = row_tiles.iter().map(|t| t.n_desc).sum();
            (tiled_desc, n)
        } else {
            let t = build_tiles(&layout.cu_seqlens);
            let n = t.len() / 3;
            (t, n)
        };
        let max_tiles = self.scratch.tile_desc.bytes() / 12;
        if num_tiles > max_tiles {
            return Err(format!("num_tiles {num_tiles} > capacity {max_tiles}")); }
        if tile_pipe {
            let spans: Vec<(usize, usize)> = row_tiles.iter().map(|t| (t.r0, t.r1 - t.r0)).collect();
            match self.dual.as_mut() {
                Some(d) => {
                    if let Err(e) = d.prep_fc1_tiles(&spans) {
                        eprintln!("[tandem] tile pipeline off ({e})");
                        tile_pipe = false; } },
                None => tile_pipe = false }
            if tile_pipe {
                let shape: Vec<String> = spans.iter().map(|(r0, n)| format!("{r0}+{n}")).collect();
                eprintln!("[tandem] tile pipeline: {} tiles [{}] fc1 NPU N={}", spans.len(), shape.join(" "), self.dual.as_ref().unwrap().fc1_n); } }
        self.scratch.ctx.sync()?;
        self.scratch.cos_sin.as_u16_mut()[..rows * 96].copy_from_slice(&cos_sin);
        for (i, slot) in self.scratch.idx.as_i32_mut().iter_mut().enumerate().take(rows) {
            *slot = if i < text_len { 1 } else { 0 }; }
        self.scratch.tile_desc.as_i32_mut()[..tiles.len()].copy_from_slice(&tiles);
        if tile_pipe && std::env::var("H3_TILE_DEBUG").map(|v| !v.is_empty() && v != "0").unwrap_or(false) {
            let d = self.scratch.tile_desc.as_i32();
            for t in &row_tiles {
                eprintln!("[tandem] tile r0={} r1={} desc_off={} n_desc={} desc={:?}",
                    t.r0, t.r1, t.desc_off, t.n_desc, &d[3 * t.desc_off..3 * (t.desc_off + t.n_desc)]); } }
        let (mut latent, steps, ctx) = (latent_init.to_vec(), sigmas.len() - 1, self.scratch.ctx);
        for step in 0..steps {
            let t = 1.0 - sigmas[step];
            let adaln_in = self.meta.time_embedding(t);
            self.scratch.adaln_in.as_f32_mut()[..8].copy_from_slice(&adaln_in);
            {
                let x0 = self.scratch.x0.as_u16_mut();
                x0[..text_len * HIDDEN].copy_from_slice(&refined);
                x0[(text_len + layout.img_rows) * HIDDEN..rows * HIDDEN].fill(0); }
            self.latent_in.as_f32_mut()[..layout.img_rows * PATCH_DIM].copy_from_slice(&latent);
            unsafe {
                ctx.adaln_all(self.scratch.adaln_in.as_ptr(), self.adaln_w_gpu.as_ptr(), self.adaln_b_gpu.as_ptr(), self.scratch.adaln.as_ptr(), self.n_blocks)?;
                let x0_img_ptr = (self.scratch.x0.as_ptr() as *const u8).add(text_len * HIDDEN * 2) as *mut std::ffi::c_void;
                ctx.f32_linear(self.latent_in.as_ptr(), false, self.pm.video_w.as_ptr(), false, self.pm.video_b.as_ptr(), x0_img_ptr, true, layout.img_rows, HIDDEN, PATCH_DIM)?; }
            {
                let Self { scratch, blocks, dual, .. } = self;
                for (bi, b) in blocks.iter().enumerate() {
                    if tile_pipe {
                        b.forward_tiled(scratch, bi, rows, &row_tiles, dual.as_mut(), bi > 0, bi + 1 == blocks.len())?;
                    } else {
                        let prev_ws = if bi > 0 { blocks[bi - 1].fc2_ws_ptr() } else { std::ptr::null() };
                        b.forward_device(scratch, bi, rows, num_tiles, dual.as_mut(), bi > 0, bi + 1 == blocks.len(), prev_ws)?; } } }
            let fadaln = linear_f32(&adaln_in, &self.meta.final_adaln_w, Some(&self.meta.final_adaln_b), 1, FINAL_ADALN_OUT, ADALN_DIM);
            self.fshift.as_f32_mut()[..HIDDEN].copy_from_slice(&fadaln[..HIDDEN]);
            self.fscale.as_f32_mut()[..HIDDEN].copy_from_slice(&fadaln[HIDDEN..2 * HIDDEN]);
            unsafe {
                let x_img_ptr = (self.scratch.x0.as_ptr() as *const u8).add(text_len * HIDDEN * 2) as *const std::ffi::c_void;
                ctx.modulate_rmsnorm(x_img_ptr, self.final_norm.as_ptr(), self.fshift.as_ptr(), self.fscale.as_ptr(), self.fidx.as_ptr(), self.scratch.h.as_ptr(), layout.img_rows, HIDDEN, FINAL_NORM_EPS)?;
                let (w_off, b_off) = (step * PATCH_DIM * HIDDEN * 4, step * PATCH_DIM * 4);
                ctx.f32_linear(
                    self.scratch.h.as_ptr(), true,
                    (self.pm.pdd_w.as_ptr() as *const u8).add(w_off) as *const std::ffi::c_void, false,
                    (self.pm.pdd_b.as_ptr() as *const u8).add(b_off) as *const std::ffi::c_void,
                    self.logits.as_ptr(), false, layout.img_rows, PATCH_DIM, HIDDEN,
                )?; }
            ctx.sync()?;
            let (logits, dt) = (self.logits.as_f32(), sigmas[step] - sigmas[step + 1]);
            for r in 0..layout.img_rows {
                for d in 0..PATCH_DIM {
                    latent[r * PATCH_DIM + d] += dt * logits[r * PATCH_DIM + d]; } }
            if let Ok(dir) = std::env::var("H3_DUMP_STEPS_DIR") {
                let bytes: Vec<u8> = latent.iter().flat_map(|v| v.to_le_bytes()).collect();
                let _ = std::fs::write(format!("{dir}/step_{step}.bin"), bytes); }
            if dump_steps {
                eprintln!("[tandem] step {step}: t={:.6} (bf16 {:.6}) dt={dt:.6}", t, bf16_to_f32(f32_to_bf16(t))); } }
        if self.scratch.prof_enabled {
            let parts: Vec<String> = crate::block::PROF_NAMES.iter().enumerate().map(|(i, name)| format!("\"{name}\":{:.1}", self.scratch.prof[i])).collect();
            eprintln!("[tandem] profile_ms {{ {} }}", parts.join(","));
            let t = self.scratch.prof_tile;
            eprintln!("[tandem] profile_tile_ms phase1={:.1} igpu={:.1} npu_wait={:.1} drain={:.1}", t[0], t[1], t[2], t[3]);
            if self.dual.is_some() {
                let g = &self.scratch;
                eprintln!(
                    "[tandem] profile_dual_ms npu_wait=[{:.1},{:.1},{:.1},{:.1}] pre_sync=[{:.1},{:.1},{:.1},{:.1}]",
                    g.prof_npu[0], g.prof_npu[1], g.prof_npu[2], g.prof_npu[3],
                    g.prof_psync[0], g.prof_psync[1], g.prof_psync[2], g.prof_psync[3]
                ); } }
        Ok((latent, refined, layout))
    }
}
