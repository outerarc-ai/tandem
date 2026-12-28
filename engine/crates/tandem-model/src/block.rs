//! MiniMax-H3 DiT block forward: int8 projections (regular-Hadamard
//! rotate+quantize -> rocWMMA int8 GEMM with fused xs/ws epilogue), bf16 WMMA
//! attention, qk-norm+RoPE, modulate RMSNorm, gate residuals and SiLU-gate.
//! All buffers are hipHostMalloc, so kernels chain on one stream.
use tandem_core::safetensors::SafeTensors;
use tandem_igpu::{IgpuBuffer, IgpuContext};
use crate::dit_weights::*;
use crate::linear::{HostRegion, PinnedLoader, map_tensor};
const QKV: usize = 0;
const OUT: usize = 1;
const FC1: usize = 2;
const FC2: usize = 3;
const LINEAR_DIMS: [(usize, usize); 4] = [(3 * INNER, HIDDEN), (HIDDEN, INNER), (2 * FFN, HIDDEN), (HIDDEN, FFN)];
/// Per-block AdaLN parameter slot size in f32 elements: 6 params x 3 mods x HIDDEN.
pub const ADALN_SLICE: usize = ADALN_MODALITIES * HIDDEN;
pub const ADALN_BLOCK_STRIDE: usize = ADALN_PARAMS * ADALN_SLICE;
/// Packed-attention tile descriptors `[q_row_start, key_start, key_end]` (i32).
pub fn build_tiles(cu_seqlens: &[usize]) -> Vec<i32> {
    let mut out = Vec::new();
    for d in 0..cu_seqlens.len().saturating_sub(1) {
        let (s, e) = (cu_seqlens[d], cu_seqlens[d + 1]);
        let mut q = s;
        while q < e {
            out.extend_from_slice(&[q as i32, s as i32, e as i32]);
            q += 256; } }
    out
}
/// One row tile of a packed sequence used by the iGPU/NPU tile pipeline: rows
/// `[r0, r1)` plus the attention descriptors covering exactly those rows (a
/// tile never straddles two segments, so all its rows share one key range).
#[derive(Clone, Copy, Debug)]
pub struct RowTile {
    pub r0: usize,
    pub r1: usize,
    /// Offset (in i32 entries) of this tile's descriptors in the concatenated
    /// descriptor array returned by [`row_tiles`].
    pub desc_off: usize,
    pub n_desc: usize,
}
/// Splits a packed sequence into `n` row tiles aligned to the 256-row
/// attention tiles and returns `(tiles, descriptors)` where the descriptors of
/// tile `t` live at `desc[3 * t.desc_off..3 * (t.desc_off + t.n_desc)]`.
pub fn row_tiles(cu_seqlens: &[usize], n: usize) -> (Vec<RowTile>, Vec<i32>) {
    let mut chunks: Vec<(usize, usize, usize, usize)> = Vec::new(); // q, key_start, key_end, row span
    for d in 0..cu_seqlens.len().saturating_sub(1) {
        let (s, e) = (cu_seqlens[d], cu_seqlens[d + 1]);
        let mut q = s;
        while q < e {
            chunks.push((q, s, e, 256.min(e - q)));
            q += 256; } }
    if chunks.is_empty() { return (Vec::new(), Vec::new()); }
    let n = n.clamp(1, chunks.len());
    let total: usize = chunks.iter().map(|c| c.3).sum();
    let target = total as f64 / n as f64;
    let (mut tiles, mut desc) = (Vec::with_capacity(n), Vec::with_capacity(chunks.len() * 3));
    let (mut i, mut acc) = (0usize, 0usize);
    for t in 0..n {
        if i >= chunks.len() { break; }
        let start = i;
        // Keep one chunk for every remaining tile, and stop once this tile is
        // within half an attention tile of its row target.
        while i < chunks.len() {
            if i > start && t + 1 < n {
                if chunks.len() - i <= n - t - 1 { break; }
                if (acc + 128) as f64 >= (t + 1) as f64 * target { break; } }
            acc += chunks[i].3;
            i += 1; }
        let desc_off = desc.len() / 3;
        let mut r1 = chunks[start].0 + chunks[start].3;
        for c in &chunks[start..i] {
            desc.extend_from_slice(&[c.0 as i32, c.1 as i32, c.2 as i32]);
            r1 = c.0 + c.3; }
        tiles.push(RowTile { r0: chunks[start].0, r1, desc_off, n_desc: i - start }); }
    (tiles, desc)
}
fn alloc_u16<'a>(ctx: &'a IgpuContext, data: &[u16]) -> Result<IgpuBuffer<'a>, String> {
    let mut b = ctx.alloc(data.len() * 2)?;
    b.as_u16_mut().copy_from_slice(data);
    Ok(b)
}
/// Reusable iGPU scratch for the DiT block pipeline (all host-pinned).
pub struct GpuScratch<'a> {
    pub ctx: &'a IgpuContext,
    pub rows: usize,
    pub x0: IgpuBuffer<'a>,
    pub x1: IgpuBuffer<'a>,
    pub h: IgpuBuffer<'a>,
    /// qkv projection output `[rows, QKV_N]` for the whole sequence: attention
    /// needs every row's K/V, so this stays full-length while the mlp stages
    /// run per row tile.
    pub qkv: IgpuBuffer<'a>,
    /// Per-tile fc1 output `[rows, FC1_N]` (tile views only overlap themselves).
    pub big: IgpuBuffer<'a>,
    pub mid: IgpuBuffer<'a>,
    pub vt: IgpuBuffer<'a>,
    pub vt_tiles: usize,
    pub qx: IgpuBuffer<'a>,
    /// Padded-K int8 activation views for the NPU stream of `out` and `fc2`
    /// (zero tails stay zero; written with row stride QX_OUT_LD / QX_FC2_LD).
    pub qx_out: IgpuBuffer<'a>,
    pub qx_fc2: IgpuBuffer<'a>,
    pub xs: IgpuBuffer<'a>,
    pub idx: IgpuBuffer<'a>,
    pub cos_sin: IgpuBuffer<'a>,
    pub tile_desc: IgpuBuffer<'a>,
    pub adaln: IgpuBuffer<'a>,
    pub adaln_in: IgpuBuffer<'a>,
    pub n_blocks: usize,
    pub prof_enabled: bool,
    /// Diagnostics (`H3_SERIAL=1`): wait for the NPU before launching the iGPU slice.
    pub serial: bool,
    pub prof: [f64; 11],
    /// Tile-pipeline phases (ms): phase-1 (modulate+qkv+qk_norm), tile iGPU
    /// work, NPU fc1 waits, drain (silu/fc2/gate of the last tile).
    pub prof_tile: [f64; 4],
    /// Dual-mode diagnostics (ms): NPU wait per projection (qkv/out/fc1/fc2)
    /// and pre-submit iGPU sync.
    pub prof_npu: [f64; 4],
    pub prof_psync: [f64; 4],
}
impl<'a> GpuScratch<'a> {
    pub fn new(ctx: &'a IgpuContext, rows: usize, n_blocks: usize) -> Result<Self, String> {
        let rows_pad = rows + 512;
        let max_tiles = rows_pad / 64 + 8;
        let vt_tiles = rows.div_ceil(32).max(1);
        Ok(Self {
            ctx,
            rows,
            x0: ctx.alloc(rows_pad * HIDDEN * 2)?,
            x1: ctx.alloc(rows_pad * HIDDEN * 2)?,
            h: ctx.alloc(rows_pad * HIDDEN * 2)?,
            big: ctx.alloc(rows_pad * 2 * FFN * 2)?,
            mid: ctx.alloc(rows_pad * FFN * 2)?,
            qkv: ctx.alloc(rows_pad * crate::dual::QKV_N * 2)?,
            vt: ctx.alloc(NUM_HEADS * vt_tiles * 128 * 32 * 2)?,
            vt_tiles,
            qx: ctx.alloc(rows_pad * FFN)?,
            qx_out: ctx.alloc(rows_pad * crate::dual::OUT_K_PAD)?,
            qx_fc2: ctx.alloc(rows_pad * crate::dual::FC2_K_PAD)?,
            xs: ctx.alloc(rows_pad * 4)?,
            idx: ctx.alloc(rows_pad * 4)?,
            cos_sin: ctx.alloc(rows_pad * 96 * 2)?,
            tile_desc: ctx.alloc(max_tiles * 3 * 4)?,
            adaln: ctx.alloc(n_blocks.max(1) * ADALN_BLOCK_STRIDE * 4)?,
            adaln_in: ctx.alloc(8 * 4)?,
            n_blocks,
            prof_enabled: std::env::var("H3_PROFILE").map(|v| !v.is_empty() && v != "0").unwrap_or(false),
            serial: std::env::var("H3_SERIAL").map(|v| !v.is_empty() && v != "0").unwrap_or(false),
            prof: [0.0; 11],
            prof_tile: [0.0; 4],
            prof_npu: [0.0; 4],
            prof_psync: [0.0; 4],
        })
    }
}
/// One DiT block with its int8 weights resident in hipHostMalloc buffers.
pub struct PinnedBlock<'a> {
    ctx: &'a IgpuContext,
    pub w: BlockWeights,
    wbuf: Vec<IgpuBuffer<'a>>,
    wsbuf: Vec<IgpuBuffer<'a>>,
    norm1: IgpuBuffer<'a>,
    norm2: IgpuBuffer<'a>,
    q_norm: IgpuBuffer<'a>,
    k_norm: IgpuBuffer<'a>,
}
impl<'a> PinnedBlock<'a> {
    /// Allocates the pinned int8 buffers without filling them; the caller
    /// queues `queue_weights` into a `PinnedLoader` and runs it.
    pub fn alloc_pinned(ctx: &'a IgpuContext, w: BlockWeights) -> Result<Self, String> {
        let (mut wbuf, mut wsbuf) = (Vec::with_capacity(4), Vec::with_capacity(4));
        for &(n, k) in LINEAR_DIMS.iter() {
            wbuf.push(ctx.alloc_uninit(n * k)?);
            wsbuf.push(ctx.alloc_uninit(n * 4)?); }
        Ok(Self {
            ctx,
            norm1: alloc_u16(ctx, &w.norm1)?,
            norm2: alloc_u16(ctx, &w.norm2)?,
            q_norm: alloc_u16(ctx, &w.q_norm)?,
            k_norm: alloc_u16(ctx, &w.k_norm)?,
            w,
            wbuf,
            wsbuf,
        })
    }
    /// Maps the four int8 projections zero-copy from a 395-aligned checkpoint.
    pub fn map_pinned(ctx: &'a IgpuContext, w: BlockWeights, st: &SafeTensors, region: &HostRegion<'a>, block_idx: usize) -> Result<Self, String> {
        const NAMES: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
        let (mut wbuf, mut wsbuf) = (Vec::with_capacity(4), Vec::with_capacity(4));
        for (i, name) in NAMES.iter().enumerate() {
            let p = format!("blocks.{block_idx}.{name}");
            let (n, k) = LINEAR_DIMS[i];
            wbuf.push(map_tensor(ctx, st, region, &format!("{p}.weight"), "I8", &[n, k])?);
            wsbuf.push(map_tensor(ctx, st, region, &format!("{p}.weight_scale"), "F32", &[n])?); }
        Ok(Self { ctx, norm1: alloc_u16(ctx, &w.norm1)?, norm2: alloc_u16(ctx, &w.norm2)?, q_norm: alloc_u16(ctx, &w.q_norm)?, k_norm: alloc_u16(ctx, &w.k_norm)?, w, wbuf, wsbuf })
    }
    /// Tensor names (weights + scales) required for `n_blocks` mapped blocks.
    pub fn pack_names(n_blocks: usize) -> Vec<String> {
        const NAMES: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
        let mut v = Vec::with_capacity(n_blocks * 8);
        for i in 0..n_blocks { for name in NAMES { v.push(format!("blocks.{i}.{name}.weight")); v.push(format!("blocks.{i}.{name}.weight_scale")); } }
        v
    }
    /// Queues the four int8 weights and scales of block `block_idx`.
    pub fn queue_weights(&self, loader: &mut PinnedLoader<'_>, block_idx: usize) -> Result<(), String> {
        const NAMES: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
        for (i, name) in NAMES.iter().enumerate() {
            let p = format!("blocks.{block_idx}.{name}");
            let (n, k) = LINEAR_DIMS[i];
            loader.add(&self.wbuf[i], &format!("{p}.weight"), Some("I8"), Some(&[n, k]))?;
            loader.add(&self.wsbuf[i], &format!("{p}.weight_scale"), Some("F32"), Some(&[n]))?; }
        Ok(())
    }
    /// Rows `row_off..row_off + n_slice` of projection `i` (0=qkv, 1=out,
    /// 2=fc1, 3=fc2) as `(int8 weights, f32 scales)`, for NPU packing.
    pub fn npu_slice_off(&self, i: usize, row_off: usize, n_slice: usize) -> Result<(&[u8], &[f32]), String> {
        let (n, k) = LINEAR_DIMS[i];
        if n_slice == 0 || row_off + n_slice > n {
            return Err(format!("npu_slice_off: rows {row_off}+{n_slice} out of range 1..={n}")); }
        Ok((&self.wbuf[i].as_slice()[row_off * k..(row_off + n_slice) * k],
            &self.wsbuf[i].as_f32()[row_off..row_off + n_slice]))
    }
    /// First `n_slice` output channels of projection `i` (0=qkv, 1=out,
    /// 2=fc1, 3=fc2) as `(int8 weights, f32 scales)`, for NPU packing.
    pub fn npu_slice(&self, i: usize, n_slice: usize) -> Result<(&[u8], &[f32]), String> {
        let (n, k) = LINEAR_DIMS[i];
        if n_slice == 0 || n_slice > n {
            return Err(format!("npu_slice: n_slice {n_slice} out of range 1..={n}")); }
        Ok((&self.wbuf[i].as_slice()[..n_slice * k], &self.wsbuf[i].as_f32()[..n_slice]))
    }
    /// Launches one full block forward on the iGPU stream (no host sync).
    /// Input lives in `g.x0`; the result is written back to `g.x0`.
    /// When `dual` is given, `qkv`/`out`/`fc1`/`fc2` run on the NPU (first
    /// columns) and the iGPU (remaining columns) concurrently.
    /// `fuse_prev_gate`: fold the previous block's fc2 gate residual into this
    /// block's input modulate (reads `g.x1` + `g.h`, writes `g.x0` + `qx`/`xs`).
    /// `final_gate`: materialize this block's fc2 gate residual into `g.x0`.
    pub fn fc2_ws_ptr(&self) -> *const std::ffi::c_void { self.wsbuf[FC2].as_ptr() }
    pub fn forward_device(&self, g: &mut GpuScratch, block_idx: usize, rows: usize, num_tiles: usize, mut dual: Option<&mut crate::dual::DualRunner>, fuse_prev_gate: bool, final_gate: bool, prev_fc2_ws: *const std::ffi::c_void) -> Result<(), String> {
        use crate::dual::{FC1_N, QKV_N};
        let ctx = self.ctx;
        let (qkv_n, out_n, fc1_n, fc2_n) = match dual.as_ref() {
            Some(d) => (d.qkv_n, d.out_n, d.fc1_n, d.fc2_n),
            None => (0, 0, 0, 0) };
        let base = g.adaln.as_ptr() as *const u8;
        let fptr = |off: usize| unsafe { base.add(off * 4) as *const std::ffi::c_void };
        let pbase = block_idx * ADALN_BLOCK_STRIDE;
        let (shift_msa, scale_msa, gate_msa) = (pbase, pbase + ADALN_SLICE, pbase + 2 * ADALN_SLICE);
        let (shift_mlp, scale_mlp, gate_mlp) = (pbase + 3 * ADALN_SLICE, pbase + 4 * ADALN_SLICE, pbase + 5 * ADALN_SLICE);
        let prof = g.prof_enabled;
        macro_rules! timed {
            ($idx:expr, $call:expr) => {{
                let t0 = if prof { ctx.sync()?; Some(std::time::Instant::now()) } else { None };
                $call?;
                if let Some(t0) = t0 {
                    ctx.sync()?;
                    g.prof[$idx] += t0.elapsed().as_secs_f64() * 1e3; }
            }}; }
        macro_rules! projection {
            ($idx:expr, $tidx:expr, $out:expr, $n_total:expr, $n_npu:expr, $use:expr, $vt:expr, $a:expr, $a_ld:expr) => {{
                if $use {
                    let d = dual.as_deref_mut().unwrap();
                    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                    ctx.sync()?;
                    let t1 = if prof { Some(std::time::Instant::now()) } else { None };
                    d.submit($idx, block_idx)?;
                    let out_ptr = ($out.as_ptr() as *mut u8).add($n_npu * 2) as *mut std::ffi::c_void;
                    let w_ptr = (self.wbuf[$idx].as_ptr() as *const u8).add($n_npu * LINEAR_DIMS[$idx].1) as *const std::ffi::c_void;
                    let ws_ptr = (self.wsbuf[$idx].as_ptr() as *const u8).add($n_npu * 4) as *const std::ffi::c_void;
                    let npu_ms;
                    if g.serial {
                        npu_ms = d.wait()?;
                        ctx.int8_linear_vt_ald($a, w_ptr, g.xs.as_ptr(), ws_ptr, out_ptr, rows, $n_total - $n_npu, LINEAR_DIMS[$idx].1, $n_total, $a_ld, $vt, 2 * INNER - $n_npu, g.vt_tiles)?;
                    } else {
                        ctx.int8_linear_vt_ald($a, w_ptr, g.xs.as_ptr(), ws_ptr, out_ptr, rows, $n_total - $n_npu, LINEAR_DIMS[$idx].1, $n_total, $a_ld, $vt, 2 * INNER - $n_npu, g.vt_tiles)?;
                        npu_ms = d.wait()?;
                    }
                    if let Some(t0) = t0 {
                        ctx.sync()?;
                        g.prof[$tidx] += t0.elapsed().as_secs_f64() * 1e3;
                        g.prof_npu[$idx] += npu_ms;
                        if let Some(t1) = t1 {
                            g.prof_psync[$idx] += (t1 - t0).as_secs_f64() * 1e3; } }
                } else {
                    timed!($tidx, ctx.int8_linear_vt_ald($a, self.wbuf[$idx].as_ptr(), g.xs.as_ptr(), self.wsbuf[$idx].as_ptr(), $out.as_ptr(), rows, $n_total, LINEAR_DIMS[$idx].1, $n_total, $a_ld, $vt, 2 * INNER, g.vt_tiles)); }
            }}; }
        let (npu_qkv, npu_out) = (dual.as_ref().map(|d| d.enabled(0)).unwrap_or(false), dual.as_ref().map(|d| d.enabled(1)).unwrap_or(false));
        let (npu_fc1, npu_fc2) = (dual.as_ref().map(|d| d.enabled(2)).unwrap_or(false), dual.as_ref().map(|d| d.enabled(3)).unwrap_or(false));
        unsafe {
            if fuse_prev_gate {
                let gate_prev = pbase - ADALN_BLOCK_STRIDE + 5 * ADALN_SLICE;
                timed!(0, if npu_fc2 {
                    let d = dual.as_deref_mut().unwrap();
                    ctx.gate_modulate_rotq(g.x1.as_ptr(), fptr(gate_prev), g.h.as_ptr(), g.xs.as_ptr(), d.c_fc2.as_ptr(), prev_fc2_ws, g.idx.as_ptr(), self.norm1.as_ptr(), fptr(shift_msa), fptr(scale_msa), g.x0.as_ptr(), g.qx.as_ptr(), g.xs.as_ptr(), rows, HIDDEN, NORM_EPS, fc2_n)
                } else {
                    ctx.gate_modulate_rotq(g.x1.as_ptr(), fptr(gate_prev), g.h.as_ptr(), g.xs.as_ptr(), std::ptr::null(), std::ptr::null(), g.idx.as_ptr(), self.norm1.as_ptr(), fptr(shift_msa), fptr(scale_msa), g.x0.as_ptr(), g.qx.as_ptr(), g.xs.as_ptr(), rows, HIDDEN, NORM_EPS, 0)
                });
            } else {
                timed!(0, ctx.modulate_rotq(g.x0.as_ptr(), self.norm1.as_ptr(), fptr(shift_msa), fptr(scale_msa), g.idx.as_ptr(), g.qx.as_ptr(), g.xs.as_ptr(), rows, HIDDEN, NORM_EPS));
            }
            projection!(QKV, 1, g.qkv, QKV_N, qkv_n, npu_qkv, g.vt.as_ptr() as *mut std::ffi::c_void, g.qx.as_ptr(), HIDDEN);
            timed!(2, if npu_qkv {
                let d = dual.as_deref_mut().unwrap();
                ctx.qk_norm_rope_split(g.qkv.as_ptr(), d.c_qkv.as_ptr(), g.xs.as_ptr(), self.wsbuf[QKV].as_ptr(), self.q_norm.as_ptr(), self.k_norm.as_ptr(), g.cos_sin.as_ptr(), rows, NUM_HEADS, INNER, QK_NORM_EPS, true, QKV_N, qkv_n, qkv_n)
            } else {
                ctx.qk_norm_rope(g.qkv.as_ptr(), self.q_norm.as_ptr(), self.k_norm.as_ptr(), g.cos_sin.as_ptr(), rows, NUM_HEADS, INNER, QK_NORM_EPS, true)
            });
            timed!(3, ctx.attention_packed(g.qkv.as_ptr(), g.vt.as_ptr(), g.mid.as_ptr(), g.tile_desc.as_ptr(), num_tiles, NUM_HEADS, QKV_N, INNER, INNER, 2 * INNER, g.vt_tiles));
            timed!(4, ctx.rotate_quantize_ld(g.mid.as_ptr(), g.qx_out.as_ptr(), g.xs.as_ptr(), rows, INNER, crate::dual::OUT_K_PAD));
            projection!(OUT, 5, g.h, HIDDEN, out_n, npu_out, std::ptr::null_mut(), g.qx_out.as_ptr(), crate::dual::OUT_K_PAD);
            timed!(6, if npu_out {
                let d = dual.as_deref_mut().unwrap();
                ctx.gate_modulate_rotq(g.x0.as_ptr(), fptr(gate_msa), g.h.as_ptr(), g.xs.as_ptr(), d.c_out.as_ptr(), self.wsbuf[OUT].as_ptr(), g.idx.as_ptr(), self.norm2.as_ptr(), fptr(shift_mlp), fptr(scale_mlp), g.x1.as_ptr(), g.qx.as_ptr(), g.xs.as_ptr(), rows, HIDDEN, NORM_EPS, out_n)
            } else {
                ctx.gate_modulate_rotq(g.x0.as_ptr(), fptr(gate_msa), g.h.as_ptr(), g.xs.as_ptr(), std::ptr::null(), std::ptr::null(), g.idx.as_ptr(), self.norm2.as_ptr(), fptr(shift_mlp), fptr(scale_mlp), g.x1.as_ptr(), g.qx.as_ptr(), g.xs.as_ptr(), rows, HIDDEN, NORM_EPS, 0)
            });
            projection!(FC1, 7, g.big, FC1_N, fc1_n, npu_fc1, std::ptr::null_mut(), g.qx.as_ptr(), HIDDEN);
            timed!(8, if npu_fc1 {
                let d = dual.as_deref_mut().unwrap();
                let sg = d.split_g;
                let uc = (d.c_fc1.as_ptr() as *const u8).add(sg * 4) as *const std::ffi::c_void;
                ctx.silu_mul_rotq_ld2(g.big.as_ptr(), d.c_fc1.as_ptr(), uc, g.xs.as_ptr(), self.wsbuf[FC1].as_ptr(), g.qx_fc2.as_ptr(), g.xs.as_ptr(), rows, FFN, FC1_N, fc1_n, fc1_n, sg, fc1_n - sg, crate::dual::FC2_K_PAD)
            } else {
                ctx.silu_mul_rotq_ld(g.big.as_ptr(), std::ptr::null(), g.xs.as_ptr(), std::ptr::null(), g.qx_fc2.as_ptr(), g.xs.as_ptr(), rows, FFN, FC1_N, 0, 0, crate::dual::FC2_K_PAD)
            });
            projection!(FC2, 10, g.h, HIDDEN, fc2_n, npu_fc2, std::ptr::null_mut(), g.qx_fc2.as_ptr(), crate::dual::FC2_K_PAD);
            if final_gate {
                timed!(6, if npu_fc2 {
                    let d = dual.as_deref_mut().unwrap();
                    ctx.gate_residual_split(g.x1.as_ptr(), fptr(gate_mlp), g.h.as_ptr(), g.xs.as_ptr(), d.c_fc2.as_ptr(), self.wsbuf[FC2].as_ptr(), g.idx.as_ptr(), g.x0.as_ptr(), rows, HIDDEN, fc2_n)
                } else {
                    ctx.gate_residual(g.x1.as_ptr(), fptr(gate_mlp), g.h.as_ptr(), g.idx.as_ptr(), g.x0.as_ptr(), rows, HIDDEN)
                });
            } }
        Ok(())
    }
    /// Tile pipeline: `qkv`/`qk_norm` stay block-wide (attention needs every
    /// row's K/V), then `attn -> rotq -> out -> gate -> fc1 -> silu -> fc2 ->
    /// gate` run per row tile. The NPU runs fc1(t) while the iGPU works on the
    /// next tile's attention/out, so the NPU is no longer idle during the
    /// attention phase; `out`/`fc2` stay on the iGPU (small-N NPU slices are
    /// inefficient). The NPU is waited one tile behind (`drain`), so only one
    /// fc1 GEMM is ever in flight.
    pub fn forward_tiled(&self, g: &mut GpuScratch, block_idx: usize, rows: usize, tiles: &[RowTile],
                         mut dual: Option<&mut crate::dual::DualRunner>, fuse_prev_gate: bool, final_gate: bool) -> Result<(), String> {
        use crate::dual::{FC1_N, FC2_K_PAD, OUT_K_PAD, QKV_N};
        if tiles.is_empty() { return Err("forward_tiled: no row tiles".into()); }
        let ctx = self.ctx;
        let base = g.adaln.as_ptr() as *const u8;
        let fptr = |off: usize| unsafe { base.add(off * 4) as *const std::ffi::c_void };
        let pbase = block_idx * ADALN_BLOCK_STRIDE;
        let (shift_msa, scale_msa, gate_msa) = (pbase, pbase + ADALN_SLICE, pbase + 2 * ADALN_SLICE);
        let (shift_mlp, scale_mlp, gate_mlp) = (pbase + 3 * ADALN_SLICE, pbase + 4 * ADALN_SLICE, pbase + 5 * ADALN_SLICE);
        let prof = g.prof_enabled;
        let (qkv_n, fc1_n, sg) = {
            let d = dual.as_ref().ok_or("forward_tiled: needs the NPU fc1 slice")?;
            (d.qkv_n, d.fc1_n, d.split_g) };
        // Diagnostics: `H3_TILE_NPU=0` runs fc1 entirely on the iGPU (no NPU
        // fc1 submission) to isolate iGPU tiling from the NPU tile GEMM.
        let npu_fc1 = !std::env::var("H3_TILE_NPU").map(|v| v == "0").unwrap_or(false);
        let fc1_igpu_n = if npu_fc1 { FC1_N - fc1_n } else { FC1_N };
        unsafe {
            // ---- phase 1: modulate + qkv + qk-norm over all rows ----
            let t_ph = if prof { ctx.sync()?; Some(std::time::Instant::now()) } else { None };
            {
                if fuse_prev_gate {
                    let gate_prev = pbase - ADALN_BLOCK_STRIDE + 5 * ADALN_SLICE;
                    ctx.gate_modulate_rotq(g.x1.as_ptr(), fptr(gate_prev), g.h.as_ptr(), g.xs.as_ptr(), std::ptr::null(), std::ptr::null(), g.idx.as_ptr(), self.norm1.as_ptr(), fptr(shift_msa), fptr(scale_msa), g.x0.as_ptr(), g.qx.as_ptr(), g.xs.as_ptr(), rows, HIDDEN, NORM_EPS, 0)?;
                } else {
                    ctx.modulate_rotq(g.x0.as_ptr(), self.norm1.as_ptr(), fptr(shift_msa), fptr(scale_msa), g.idx.as_ptr(), g.qx.as_ptr(), g.xs.as_ptr(), rows, HIDDEN, NORM_EPS)?;
                }
                let d = dual.as_deref_mut().unwrap();
                ctx.sync()?;
                d.submit(QKV, block_idx)?;
                let out_ptr = (g.qkv.as_ptr() as *mut u8).add(qkv_n * 2) as *mut std::ffi::c_void;
                let w_ptr = (self.wbuf[QKV].as_ptr() as *const u8).add(qkv_n * HIDDEN) as *const std::ffi::c_void;
                let ws_ptr = (self.wsbuf[QKV].as_ptr() as *const u8).add(qkv_n * 4) as *const std::ffi::c_void;
                ctx.int8_linear_vt_ald(g.qx.as_ptr(), w_ptr, g.xs.as_ptr(), ws_ptr, out_ptr, rows, QKV_N - qkv_n, HIDDEN, QKV_N, HIDDEN, g.vt.as_ptr(), 2 * INNER - qkv_n, g.vt_tiles)?;
                d.wait()?;
                ctx.qk_norm_rope_split(g.qkv.as_ptr(), d.c_qkv.as_ptr(), g.xs.as_ptr(), self.wsbuf[QKV].as_ptr(), self.q_norm.as_ptr(), self.k_norm.as_ptr(), g.cos_sin.as_ptr(), rows, NUM_HEADS, INNER, QK_NORM_EPS, true, QKV_N, qkv_n, qkv_n)?;
            }
            ctx.sync()?;
            if let Some(t) = t_ph { g.prof_tile[0] += t.elapsed().as_secs_f64() * 1e3; }
            let d = dual.as_deref_mut().unwrap();
            let mptr = |p: *mut std::ffi::c_void, n: usize| (p as *mut u8).add(n) as *mut std::ffi::c_void;
            macro_rules! tail {
                ($tile:expr) => {{
                    let (t0, nr) = ($tile.r0, $tile.r1 - $tile.r0);
                    let (hb, hc, ld_b, s_g, s_c) = if npu_fc1 {
                        let cb = mptr(d.c_fc1.as_ptr(), t0 * fc1_n * 4);
                        let uc = (cb as *const u8).add(sg * 4) as *mut std::ffi::c_void;
                        (cb, uc, fc1_n, sg, fc1_n - sg)
                    } else { (g.big.as_ptr(), g.big.as_ptr(), 0usize, 0usize, 0usize) };
                    ctx.silu_mul_rotq_ld2(mptr(g.big.as_ptr(), t0 * FC1_N * 2), hb, hc, mptr(g.xs.as_ptr(), t0 * 4), self.wsbuf[FC1].as_ptr(), mptr(g.qx_fc2.as_ptr(), t0 * FC2_K_PAD), mptr(g.xs.as_ptr(), t0 * 4), nr, FFN, FC1_N, ld_b, ld_b, s_g, s_c, FC2_K_PAD)?;
                    ctx.int8_linear_vt_ald(mptr(g.qx_fc2.as_ptr(), t0 * FC2_K_PAD), self.wbuf[FC2].as_ptr(), mptr(g.xs.as_ptr(), t0 * 4), self.wsbuf[FC2].as_ptr(), mptr(g.h.as_ptr(), t0 * HIDDEN * 2), nr, HIDDEN, FFN, HIDDEN, FC2_K_PAD, std::ptr::null_mut(), 0, g.vt_tiles)?;
                    if final_gate {
                        ctx.gate_residual(mptr(g.x1.as_ptr(), t0 * HIDDEN * 2), fptr(gate_mlp), mptr(g.h.as_ptr(), t0 * HIDDEN * 2), mptr(g.idx.as_ptr(), t0 * 4), mptr(g.x0.as_ptr(), t0 * HIDDEN * 2), nr, HIDDEN)?; }
                }};
            }
            // ---- phase 2: per-tile pipeline ----
            // Diagnostics: `H3_TILE_ATTN=0` runs all attention before the loop.
            let attn_all = std::env::var("H3_TILE_ATTN").map(|v| v == "0").unwrap_or(false);
            if attn_all {
                let nd: usize = tiles.iter().map(|t| t.n_desc).sum();
                ctx.attention_packed(g.qkv.as_ptr(), g.vt.as_ptr(), g.mid.as_ptr(), g.tile_desc.as_ptr(), nd, NUM_HEADS, QKV_N, INNER, INNER, 2 * INNER, g.vt_tiles)?; }
            for (ti, tile) in tiles.iter().enumerate() {
                let (t0, nr) = (tile.r0, tile.r1 - tile.r0);
                let t_ig = if prof { Some(std::time::Instant::now()) } else { None };
                // `desc_off` counts descriptor triples: 3 i32 = 12 bytes each.
                let desc = (g.tile_desc.as_ptr() as *const u8).add(tile.desc_off * 12) as *const std::ffi::c_void;
                if !attn_all {
                    ctx.attention_packed(g.qkv.as_ptr(), g.vt.as_ptr(), g.mid.as_ptr(), desc, tile.n_desc, NUM_HEADS, QKV_N, INNER, INNER, 2 * INNER, g.vt_tiles)?; }
                ctx.rotate_quantize_ld(mptr(g.mid.as_ptr(), t0 * INNER * 2), mptr(g.qx_out.as_ptr(), t0 * OUT_K_PAD), mptr(g.xs.as_ptr(), t0 * 4), nr, INNER, OUT_K_PAD)?;
                ctx.int8_linear_vt_ald(mptr(g.qx_out.as_ptr(), t0 * OUT_K_PAD), self.wbuf[OUT].as_ptr(), mptr(g.xs.as_ptr(), t0 * 4), self.wsbuf[OUT].as_ptr(), mptr(g.h.as_ptr(), t0 * HIDDEN * 2), nr, HIDDEN, INNER, HIDDEN, OUT_K_PAD, std::ptr::null_mut(), 0, g.vt_tiles)?;
                ctx.gate_modulate_rotq(mptr(g.x0.as_ptr(), t0 * HIDDEN * 2), fptr(gate_msa), mptr(g.h.as_ptr(), t0 * HIDDEN * 2), mptr(g.xs.as_ptr(), t0 * 4), std::ptr::null(), std::ptr::null(), mptr(g.idx.as_ptr(), t0 * 4), self.norm2.as_ptr(), fptr(shift_mlp), fptr(scale_mlp), mptr(g.x1.as_ptr(), t0 * HIDDEN * 2), mptr(g.qx.as_ptr(), t0 * HIDDEN), mptr(g.xs.as_ptr(), t0 * 4), nr, HIDDEN, NORM_EPS, 0)?;
                if let Some(t) = t_ig { ctx.sync()?; g.prof_tile[1] += t.elapsed().as_secs_f64() * 1e3; }
                // NPU: qx(t) must be visible before submit; then at most one GEMM in flight.
                let t_np = if prof { Some(std::time::Instant::now()) } else { None };
                ctx.sync()?;
                if ti > 0 && npu_fc1 { let ms = d.wait()?; g.prof_tile[2] += ms; }
                if npu_fc1 { d.submit_fc1_tile(block_idx, ti)?; }
                if let Some(t) = t_np { g.prof_tile[2] += t.elapsed().as_secs_f64() * 1e3; }
                // iGPU: this tile's fc1 share, then the previous tile's mlp tail.
                let (fo, fnn) = if npu_fc1 { (fc1_n, fc1_igpu_n) } else { (0, FC1_N) };
                let w1 = (self.wbuf[FC1].as_ptr() as *const u8).add(fo * HIDDEN) as *const std::ffi::c_void;
                let ws1 = (self.wsbuf[FC1].as_ptr() as *const u8).add(fo * 4) as *const std::ffi::c_void;
                let out1 = (g.big.as_ptr() as *mut u8).add(t0 * FC1_N * 2 + fo * 2) as *mut std::ffi::c_void;
                ctx.int8_linear_ld(mptr(g.qx.as_ptr(), t0 * HIDDEN), w1, mptr(g.xs.as_ptr(), t0 * 4), ws1, out1, nr, fnn, HIDDEN, FC1_N)?;
                if ti > 0 { tail!(tiles[ti - 1]); }
            }
            let t_dr = if prof { Some(std::time::Instant::now()) } else { None };
            if npu_fc1 { d.wait()?; }
            tail!(tiles[tiles.len() - 1]);
            ctx.sync()?;
            if let Some(t) = t_dr { g.prof_tile[3] += t.elapsed().as_secs_f64() * 1e3; }
        }
        Ok(())
    }
}
pub const PROF_NAMES: [&str; 11] = [
    "gate_mod1", "int8_qkv", "qk_norm_rope", "attention", "rotq_attn", "int8_out",
    "gate_mod2", "int8_fc1", "silu_rotq", "unused", "int8_fc2",
];
