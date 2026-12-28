//! Text encoder (Qwen3-VL 32B, 50 layers) on the iGPU: all per-layer work
//! (rmsnorm, rotate+quantize, int8 linears, qk-norm+RoPE, causal GQA
//! attention, SwiGLU, residual adds) stays in pinned host-visible buffers and
//! runs as one queued kernel chain per forward pass.
use std::ffi::c_void;
use std::path::Path;
use tandem_core::safetensors::SafeTensors;
use tandem_igpu::{IgpuBuffer, IgpuContext};
use crate::linear::{HostRegion, PinnedLinear, PinnedLoader};
use crate::ops::rope_cos_sin_standard;
pub const TE_HIDDEN: usize = 5120;
pub const TE_HEADS: usize = 64;
pub const TE_KV_HEADS: usize = 8;
pub const TE_HEAD_DIM: usize = 128;
pub const TE_FFN: usize = 25600;
pub const TE_LAYERS: usize = 50;
pub const TE_NORM_EPS: f32 = 1e-6;
pub const TE_ROPE_THETA: f32 = 5_000_000.0;
const Q_DIM: usize = TE_HEADS * TE_HEAD_DIM;
const KV_DIM: usize = TE_KV_HEADS * TE_HEAD_DIM;
const NORM_STRIDE: usize = TE_HIDDEN * 2 + TE_HEAD_DIM * 2;
fn read_bf16_len(st: &SafeTensors, name: &str, len: usize) -> Result<Vec<u16>, String> {
    let v = st.read_bf16_bits(name)?;
    if v.len() != len { return Err(format!("{name}: len {} != expected {len}", v.len())); }
    Ok(v)
}
pub struct PinnedTeLayer<'a> {
    pub q: PinnedLinear<'a>,
    pub k: PinnedLinear<'a>,
    pub v: PinnedLinear<'a>,
    pub o: PinnedLinear<'a>,
    pub gate: PinnedLinear<'a>,
    pub up: PinnedLinear<'a>,
    pub down: PinnedLinear<'a>,
}
impl<'a> PinnedTeLayer<'a> {
    fn alloc(ctx: &'a IgpuContext) -> Result<Self, String> {
        Ok(Self {
            q: PinnedLinear::alloc(ctx, Q_DIM, TE_HIDDEN)?,
            k: PinnedLinear::alloc(ctx, KV_DIM, TE_HIDDEN)?,
            v: PinnedLinear::alloc(ctx, KV_DIM, TE_HIDDEN)?,
            o: PinnedLinear::alloc(ctx, TE_HIDDEN, Q_DIM)?,
            gate: PinnedLinear::alloc(ctx, TE_FFN, TE_HIDDEN)?,
            up: PinnedLinear::alloc(ctx, TE_FFN, TE_HIDDEN)?,
            down: PinnedLinear::alloc(ctx, TE_HIDDEN, TE_FFN)?,
        })
    }
    fn map(ctx: &'a IgpuContext, st: &SafeTensors, region: &HostRegion<'a>, p: &str) -> Result<Self, String> {
        let m = |proj: &str, n: usize, k: usize| PinnedLinear::map(ctx, st, region, &format!("{p}.{proj}"), n, k);
        Ok(Self {
            q: m("self_attn.q_proj", Q_DIM, TE_HIDDEN)?,
            k: m("self_attn.k_proj", KV_DIM, TE_HIDDEN)?,
            v: m("self_attn.v_proj", KV_DIM, TE_HIDDEN)?,
            o: m("self_attn.o_proj", TE_HIDDEN, Q_DIM)?,
            gate: m("mlp.gate_proj", TE_FFN, TE_HIDDEN)?,
            up: m("mlp.up_proj", TE_FFN, TE_HIDDEN)?,
            down: m("mlp.down_proj", TE_HIDDEN, TE_FFN)?,
        })
    }
    fn queue(&self, loader: &mut PinnedLoader<'_>, p: &str) -> Result<(), String> {
        for (proj, name) in [
            (&self.q, "self_attn.q_proj"), (&self.k, "self_attn.k_proj"), (&self.v, "self_attn.v_proj"),
            (&self.o, "self_attn.o_proj"), (&self.gate, "mlp.gate_proj"), (&self.up, "mlp.up_proj"), (&self.down, "mlp.down_proj"),
        ] { proj.queue(loader, &format!("{p}.{name}"))?; }
        Ok(())
    }
}
pub struct TeRunner<'a> {
    ctx: &'a IgpuContext,
    pub layers: Vec<PinnedTeLayer<'a>>,
    st: SafeTensors,
    inv_freq: Vec<f32>,
    _region: Option<HostRegion<'a>>,
    norms: IgpuBuffer<'a>,
    x: IgpuBuffer<'a>,
    h: IgpuBuffer<'a>,
    q: IgpuBuffer<'a>,
    k: IgpuBuffer<'a>,
    v: IgpuBuffer<'a>,
    attn: IgpuBuffer<'a>,
    o: IgpuBuffer<'a>,
    gate: IgpuBuffer<'a>,
    up: IgpuBuffer<'a>,
    mid: IgpuBuffer<'a>,
    bqx: IgpuBuffer<'a>,
    bxs: IgpuBuffer<'a>,
    cos: IgpuBuffer<'a>,
    sin: IgpuBuffer<'a>,
    rows: usize,
}
impl<'a> TeRunner<'a> {
    pub fn load(ctx: &'a IgpuContext, ckpt_path: impl AsRef<Path>, max_rows: usize, layer_limit: usize) -> Result<Self, String> {
        let path = ckpt_path.as_ref();
        let st = SafeTensors::open(path)?;
        let n_layers = layer_limit.min(TE_LAYERS);
        const PROJS: [&str; 7] = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
        let mut names = Vec::with_capacity(n_layers * 14);
        for i in 0..n_layers { for proj in PROJS { names.push(format!("model.layers.{i}.{proj}.weight")); names.push(format!("model.layers.{i}.{proj}.weight_scale")); } }
        let region: Option<HostRegion<'a>> = if st.data_start() % 256 == 0 && crate::linear::pack_aligned(&st, &names).is_ok() {
            match HostRegion::map(ctx, path) {
                Ok(r) => { eprintln!("[tandem] TE weights: zero-copy mapped ({} tensors)", names.len()); Some(r) }
                Err(e) => { eprintln!("[tandem] TE mmap failed ({e}); copying weights"); None } }
        } else { None };
        let mut layers = Vec::with_capacity(n_layers);
        let mut norms_host = vec![0u16; n_layers * NORM_STRIDE];
        for i in 0..n_layers {
            let p = format!("model.layers.{i}");
            let layer = if let Some(r) = &region { PinnedTeLayer::map(ctx, &st, r, &p)? } else { PinnedTeLayer::alloc(ctx)? };
            let base = i * NORM_STRIDE;
            for (name, off, len) in [
                ("input_layernorm.weight", 0, TE_HIDDEN),
                ("post_attention_layernorm.weight", TE_HIDDEN, TE_HIDDEN),
                ("self_attn.q_norm.weight", 2 * TE_HIDDEN, TE_HEAD_DIM),
                ("self_attn.k_norm.weight", 2 * TE_HIDDEN + TE_HEAD_DIM, TE_HEAD_DIM),
            ] { norms_host[base + off..base + off + len].copy_from_slice(&read_bf16_len(&st, &format!("{p}.{name}"), len)?); }
            layers.push(layer); }
        if region.is_none() {
            let mut loader = PinnedLoader::new(&st);
            for (i, layer) in layers.iter().enumerate() { layer.queue(&mut loader, &format!("model.layers.{i}"))?; }
            loader.run()?; }
        eprintln!("[tandem] loaded {n_layers} TE layers");
        let inv_freq: Vec<f32> = (0..TE_HEAD_DIM / 2).map(|i| 1.0 / TE_ROPE_THETA.powf((2 * i) as f32 / TE_HEAD_DIM as f32)).collect();
        let mut norms = ctx.alloc(norms_host.len() * 2)?;
        norms.as_u16_mut()[..norms_host.len()].copy_from_slice(&norms_host);
        let rows = max_rows.max(1);
        let bf = |n: usize| ctx.alloc(n * 2);
        Ok(Self {
            ctx, layers, st, inv_freq, _region: region, norms,
            x: bf(rows * TE_HIDDEN)?, h: bf(rows * TE_HIDDEN)?, q: bf(rows * Q_DIM)?, k: bf(rows * KV_DIM)?, v: bf(rows * KV_DIM)?,
            attn: bf(rows * Q_DIM)?, o: bf(rows * TE_HIDDEN)?, gate: bf(rows * TE_FFN)?, up: bf(rows * TE_FFN)?, mid: bf(rows * TE_FFN)?,
            bqx: ctx.alloc(rows * TE_FFN)?, bxs: ctx.alloc(rows * 4)?, cos: bf(rows * 64)?, sin: bf(rows * 64)?, rows,
        })
    }
    /// `ids` (u32 token ids, may include trailing pad tokens) -> `[T, 5120]`
    /// bf16 hidden states after layer 50 (unnormalized).
    pub fn forward(&mut self, ids: &[u32]) -> Result<Vec<u16>, String> {
        let s = ids.len();
        if s == 0 { return Err("te forward: empty ids".into()); }
        if s > self.rows { return Err(format!("te forward: {s} rows > capacity {}", self.rows)); }
        {
            let row_bytes = TE_HIDDEN * 2;
            let x = self.x.as_u16_mut();
            for (i, &id) in ids.iter().enumerate() {
                let raw = self.st.read_raw_range("model.embed_tokens.weight", id as usize * row_bytes, row_bytes)?;
                for (j, c) in raw.chunks_exact(2).enumerate() { x[i * TE_HIDDEN + j] = u16::from_le_bytes([c[0], c[1]]); } } }
        let positions: Vec<f32> = (0..s).map(|i| i as f32).collect();
        let (cos, sin) = rope_cos_sin_standard(&positions, &self.inv_freq);
        self.cos.as_u16_mut()[..s * 64].copy_from_slice(&cos);
        self.sin.as_u16_mut()[..s * 64].copy_from_slice(&sin);
        let ctx = self.ctx;
        let (x, h, q, k, v) = (self.x.as_ptr(), self.h.as_ptr(), self.q.as_ptr(), self.k.as_ptr(), self.v.as_ptr());
        let (attn, o, gate, up, mid) = (self.attn.as_ptr(), self.o.as_ptr(), self.gate.as_ptr(), self.up.as_ptr(), self.mid.as_ptr());
        let (bqx, bxs, cos_p, sin_p) = (self.bqx.as_ptr(), self.bxs.as_ptr(), self.cos.as_ptr(), self.sin.as_ptr());
        let norms = self.norms.as_ptr() as *const u16;
        unsafe {
            for (li, layer) in self.layers.iter().enumerate() {
                let nw = norms.add(li * NORM_STRIDE);
                let (in_ln, post_ln) = (nw as *const c_void, nw.add(TE_HIDDEN) as *const c_void);
                let (qn, kn) = (nw.add(2 * TE_HIDDEN) as *const c_void, nw.add(2 * TE_HIDDEN + TE_HEAD_DIM) as *const c_void);
                ctx.rmsnorm(x, in_ln, h, s, TE_HIDDEN, TE_NORM_EPS)?;
                ctx.rotate_quantize(h, bqx, bxs, s, TE_HIDDEN)?;
                ctx.int8_linear(bqx, layer.q.wbuf.as_ptr(), bxs, layer.q.wsbuf.as_ptr(), q, s, Q_DIM, TE_HIDDEN)?;
                ctx.int8_linear(bqx, layer.k.wbuf.as_ptr(), bxs, layer.k.wsbuf.as_ptr(), k, s, KV_DIM, TE_HIDDEN)?;
                ctx.int8_linear(bqx, layer.v.wbuf.as_ptr(), bxs, layer.v.wsbuf.as_ptr(), v, s, KV_DIM, TE_HIDDEN)?;
                ctx.te_qk_norm_rope(q, k, qn, kn, cos_p, sin_p, s, TE_HEADS, TE_KV_HEADS, TE_NORM_EPS)?;
                ctx.te_attention_causal_gqa(q, k, v, attn, s, TE_HEADS, TE_KV_HEADS)?;
                ctx.rotate_quantize(attn, bqx, bxs, s, Q_DIM)?;
                ctx.int8_linear(bqx, layer.o.wbuf.as_ptr(), bxs, layer.o.wsbuf.as_ptr(), o, s, TE_HIDDEN, Q_DIM)?;
                ctx.add_bf16(x, o, x, s * TE_HIDDEN)?;
                ctx.rmsnorm(x, post_ln, h, s, TE_HIDDEN, TE_NORM_EPS)?;
                ctx.rotate_quantize(h, bqx, bxs, s, TE_HIDDEN)?;
                ctx.int8_linear(bqx, layer.gate.wbuf.as_ptr(), bxs, layer.gate.wsbuf.as_ptr(), gate, s, TE_FFN, TE_HIDDEN)?;
                ctx.int8_linear(bqx, layer.up.wbuf.as_ptr(), bxs, layer.up.wsbuf.as_ptr(), up, s, TE_FFN, TE_HIDDEN)?;
                ctx.te_swiglu(gate, up, mid, s, TE_FFN)?;
                ctx.rotate_quantize(mid, bqx, bxs, s, TE_FFN)?;
                ctx.int8_linear(bqx, layer.down.wbuf.as_ptr(), bxs, layer.down.wsbuf.as_ptr(), o, s, TE_HIDDEN, TE_FFN)?;
                ctx.add_bf16(x, o, x, s * TE_HIDDEN)?; } }
        ctx.sync()?;
        Ok(self.x.as_u16()[..s * TE_HIDDEN].to_vec())
    }
}
