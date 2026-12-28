//! MiniMax-H3-Image (pruned, curve AdaLN) DiT weight definitions and loader
//! for the Comfy `pruned_int8_convrot` checkpoint plus the stub PDD heads.
use tandem_core::safetensors::SafeTensors;
pub const HIDDEN: usize = 5376;
pub const NUM_HEADS: usize = 56;
pub const HEAD_DIM: usize = 128;
pub const INNER: usize = NUM_HEADS * HEAD_DIM; // 7168
pub const FFN: usize = 14336;
pub const TEXT_DIM: usize = 5120;
pub const LATENTS_DIM: usize = 24;
pub const PATCH_DIM: usize = 96; // 24 * 1 * 2 * 2
pub const NORM_EPS: f32 = 1e-5;
pub const QK_NORM_EPS: f32 = 1e-5;
pub const FINAL_NORM_EPS: f32 = 1e-5;
pub const ADALN_MODALITIES: usize = 3;
pub const ADALN_PARAMS: usize = 6;
pub const ADALN_OUT: usize = ADALN_PARAMS * HIDDEN * ADALN_MODALITIES; // 96768
pub const FINAL_ADALN_OUT: usize = 2 * HIDDEN; // 10752
pub const ADALN_TABLE_ROWS: usize = 1025;
pub const ADALN_DIM: usize = 8;
pub const PDD_STEPS: usize = 6;
pub const NUM_BLOCKS: usize = 50;
pub const TOKEN_REFINER_LAYERS: usize = 2;
/// Per-block small weights; the four int8 projections are streamed straight
/// into pinned buffers by the loader (`PinnedBlock`).
pub struct BlockWeights {
    pub norm1: Vec<u16>,
    pub norm2: Vec<u16>,
    pub q_norm: Vec<u16>,
    pub k_norm: Vec<u16>,
    /// [96768, 8] fp32 (converted from F16).
    pub adaln_w: Vec<f32>,
    /// [96768] fp32 (converted from BF16).
    pub adaln_b: Vec<f32>,
}
fn check_len(name: &str, got: usize, want: usize) -> Result<(), String> {
    if got != want { Err(format!("{name}: len {got} != expected {want}")) } else { Ok(()) }
}
impl BlockWeights {
    pub fn load_meta(st: &SafeTensors, idx: usize) -> Result<Self, String> {
        let p = format!("blocks.{idx}");
        let get = |name: &str, want: usize| -> Result<Vec<u16>, String> {
            let v = st.read_bf16_bits(&format!("{p}.{name}"))?;
            check_len(name, v.len(), want)?;
            Ok(v)
        };
        let (adaln_w, adaln_b) = (
            st.read_f16_as_f32(&format!("{p}.adaln_proj.linear.weight"))?,
            st.read_bf16_as_f32(&format!("{p}.adaln_proj.linear.bias"))?,
        );
        check_len("adaln_w", adaln_w.len(), ADALN_OUT * ADALN_DIM)?;
        check_len("adaln_b", adaln_b.len(), ADALN_OUT)?;
        Ok(Self {
            norm1: get("norm1.weight", HIDDEN)?,
            norm2: get("norm2.weight", HIDDEN)?,
            q_norm: get("attn.q_norm.weight", HEAD_DIM)?,
            k_norm: get("attn.k_norm.weight", HEAD_DIM)?,
            adaln_w,
            adaln_b,
        })
    }
}
/// Model-level small weights outside the 50 blocks. The large projections
/// (condition_proj, video_patch_proj, token_refiner) are streamed directly
/// into pinned buffers by `DitRunner::load`.
pub struct ModelMeta {
    pub adaln_t_table: Vec<f32>,
    pub rope_inv_freq: Vec<f32>,
    pub condition_proj_b: Vec<f32>,
    pub video_patch_proj_b: Vec<f32>,
    pub final_adaln_w: Vec<f32>,
    pub final_adaln_b: Vec<f32>,
}
impl ModelMeta {
    pub fn load(st: &SafeTensors) -> Result<Self, String> {
        let get = |name: &str, want: usize, f: fn(&SafeTensors, &str) -> Result<Vec<f32>, String>| -> Result<Vec<f32>, String> {
            let v = f(st, name)?;
            check_len(name, v.len(), want)?;
            Ok(v)
        };
        Ok(Self {
            adaln_t_table: get("adaln_t_table", ADALN_TABLE_ROWS * ADALN_DIM, |s, n| s.read_f32(n))?,
            rope_inv_freq: get("rope.inv_freq", 16, |s, n| s.read_f32(n))?,
            condition_proj_b: get("condition_proj.bias", HIDDEN, |s, n| s.read_bf16_as_f32(n))?,
            video_patch_proj_b: get("video_patch_proj.bias", HIDDEN, |s, n| s.read_f32(n))?,
            final_adaln_w: get("final_layer.adaln_proj.linear.weight", FINAL_ADALN_OUT * ADALN_DIM, |s, n| s.read_f16_as_f32(n))?,
            final_adaln_b: get("final_layer.adaln_proj.linear.bias", FINAL_ADALN_OUT, |s, n| s.read_bf16_as_f32(n))?,
        })
    }
    /// Curve lookup: `position = clamp(t, 0, 1) * (rows - 1)`, linear interp.
    pub fn time_embedding(&self, t: f32) -> [f32; ADALN_DIM] {
        let grid = ADALN_TABLE_ROWS;
        let pos = t.clamp(0.0, 1.0) * (grid - 1) as f32;
        let lower = (pos.floor() as usize).min(grid - 2);
        let frac = pos - lower as f32;
        let mut out = [0f32; ADALN_DIM];
        for d in 0..ADALN_DIM {
            let lo = self.adaln_t_table[lower * ADALN_DIM + d];
            out[d] = lo + frac * (self.adaln_t_table[(lower + 1) * ADALN_DIM + d] - lo); }
        out
    }
}
/// PDD fused output heads from the stub `pdd_fused_heads.safetensors`.
pub struct PddHeads {
    /// [steps, 96, 5376] f32.
    pub weight: Vec<f32>,
    /// [steps, 96] f32.
    pub bias: Vec<f32>,
    pub steps: usize,
}
impl PddHeads {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let st = SafeTensors::open(path)?;
        let info = st.info("video_out.weight")?;
        if info.dtype != "F32" || info.shape.len() != 3 || info.shape[1] != PATCH_DIM || info.shape[2] != HIDDEN || info.shape[0] == 0 {
            return Err(format!("video_out.weight: expected F32 [steps>0, {PATCH_DIM}, {HIDDEN}], got {} {:?}", info.dtype, info.shape)); }
        let steps = info.shape[0];
        let (weight, bias) = (st.read_f32("video_out.weight")?, st.read_f32("video_out.bias")?);
        check_len("video_out.bias", bias.len(), steps * PATCH_DIM)?;
        Ok(Self { weight, bias, steps })
    }
}
