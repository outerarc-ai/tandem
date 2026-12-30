//! MiniCPM-V 4.7 35B-A3B architecture constants (from the released config.json).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    GatedDeltaNet,
    FullAttention,
}

#[derive(Debug, Clone, Copy)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    /// Every 4th layer (indices 3, 7, ..., 39) is full attention; the rest are Gated DeltaNet.
    pub full_attention_period: usize,
    pub full_attention_offset: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub attention_output_gate: bool,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub mrope_section: [usize; 3],
    // Gated DeltaNet
    pub gdn_key_heads: usize,
    pub gdn_value_heads: usize,
    pub gdn_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub gdn_conv_dim: usize,
    // MoE
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub rms_norm_eps: f32,
}

pub const MINICPM_V47_35B_A3B_TEXT: TextConfig = TextConfig {
    hidden_size: 2048,
    num_layers: 40,
    vocab_size: 248144,
    full_attention_period: 4,
    full_attention_offset: 3,
    num_attention_heads: 16,
    num_kv_heads: 2,
    head_dim: 256,
    attention_output_gate: true,
    partial_rotary_factor: 0.25,
    rope_theta: 1e7,
    mrope_section: [11, 11, 10],
    gdn_key_heads: 16,
    gdn_value_heads: 32,
    gdn_head_dim: 128,
    gdn_conv_kernel: 4,
    gdn_conv_dim: 8192,
    num_experts: 256,
    top_k_experts: 8,
    moe_intermediate_size: 512,
    shared_expert_intermediate_size: 512,
    rms_norm_eps: 1e-6,
};

#[derive(Debug, Clone, Copy)]
pub struct VisionConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub downsample_mode: &'static str,
    pub max_tiles: usize,
}

pub const MINICPM_V47_VISION: VisionConfig = VisionConfig {
    num_layers: 27,
    hidden_size: 1152,
    num_heads: 16,
    intermediate_size: 4304,
    image_size: 980,
    patch_size: 14,
    downsample_mode: "16x",
    max_tiles: 9,
};

impl TextConfig {
    pub fn layer_kind(&self, layer: usize) -> Option<LayerKind> {
        if layer >= self.num_layers {
            return None;
        }
        if layer % self.full_attention_period == self.full_attention_offset {
            Some(LayerKind::FullAttention)
        } else {
            Some(LayerKind::GatedDeltaNet)
        }
    }

    /// Forward-projection output width for a full-attention layer, including the
    /// output gate (q is projected to 2x heads when `attention_output_gate` is set).
    pub fn full_attention_qkv_out(&self) -> usize {
        let q = self.num_attention_heads * self.head_dim * if self.attention_output_gate { 2 } else { 1 };
        let k = self.num_kv_heads * self.head_dim;
        let v = self.num_kv_heads * self.head_dim;
        q + k + v
    }

    /// GDN `in_proj_qkv` output width: q and k each `key_heads * head_dim`
    /// plus v `value_heads * head_dim` (2*2048 + 4096 = 8192).
    pub fn gdn_in_proj_qkv_out(&self) -> usize {
        (2 * self.gdn_key_heads + self.gdn_value_heads) * self.gdn_head_dim
    }

    pub fn gdn_in_proj_z_out(&self) -> usize {
        self.gdn_value_heads * self.gdn_head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_kinds_match_every_fourth_pattern() {
        let c = MINICPM_V47_35B_A3B_TEXT;
        let full: Vec<usize> = (0..c.num_layers)
            .filter(|&i| c.layer_kind(i) == Some(LayerKind::FullAttention))
            .collect();
        assert_eq!(full, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        assert_eq!(full.len(), 10);
        assert_eq!(c.layer_kind(c.num_layers), None);
    }

    #[test]
    fn projection_widths_match_checkpoint_tensors() {
        let c = MINICPM_V47_35B_A3B_TEXT;
        // q_proj 8192x2048 + k_proj 512x2048 + v_proj 512x2048 = 9216x2048
        assert_eq!(c.full_attention_qkv_out(), 9216);
        // in_proj_qkv 8192x2048 = (16 key heads + 2*32 value heads) * 128
        assert_eq!(c.gdn_in_proj_qkv_out(), 8192);
        // in_proj_z 4096x2048 = 32 value heads * 128
        assert_eq!(c.gdn_in_proj_z_out(), 4096);
    }
}
