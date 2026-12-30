//! Checkpoint byte accounting for the official INT4 W4A16 checkpoint.
//!
//! Only the routed MoE expert matrices are INT4; every other text linear and
//! the whole vision tower stay BF16. `active_decode_bytes` gives the per-token
//! weight read for bs=1 decode (top-8 experts per layer plus all dense
//! weights), which is the bandwidth floor the MiniCPM backend targets.
use crate::config::MINICPM_V47_35B_A3B_TEXT;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Category {
    ExpertsPayload,
    ExpertsAux,
    Gdn,
    FullAttention,
    SharedExpertRouter,
    Norms,
    LmHead,
    EmbedTokens,
    Vision,
    Merger,
    Mtp,
    Other,
}

pub fn classify_tensor(name: &str) -> Category {
    if name.starts_with("model.visual") || name.starts_with("visual") || name.contains("vision_tower") {
        return Category::Vision;
    }
    if name.starts_with("model.resampler") || name.contains("merger") {
        return Category::Merger;
    }
    if name == "lm_head.weight" {
        return Category::LmHead;
    }
    if name.contains("embed_tokens") {
        return Category::EmbedTokens;
    }
    if name.contains("mtp") {
        return Category::Mtp;
    }
    if name.contains(".mlp.experts.") {
        if name.contains(".weight_scale") || name.contains(".weight_shape") || name.contains(".input_scale") {
            return Category::ExpertsAux;
        }
        return Category::ExpertsPayload;
    }
    if name.contains(".mlp.shared_expert") || name.contains(".mlp.gate.") {
        return Category::SharedExpertRouter;
    }
    if name.contains(".self_attn.") {
        return Category::FullAttention;
    }
    if name.contains(".linear_attn.") {
        return Category::Gdn;
    }
    if name.contains("layernorm") || name.contains(".norm") {
        return Category::Norms;
    }
    Category::Other
}

#[derive(Debug, Default, Clone)]
pub struct WeightAccount {
    pub by_category: BTreeMap<Category, u64>,
}

impl WeightAccount {
    pub fn add(&mut self, name: &str, bytes: u64) {
        *self.by_category.entry(classify_tensor(name)).or_default() += bytes;
    }

    pub fn category_bytes(&self, c: Category) -> u64 {
        *self.by_category.get(&c).unwrap_or(&0)
    }

    /// Bytes read per generated token for bs=1 decode at the checkpoint's
    /// native precision (top-k routed experts INT4 + all BF16 dense weights +
    /// lm_head + one embedding row).
    pub fn active_decode_bytes(&self) -> u64 {
        let cfg = MINICPM_V47_35B_A3B_TEXT;
        let experts_total = self.category_bytes(Category::ExpertsPayload) + self.category_bytes(Category::ExpertsAux);
        let experts_active = experts_total * cfg.top_k_experts as u64 / cfg.num_experts as u64;
        let dense = self.category_bytes(Category::Gdn)
            + self.category_bytes(Category::FullAttention)
            + self.category_bytes(Category::SharedExpertRouter)
            + self.category_bytes(Category::Norms)
            + self.category_bytes(Category::LmHead);
        let embed_row = (cfg.hidden_size * 2) as u64;
        experts_active + dense + embed_row
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_matches_checkpoint_names() {
        assert_eq!(classify_tensor("model.language_model.layers.0.mlp.experts.7.gate_proj.weight_packed"),
                   Category::ExpertsPayload);
        assert_eq!(classify_tensor("model.language_model.layers.0.mlp.experts.7.gate_proj.weight_scale"),
                   Category::ExpertsAux);
        assert_eq!(classify_tensor("model.language_model.layers.0.mlp.experts.7.gate_proj.weight_shape"),
                   Category::ExpertsAux);
        assert_eq!(classify_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
                   Category::Gdn);
        assert_eq!(classify_tensor("model.language_model.layers.3.self_attn.q_proj.weight"),
                   Category::FullAttention);
        assert_eq!(classify_tensor("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"),
                   Category::SharedExpertRouter);
        assert_eq!(classify_tensor("model.language_model.layers.0.mlp.gate.weight"),
                   Category::SharedExpertRouter);
        assert_eq!(classify_tensor("lm_head.weight"), Category::LmHead);
        assert_eq!(classify_tensor("model.vision_tower.embeddings.patch_embedding.weight"), Category::Vision);
        assert_eq!(classify_tensor("model.resampler.pos_embed"), Category::Merger);
    }

    #[test]
    fn active_decode_bytes_scales_experts_by_topk() {
        let mut acc = WeightAccount::default();
        // experts: 16 GB payload total -> top-8/256 = 0.5 GB active
        acc.add("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed", 16_000_000_000);
        acc.add("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 2_000_000_000);
        acc.add("lm_head.weight", 1_000_000_000);
        let active = acc.active_decode_bytes();
        assert_eq!(active, 16_000_000_000 * 8 / 256 + 2_000_000_000 + 1_000_000_000 + 2048 * 2);
    }
}
