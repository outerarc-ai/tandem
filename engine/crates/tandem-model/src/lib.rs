pub mod block;
pub mod dit;
pub mod dit_weights;
pub mod dual;
pub mod linear;
pub mod ops;
pub mod qwen3vl;
pub mod vae;
pub mod vae_gpu;
/// DiT architecture constants (MiniMaxH3DiTArchConfig).
#[derive(Debug, Clone, Copy)]
pub struct DitConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub ffn_hidden_size: usize,
    pub text_dim: usize,
    pub latents_dim: usize,
}
pub const H3_IMAGE_DIT: DitConfig = DitConfig {
    num_layers: 50,
    hidden_size: 5376,
    num_attention_heads: 56,
    attention_head_dim: 128,
    ffn_hidden_size: 14336,
    text_dim: 5120,
    latents_dim: 24,
};
/// Sequence length M for a square image at the given side length: the H3 VAE
/// downsamples by 16 and the DiT patch is (1, 2, 2), so 2048² gives 64² = 4096
/// latent tokens (callers add text tokens and pad to 64).
pub fn dit_image_rows(side: usize) -> usize {
    let latent = side / 16;
    (latent / 2) * (latent / 2)
}
