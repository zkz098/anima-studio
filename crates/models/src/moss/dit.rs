use anima_weights::MossModelMeta;

#[derive(Debug, Clone)]
pub struct MossImageConfig {
    pub dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub text_dim: usize,
    pub latent_channels: usize,
    pub fused_qkv: bool,
}

impl MossImageConfig {
    pub fn from_moss_meta(meta: &MossModelMeta) -> Self {
        Self {
            dim: meta.dim,
            ffn_dim: meta.ffn_dim,
            num_heads: meta.num_heads,
            num_layers: meta.num_layers,
            text_dim: meta.text_dim,
            latent_channels: meta.latent_channels,
            fused_qkv: meta.fused_qkv,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.num_heads
    }
}
