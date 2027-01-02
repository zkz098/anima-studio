#[cfg(feature = "cuda")]
pub(super) const NORM_EPS: f64 = 1e-5;

#[derive(Debug, Clone)]
pub struct ZImageConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_hidden_dim: usize,
    pub cap_feat_dim: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub pad_tokens_multiple: Option<usize>,
}

impl Default for ZImageConfig {
    fn default() -> Self {
        Self {
            dim: 3840,
            n_layers: 30,
            n_refiner_layers: 2,
            n_heads: 30,
            n_kv_heads: 30,
            ffn_hidden_dim: 10240,
            cap_feat_dim: 2560,
            in_channels: 16,
            patch_size: 2,
            pad_tokens_multiple: Some(32),
        }
    }
}

impl ZImageConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }
}
