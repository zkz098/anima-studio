#[cfg(feature = "cuda")]
pub mod native_adapter;
#[cfg(feature = "cuda")]
pub mod native_block;
#[cfg(feature = "cuda")]
pub mod native_dit;

use anima_weights::AnimaModelMeta;

/// Configuration for the Anima `LLMAdapter` bridging Qwen3-0.6B embeddings to the DiT.
#[derive(Debug, Clone)]
pub struct LLMAdapterConfig {
    pub vocab_size: usize,
    pub source_dim: usize,
    pub target_dim: usize,
    pub model_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub use_self_attn: bool,
    pub pad_to_len: usize,
}

impl Default for LLMAdapterConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32128,
            source_dim: 1024,
            target_dim: 1024,
            model_dim: 1024,
            num_layers: 6,
            num_heads: 16,
            mlp_ratio: 4.0,
            use_self_attn: true,
            pad_to_len: 512,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnimaConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_spatial: usize,
    pub patch_temporal: usize,
    pub concat_padding_mask: bool,
    pub model_channels: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub crossattn_emb_channels: usize,
    pub adaln_lora_dim: usize,
    pub rope_h_extrapolation_ratio: f64,
    pub rope_w_extrapolation_ratio: f64,
    pub rope_t_extrapolation_ratio: f64,
    pub rope_enable_fps_modulation: bool,
    pub adapter: LLMAdapterConfig,
}

impl Default for AnimaConfig {
    fn default() -> Self {
        Self {
            in_channels: 16,
            out_channels: 16,
            patch_spatial: 2,
            patch_temporal: 1,
            concat_padding_mask: true,
            model_channels: 2048,
            num_blocks: 28,
            num_heads: 16,
            mlp_ratio: 4.0,
            crossattn_emb_channels: 1024,
            adaln_lora_dim: 256,
            rope_h_extrapolation_ratio: 4.0,
            rope_w_extrapolation_ratio: 4.0,
            rope_t_extrapolation_ratio: 1.0,
            rope_enable_fps_modulation: true,
            adapter: LLMAdapterConfig::default(),
        }
    }
}

impl AnimaConfig {
    /// Construct an `AnimaConfig` directly from inspected safetensors metadata
    /// (supports both 28-block 2B and 40-block 2.9B Anima checkpoints).
    pub fn from_anima_meta(meta: &AnimaModelMeta) -> Self {
        Self {
            in_channels: meta.in_channels,
            out_channels: meta.out_channels,
            model_channels: meta.model_channels,
            num_blocks: meta.num_blocks,
            num_heads: meta.num_heads,
            ..Self::default()
        }
    }
}
