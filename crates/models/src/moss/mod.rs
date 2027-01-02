pub mod dit;
#[cfg(feature = "cuda")]
pub mod native_block;
#[cfg(feature = "cuda")]
pub mod native_dit;
#[cfg(feature = "cuda")]
mod native_qwen35_attn;
#[cfg(feature = "cuda")]
pub mod native_te;
#[cfg(feature = "cuda")]
pub mod native_vae;
pub mod text_encoder;

pub use dit::*;
#[cfg(feature = "cuda")]
pub use native_te::NativeQwen35TextEncoder;
#[cfg(feature = "cuda")]
pub use native_vae::NativeFlux2VaeDecoder;
pub use text_encoder::*;

/// Placeholder hook retained for API compatibility with `release_gpu_scratch`.
pub fn clear_moss_rope_cache() {}
