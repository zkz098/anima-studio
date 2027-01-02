pub mod embed;
pub mod linear;
pub mod lora;
pub mod lpips;
pub mod metrics;
pub mod quant_loader;
pub mod quantize_gpu;
pub mod qwen3;
pub mod sampler;
pub mod upscale;
pub mod upscale_plksr;
pub mod upscale_span;
pub mod upscale_swinir;
pub mod vae;
pub mod vae_nhwc;

use std::sync::{Arc, OnceLock};

use anima_tensor::{CudaContext, Device, Tensor};
use anyhow::{Result, anyhow};

pub use self::embed::{native_embed_nd_rope, native_timestep_embedding};
pub use self::linear::NativeLinearLayer;
pub use self::lora::{NativeLoraAdapterEntry, NativeLoraBypass};
pub use self::lpips::NativeLpipsAlexNet;
pub use self::metrics::{
    native_compute_mae, native_compute_mse, native_compute_psnr, native_compute_ssim,
    native_evaluate_rgb_u8, native_rgb_u8_to_nchw_f32,
};
pub use self::quant_loader::{NativeCheckpoint, load_native_checkpoint};
pub use self::quantize_gpu::{
    native_decompose_svd_alternating_nvfp4_gpu, native_quantize_mxfp8_f32_gpu,
    native_quantize_nvfp4_f32_gpu,
};
pub use self::qwen3::{
    NativeQwen3Attn, NativeQwen3Backbone, NativeQwen3Block, NativeQwen3TextEncoder,
};
pub use self::sampler::{
    NativeMaskedBlend, NativeSamplerKind, NativeSamplerOptions, native_cfg_blend,
    native_integrate_flow_matching, native_seeded_latent, prepare_native_flow_init,
};
pub use self::upscale::{
    NativeRrdbNet, NativeSrvggNet, NativeUpscaler, native_leaky_relu, native_pixel_shuffle_nhwc,
    native_prelu_nhwc, native_upsample_nearest_nhwc,
};
pub use self::upscale_plksr::NativePlksrNet;
pub use self::upscale_span::NativeSpanNet;
pub use self::upscale_swinir::NativeSwinIrNet;
pub use self::vae::{
    NativeFlux1VaeDecoder, NativeVaeAttnBlock, NativeVaeMidBlock, NativeVaeResnetBlock,
    NativeVaeUpStage,
};
pub use self::vae_nhwc::{NativeVaeConv2d, NativeVaeGroupNorm};

static DEFAULT_CUDA_CTX: OnceLock<Arc<CudaContext>> = OnceLock::new();

/// Returns the process-wide shared `anima_tensor::CudaContext` on CUDA device 0.
pub fn default_cuda_ctx() -> Result<Arc<CudaContext>> {
    if let Some(ctx) = DEFAULT_CUDA_CTX.get() {
        return Ok(Arc::clone(ctx));
    }
    let ctx =
        CudaContext::new(0).map_err(|e| anyhow!("failed to init default CudaContext: {e}"))?;
    let _ = DEFAULT_CUDA_CTX.set(Arc::clone(&ctx));
    Ok(DEFAULT_CUDA_CTX.get().map(Arc::clone).unwrap_or(ctx))
}

/// Returns the process-wide shared `anima_tensor::Device::Cuda(0)`.
pub fn default_cuda_device() -> Result<Device> {
    Ok(Device::from_cuda_context(default_cuda_ctx()?))
}

/// Import a Candle tensor (CPU or CUDA) into `anima_tensor::Tensor`.
/// On CUDA this is zero-copy with GPU-side event ordering.
pub fn import_candle_tensor(t: &candle_core::Tensor, ctx: &Arc<CudaContext>) -> Result<Tensor> {
    let opt_ctx = if t.device().is_cuda() {
        Some(ctx)
    } else {
        None
    };
    Tensor::from_candle(t, opt_ctx).map_err(|e| anyhow!("Tensor::from_candle failed: {e}"))
}
