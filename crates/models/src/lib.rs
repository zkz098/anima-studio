pub mod anima;
pub mod common;
pub mod flux3;
pub mod moss;
pub mod zimage;

pub use anima_cuda_ops::{
    clear_nvfp4_delayed_amax_cache, cuda_mem_info, cuda_mempool_set_threshold, cuda_mempool_trim,
    cudnn_available, release_cuda_scratch,
};

/// Release global transient GPU scratchpads (cuBLASLt, SageAttention, cuDNN workspace)
/// and cached MOSS RoPE tensors so VRAM is returned to the driver on model offload/unload.
pub fn release_gpu_scratch() {
    anima_cuda_ops::release_cuda_scratch();
    moss::clear_moss_rope_cache();
}
