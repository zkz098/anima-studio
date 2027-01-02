use std::sync::atomic::{AtomicU8, Ordering};

use anima_tensor::Result;

/// Selectable BF16 attention backend controlled via `ANIMA_ATTN=sage|fa2|cutile|wmma|sdpa`
/// (or legacy `ANIMA_DISABLE_FLASH_ATTN=1` -> `Sdpa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnBackend {
    Sage,
    Fa2,
    CutileAot,
    Wmma,
    Sdpa,
}

static ATTN_BACKEND_OVERRIDE: AtomicU8 = AtomicU8::new(0);

pub fn set_attn_backend_override(backend: Option<AttnBackend>) {
    let code = match backend {
        None => 0,
        Some(AttnBackend::Sage) => 1,
        Some(AttnBackend::Fa2) => 2,
        Some(AttnBackend::CutileAot) => 3,
        Some(AttnBackend::Wmma) => 4,
        Some(AttnBackend::Sdpa) => 5,
    };
    ATTN_BACKEND_OVERRIDE.store(code, Ordering::Relaxed);
}

pub fn attn_backend_override() -> Option<AttnBackend> {
    match ATTN_BACKEND_OVERRIDE.load(Ordering::Relaxed) {
        1 => Some(AttnBackend::Sage),
        2 => Some(AttnBackend::Fa2),
        3 => Some(AttnBackend::CutileAot),
        4 => Some(AttnBackend::Wmma),
        5 => Some(AttnBackend::Sdpa),
        _ => None,
    }
}

pub fn selected_attn_backend() -> AttnBackend {
    if let Some(backend) = attn_backend_override() {
        return backend;
    }
    if std::env::var_os("ANIMA_DISABLE_FLASH_ATTN").is_some() {
        return AttnBackend::Sdpa;
    }
    match std::env::var("ANIMA_ATTN")
        .unwrap_or_else(|_| "sage".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "sage" | "sage2" | "sage2pp" | "sageattn" => AttnBackend::Sage,
        "fa2" | "flash" | "flash2" => AttnBackend::Fa2,
        "cutile" | "cutile_aot" | "cutile-aot" => AttnBackend::CutileAot,
        "wmma" => AttnBackend::Wmma,
        "sdpa" | "cublas" | "off" => AttnBackend::Sdpa,
        _ => AttnBackend::Sage,
    }
}

pub fn cuda_available() -> bool {
    cfg!(feature = "cuda")
}

pub fn cudnn_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        // SAFETY: Queries whether cuDNN runtime support is linked and initialized.
        unsafe { crate::cuda_impl::ffi::anima_cudnn_available() != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

pub fn cuda_mem_info() -> Result<(usize, usize)> {
    #[cfg(feature = "cuda")]
    {
        let mut free: usize = 0;
        let mut total: usize = 0;
        // SAFETY: `free` and `total` are valid writable stack pointers for CUDA memory query output.
        let rc = unsafe { crate::cuda_impl::ffi::anima_cuda_mem_info(&mut free, &mut total) };
        if rc != 0 {
            return Err(anima_tensor::Error::Cuda {
                op: "anima_cuda_mem_info",
                code: rc,
                msg: format!("anima_cuda_mem_info failed with error code {rc}"),
            });
        }
        Ok((free, total))
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok((0, 0))
    }
}

pub fn cuda_mempool_set_threshold(threshold: u64) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        // SAFETY: Calls CUDA mempool runtime configuration on the active device context.
        let rc = unsafe { crate::cuda_impl::ffi::anima_cuda_mempool_set_threshold(threshold) };
        if rc != 0 {
            return Err(anima_tensor::Error::Cuda {
                op: "anima_cuda_mempool_set_threshold",
                code: rc,
                msg: format!("anima_cuda_mempool_set_threshold failed with error code {rc}"),
            });
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = threshold;
        Ok(())
    }
}

pub fn cuda_mempool_trim(min_bytes_to_keep: usize) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        // SAFETY: Calls CUDA mempool runtime configuration on the active device context.
        let rc = unsafe { crate::cuda_impl::ffi::anima_cuda_mempool_trim(min_bytes_to_keep) };
        if rc != 0 {
            return Err(anima_tensor::Error::Cuda {
                op: "anima_cuda_mempool_trim",
                code: rc,
                msg: format!("anima_cuda_mempool_trim failed with error code {rc}"),
            });
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = min_bytes_to_keep;
        Ok(())
    }
}

pub fn clear_nvfp4_delayed_amax_cache() {
    #[cfg(feature = "cuda")]
    crate::cuda_impl::ffi::clear_nvfp4_delayed_amax_cache();
}

pub fn release_cuda_scratch() {
    #[cfg(feature = "cuda")]
    crate::cuda_impl::ffi::release_cuda_scratch();
}

pub fn madvise_willneed(bytes: &[u8]) {
    #[cfg(feature = "cuda")]
    if !bytes.is_empty() {
        // SAFETY: `bytes.as_ptr()` is valid for `bytes.len()` bytes for the duration of the advisory hint.
        unsafe {
            let _ = crate::cuda_impl::ffi::anima_madvise_willneed(
                bytes.as_ptr() as *const std::ffi::c_void,
                bytes.len(),
            );
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = bytes;
    }
}
