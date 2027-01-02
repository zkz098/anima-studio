#[cfg(feature = "cuda")]
pub mod native_vae;

#[cfg(feature = "cuda")]
pub use native_vae::NativeWan21VaeDecoder;
