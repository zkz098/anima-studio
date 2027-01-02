#[cfg(feature = "cuda")]
mod cuda_impl;
#[cfg(feature = "cuda")]
pub mod native;
#[cfg(not(feature = "cuda"))]
pub mod native_stubs;
#[cfg(not(feature = "cuda"))]
pub use self::native_stubs as native;
pub mod runtime_api;

pub use self::runtime_api::*;
