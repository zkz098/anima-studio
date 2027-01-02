#[cfg(feature = "candle-interop")]
pub mod candle_interop;
#[cfg(feature = "cuda")]
pub mod cuda_rt;
pub mod device;
pub mod dtype;
pub mod error;
pub mod nn;
pub mod ops;
pub mod ops_linalg;
#[cfg(not(feature = "cuda"))]
mod ops_stubs;
pub mod shape;
pub mod storage;
pub mod tensor;
pub mod weights;

#[cfg(feature = "candle-interop")]
pub use crate::candle_interop::{from_candle_dtype, to_candle_dtype};
#[cfg(feature = "cuda")]
pub use crate::cuda_rt::{CudaBuffer, CudaContext, CudaEvent, PinnedHostBuffer};
pub use crate::device::Device;
pub use crate::dtype::{DType, PodElement};
pub use crate::error::{Error, Result};
pub use crate::shape::{Layout, Shape, contiguous_strides};
pub use crate::storage::{CpuBuffer, Storage};
pub use crate::tensor::Tensor;
pub use crate::weights::{VarPrefix, WeightStore, from_safetensors_dtype};
