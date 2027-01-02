/// Compatibility aliases preserving `anima_core::native::*` after unifying the
/// core traits and value types directly onto `anima-tensor`.
pub use crate::traits::{
    AutoEncoder as NativeAutoEncoder, ConditioningEntry as NativeConditioningEntry,
    DenoiserModel as NativeDenoiserModel, Offloadable as NativeOffloadable,
    TextEncoder as NativeTextEncoder,
};
pub use crate::types::{LatentTensor as NativeLatentTensor, Value as NativeValue};
