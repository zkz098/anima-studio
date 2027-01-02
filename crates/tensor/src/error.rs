use std::fmt;

use crate::dtype::DType;

#[derive(Debug, Clone)]
pub enum Error {
    Cuda {
        op: &'static str,
        code: i32,
        msg: String,
    },
    ShapeMismatch(String),
    DTypeMismatch {
        expected: DType,
        actual: DType,
    },
    DeviceMismatch(String),
    InvalidArg(String),
    Unsupported(String),
    Interop(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cuda { op, code, msg } => write!(f, "CUDA error in {op} ({code}): {msg}"),
            Error::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Error::DTypeMismatch { expected, actual } => {
                write!(
                    f,
                    "dtype mismatch: expected {}, got {}",
                    expected.name(),
                    actual.name()
                )
            }
            Error::DeviceMismatch(msg) => write!(f, "device mismatch: {msg}"),
            Error::InvalidArg(msg) => write!(f, "invalid argument: {msg}"),
            Error::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Error::Interop(msg) => write!(f, "interop error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
