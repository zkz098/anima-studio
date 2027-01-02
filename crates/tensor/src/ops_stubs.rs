use crate::error::{Error, Result};
use crate::tensor::Tensor;

fn no_cuda() -> Error {
    Error::Unsupported("anima-tensor compiled without `cuda` feature".to_string())
}

impl Tensor {
    pub fn cat(_tensors: &[&Tensor], _dim: usize) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn index_select(&self, _ids: &Tensor, _dim: usize) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn broadcast_add(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn broadcast_sub(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn broadcast_mul(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn broadcast_div(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn add(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn sub(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn mul(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn div(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn affine(&self, _scale: f32, _bias: f32) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn silu(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn sigmoid(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn gelu(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn tanh(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn relu(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn exp(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn sqrt(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn abs(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn neg(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn clamp(&self, _min_v: f32, _max_v: f32) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn softmax_last_dim(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn sum_last_dim(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn mean_last_dim(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn max_last_dim(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn min_last_dim(&self) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn matmul(&self, _rhs: &Tensor) -> Result<Tensor> {
        Err(no_cuda())
    }
    pub fn linear(&self, _weight: &Tensor, _bias: Option<&Tensor>) -> Result<Tensor> {
        Err(no_cuda())
    }
}
