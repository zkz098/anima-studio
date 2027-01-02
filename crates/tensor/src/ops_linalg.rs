#[cfg(feature = "cuda")]
use std::ffi::c_void;

use crate::device::Device;
#[cfg(feature = "cuda")]
use crate::dtype::DType;
use crate::error::{Error, Result};
#[cfg(feature = "cuda")]
use crate::ops::{alloc_cuda_uninit, check_op};
use crate::ops_cpu;
use crate::ops_cpu_nn;
#[cfg(feature = "cuda")]
use crate::shape::Shape;
use crate::tensor::Tensor;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn anima_op_softmax_last_dim_bf16(
        x: *const c_void,
        out: *mut c_void,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_softmax_last_dim_f32(
        x: *const c_void,
        out: *mut c_void,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_reduce_last_dim_bf16(
        x: *const c_void,
        out: *mut c_void,
        opcode: i32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_reduce_last_dim_f32(
        x: *const c_void,
        out: *mut c_void,
        opcode: i32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn anima_op_gemm_bf16(
        a: *const c_void,
        b: *const c_void,
        bias_or_null: *const c_void,
        c: *mut c_void,
        batch: i32,
        m: i32,
        n: i32,
        k: i32,
        trans_b: i32,
        stride_a: i64,
        stride_b: i64,
        stride_c: i64,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn anima_op_gemm_f32(
        a: *const c_void,
        b: *const c_void,
        bias_or_null: *const c_void,
        c: *mut c_void,
        batch: i32,
        m: i32,
        n: i32,
        k: i32,
        trans_b: i32,
        stride_a: i64,
        stride_b: i64,
        stride_c: i64,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn anima_op_rmsnorm_bf16(
        x: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        rows: i32,
        d: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn anima_op_rmsnorm_f32(
        x: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        rows: i32,
        d: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn anima_op_layernorm_bf16(
        x: *const c_void,
        weight_or_null: *const c_void,
        bias_or_null: *const c_void,
        out: *mut c_void,
        rows: i32,
        d: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn anima_op_layernorm_f32(
        x: *const c_void,
        weight_or_null: *const c_void,
        bias_or_null: *const c_void,
        out: *mut c_void,
        rows: i32,
        d: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn anima_op_groupnorm_nchw_bf16(
        x: *const c_void,
        weight_or_null: *const c_void,
        bias_or_null: *const c_void,
        out: *mut c_void,
        b: i32,
        c: i32,
        hw: i32,
        groups: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub(crate) fn anima_op_groupnorm_nchw_f32(
        x: *const c_void,
        weight_or_null: *const c_void,
        bias_or_null: *const c_void,
        out: *mut c_void,
        b: i32,
        c: i32,
        hw: i32,
        groups: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
}

impl Tensor {
    pub fn softmax_last_dim(&self) -> Result<Tensor> {
        let x = self.contiguous()?;
        if x.rank() == 0 {
            return Err(Error::ShapeMismatch(
                "softmax_last_dim expects rank >= 1".to_string(),
            ));
        }
        let cols = x.dims()[x.rank() - 1];
        let rows = x.elem_count() / cols.max(1);
        match x.device() {
            Device::Cpu => ops_cpu::softmax_last_dim_cpu(&x, rows, cols),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let out = alloc_cuda_uninit(&ctx, x.shape().clone(), x.dtype)?;
                // SAFETY: `x` and `out` are contiguous CUDA tensors of matching shape/dtype.
                let rc = unsafe {
                    match x.dtype {
                        DType::BF16 => anima_op_softmax_last_dim_bf16(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            rows as i32,
                            cols as i32,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_softmax_last_dim_f32(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            rows as i32,
                            cols as i32,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "softmax unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_softmax_last_dim", rc)?;
                Ok(out)
            }
        }
    }

    fn reduce_last_dim(&self, opcode: i32) -> Result<Tensor> {
        let x = self.contiguous()?;
        if x.rank() == 0 {
            return Err(Error::ShapeMismatch(
                "reduce_last_dim expects rank >= 1".to_string(),
            ));
        }
        let cols = x.dims()[x.rank() - 1];
        let rows = x.elem_count() / cols.max(1);
        let out_dims = if x.rank() == 1 {
            vec![1usize]
        } else {
            x.dims()[..x.rank() - 1].to_vec()
        };
        match x.device() {
            Device::Cpu => ops_cpu::reduce_last_dim_cpu(&x, &out_dims, rows, cols, opcode),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let out = alloc_cuda_uninit(&ctx, Shape::from_dims(&out_dims), x.dtype)?;
                // SAFETY: `x` and `out` are contiguous CUDA tensors with validated row/col counts.
                let rc = unsafe {
                    match x.dtype {
                        DType::BF16 => anima_op_reduce_last_dim_bf16(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            opcode,
                            rows as i32,
                            cols as i32,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_reduce_last_dim_f32(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            opcode,
                            rows as i32,
                            cols as i32,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "reduce unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_reduce_last_dim", rc)?;
                Ok(out)
            }
        }
    }

    pub fn sum_last_dim(&self) -> Result<Tensor> {
        self.reduce_last_dim(0)
    }
    pub fn mean_last_dim(&self) -> Result<Tensor> {
        self.reduce_last_dim(1)
    }
    pub fn max_last_dim(&self) -> Result<Tensor> {
        self.reduce_last_dim(2)
    }
    pub fn min_last_dim(&self) -> Result<Tensor> {
        self.reduce_last_dim(3)
    }

    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        if self.dtype != rhs.dtype {
            return Err(Error::DTypeMismatch {
                expected: self.dtype,
                actual: rhs.dtype,
            });
        }
        if !self.device().same_device(&rhs.device()) {
            return Err(Error::DeviceMismatch(format!(
                "matmul device mismatch: {:?} vs {:?}",
                self.device(),
                rhs.device()
            )));
        }
        let a = self.contiguous()?;
        let b = rhs.contiguous()?;
        let r_a = a.rank();
        let r_b = b.rank();
        if r_a < 2 || r_b < 2 {
            return Err(Error::ShapeMismatch(format!(
                "matmul expects rank >= 2, got {:?} and {:?}",
                a.dims(),
                b.dims()
            )));
        }
        let m = a.dims()[r_a - 2];
        let k = a.dims()[r_a - 1];
        let kb = b.dims()[r_b - 2];
        let n = b.dims()[r_b - 1];
        if k != kb {
            return Err(Error::ShapeMismatch(format!(
                "matmul K mismatch: {:?} @ {:?}",
                a.dims(),
                b.dims()
            )));
        }
        let batch_a: usize = a.dims()[..r_a - 2].iter().product();
        let batch_b: usize = b.dims()[..r_b - 2].iter().product();
        if batch_a != batch_b && batch_b != 1 {
            return Err(Error::ShapeMismatch(format!(
                "matmul batch mismatch: {:?} @ {:?}",
                a.dims(),
                b.dims()
            )));
        }
        let mut out_dims = a.dims()[..r_a - 2].to_vec();
        out_dims.push(m);
        out_dims.push(n);
        match a.device() {
            Device::Cpu => ops_cpu_nn::matmul_cpu(&a, &b, &out_dims, batch_a, batch_b, m, n, k),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let stride_a = (m * k) as i64;
                let stride_b = if batch_b == 1 { 0 } else { (k * n) as i64 };
                let stride_c = (m * n) as i64;
                let out = alloc_cuda_uninit(&ctx, Shape::from_dims(&out_dims), a.dtype)?;
                // SAFETY: All tensors are contiguous CUDA allocations with validated GEMM dimensions.
                let rc = unsafe {
                    match a.dtype {
                        DType::BF16 => anima_op_gemm_bf16(
                            a.cuda_ptr()?,
                            b.cuda_ptr()?,
                            std::ptr::null(),
                            out.cuda_mut_ptr()?,
                            batch_a as i32,
                            m as i32,
                            n as i32,
                            k as i32,
                            0,
                            stride_a,
                            stride_b,
                            stride_c,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_gemm_f32(
                            a.cuda_ptr()?,
                            b.cuda_ptr()?,
                            std::ptr::null(),
                            out.cuda_mut_ptr()?,
                            batch_a as i32,
                            m as i32,
                            n as i32,
                            k as i32,
                            0,
                            stride_a,
                            stride_b,
                            stride_c,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "matmul unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_gemm", rc)?;
                Ok(out)
            }
        }
    }

    pub fn linear(&self, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        if self.dtype != weight.dtype {
            return Err(Error::DTypeMismatch {
                expected: self.dtype,
                actual: weight.dtype,
            });
        }
        if !self.device().same_device(&weight.device()) {
            return Err(Error::DeviceMismatch(format!(
                "linear device mismatch: {:?} vs {:?}",
                self.device(),
                weight.device()
            )));
        }
        let x = self.contiguous()?;
        let w = weight.contiguous()?;
        let (n, k) = w.dims2()?;
        let dims = x.dims();
        if dims.is_empty() || dims[dims.len() - 1] != k {
            return Err(Error::ShapeMismatch(format!(
                "linear mismatch: x={dims:?}, weight={:?}",
                w.dims()
            )));
        }
        let m: usize = dims[..dims.len() - 1].iter().product();
        let b_contig = bias.map(Tensor::contiguous).transpose()?;
        if let Some(bt) = &b_contig {
            if !bt.device().same_device(&x.device()) {
                return Err(Error::DeviceMismatch(format!(
                    "linear bias device mismatch: {:?} vs {:?}",
                    bt.device(),
                    x.device()
                )));
            }
            if bt.dtype != x.dtype || bt.elem_count() != n {
                return Err(Error::ShapeMismatch(format!(
                    "linear bias mismatch: expected len {n} ({}), got {} ({})",
                    x.dtype.name(),
                    bt.elem_count(),
                    bt.dtype.name()
                )));
            }
        }
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(n);
        match x.device() {
            Device::Cpu => ops_cpu_nn::linear_cpu(&x, &w, b_contig.as_ref(), &out_dims, m, n, k),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let bias_ptr = match &b_contig {
                    Some(bt) => bt.cuda_ptr()?,
                    None => std::ptr::null(),
                };
                let out = alloc_cuda_uninit(&ctx, Shape::from_dims(&out_dims), x.dtype)?;
                // SAFETY: All pointers come from validated contiguous CUDA tensors with matching dims.
                let rc = unsafe {
                    match x.dtype {
                        DType::BF16 => anima_op_gemm_bf16(
                            x.cuda_ptr()?,
                            w.cuda_ptr()?,
                            bias_ptr,
                            out.cuda_mut_ptr()?,
                            1,
                            m as i32,
                            n as i32,
                            k as i32,
                            1,
                            0,
                            0,
                            0,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_gemm_f32(
                            x.cuda_ptr()?,
                            w.cuda_ptr()?,
                            bias_ptr,
                            out.cuda_mut_ptr()?,
                            1,
                            m as i32,
                            n as i32,
                            k as i32,
                            1,
                            0,
                            0,
                            0,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "linear unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_gemm(linear)", rc)?;
                Ok(out)
            }
        }
    }
}
