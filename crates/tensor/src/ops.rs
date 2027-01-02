#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::sync::Arc;

use half::{bf16, f16};

#[cfg(feature = "cuda")]
use crate::cuda_rt::CudaContext;
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops_cpu;
use crate::shape::Layout;
#[cfg(feature = "cuda")]
use crate::shape::Shape;
use crate::storage::{CpuBuffer, Storage};
use crate::tensor::Tensor;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn anima_op_contiguous(
        src: *const c_void,
        dst: *mut c_void,
        elem_bytes: i32,
        rank: i32,
        dims: *const i64,
        strides: *const i64,
        offset_elems: i64,
        total_elems: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_cast(
        src: *const c_void,
        dst: *mut c_void,
        src_dtype: i32,
        dst_dtype: i32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_cat_copy(
        src: *const c_void,
        dst: *mut c_void,
        outer: i64,
        src_inner_bytes: i64,
        dst_inner_bytes: i64,
        dst_offset_bytes: i64,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_index_select(
        table: *const c_void,
        indices: *const c_void,
        out: *mut c_void,
        idx_dtype: i32,
        elem_bytes: i32,
        num_indices: i64,
        row_elems: i64,
        vocab_size: i64,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_binary_bf16(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        opcode: i32,
        rank: i32,
        out_dims: *const i64,
        a_strides: *const i64,
        b_strides: *const i64,
        total_elems: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_binary_f32(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        opcode: i32,
        rank: i32,
        out_dims: *const i64,
        a_strides: *const i64,
        b_strides: *const i64,
        total_elems: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_affine_bf16(
        x: *const c_void,
        out: *mut c_void,
        scale: f32,
        bias: f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_affine_f32(
        x: *const c_void,
        out: *mut c_void,
        scale: f32,
        bias: f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_unary_bf16(
        x: *const c_void,
        out: *mut c_void,
        opcode: i32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_unary_f32(
        x: *const c_void,
        out: *mut c_void,
        opcode: i32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_clamp_bf16(
        x: *const c_void,
        out: *mut c_void,
        min_v: f32,
        max_v: f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_op_clamp_f32(
        x: *const c_void,
        out: *mut c_void,
        min_v: f32,
        max_v: f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
pub(crate) fn check_op(op: &'static str, rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::Cuda {
            op,
            code: rc,
            msg: format!("{op} failed with code {rc}"),
        })
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn alloc_cuda_uninit<S: Into<Shape>>(
    ctx: &Arc<CudaContext>,
    shape: S,
    dtype: DType,
) -> Result<Tensor> {
    let shape = shape.into();
    let nbytes = dtype.byte_len(shape.elem_count());
    let ptr = ctx.alloc_async(nbytes)?;
    // SAFETY: `ptr` is freshly allocated on `ctx.compute_stream()` for `nbytes` bytes.
    Ok(unsafe { Tensor::from_raw_cuda_owned(Arc::clone(ctx), ptr, shape, dtype) })
}

#[cfg(feature = "cuda")]
fn float_dtype_code(dt: DType) -> Result<i32> {
    match dt {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(Error::Unsupported(format!(
            "cast unsupported for dtype {}",
            other.name()
        ))),
    }
}

fn cpu_cast_bytes(src: &[u8], src_dt: DType, dst_dt: DType) -> Result<Vec<u8>> {
    let to_f32 = |bytes: &[u8], dt: DType| -> Result<Vec<f32>> {
        match dt {
            DType::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes(*c))
                .collect()),
            DType::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_ne_bytes(*c).to_f32())
                .collect()),
            DType::BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_ne_bytes(*c).to_f32())
                .collect()),
            other => Err(Error::Unsupported(format!(
                "CPU cast unsupported from {}",
                other.name()
            ))),
        }
    };
    let vals = to_f32(src, src_dt)?;
    let out = match dst_dt {
        DType::F32 => vals.into_iter().flat_map(f32::to_ne_bytes).collect(),
        DType::F16 => vals
            .into_iter()
            .flat_map(|v| f16::from_f32(v).to_ne_bytes())
            .collect(),
        DType::BF16 => vals
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_ne_bytes())
            .collect(),
        other => {
            return Err(Error::Unsupported(format!(
                "CPU cast unsupported to {}",
                other.name()
            )));
        }
    };
    Ok(out)
}

fn broadcast_layout(a: &[usize], b: &[usize]) -> Result<(Vec<usize>, Vec<i64>, Vec<i64>)> {
    let rank = a.len().max(b.len());
    if rank > 8 {
        return Err(Error::Unsupported(format!(
            "broadcast rank {rank} exceeds max 8"
        )));
    }
    let pad_a = rank - a.len();
    let pad_b = rank - b.len();
    let mut out_dims = vec![0usize; rank];
    for i in 0..rank {
        let da = if i < pad_a { 1 } else { a[i - pad_a] };
        let db = if i < pad_b { 1 } else { b[i - pad_b] };
        if da == db {
            out_dims[i] = da;
        } else if da == 1 {
            out_dims[i] = db;
        } else if db == 1 {
            out_dims[i] = da;
        } else {
            return Err(Error::ShapeMismatch(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        }
    }
    let raw_sa = crate::shape::contiguous_strides(a);
    let raw_sb = crate::shape::contiguous_strides(b);
    let mut sa = vec![0i64; rank];
    let mut sb = vec![0i64; rank];
    for i in 0..rank {
        if i >= pad_a && a[i - pad_a] > 1 {
            sa[i] = raw_sa[i - pad_a] as i64;
        }
        if i >= pad_b && b[i - pad_b] > 1 {
            sb[i] = raw_sb[i - pad_b] as i64;
        }
    }
    Ok((out_dims, sa, sb))
}

impl Tensor {
    pub fn contiguous(&self) -> Result<Tensor> {
        if self.is_contiguous() && self.layout.offset_elems() == 0 {
            return Ok(self.clone());
        }
        match &self.storage {
            Storage::Cpu(_) => {
                let bytes = self.cpu_contiguous_bytes()?;
                Ok(Tensor::from_parts(
                    Storage::Cpu(Arc::new(CpuBuffer::from_vec(bytes))),
                    Layout::contiguous(self.shape().clone()),
                    self.dtype,
                ))
            }
            #[cfg(feature = "cuda")]
            Storage::Cuda(buf) => {
                let elem_bytes = self.dtype.size_in_bytes().ok_or_else(|| {
                    Error::Unsupported(format!(
                        "contiguous unsupported for sub-byte dtype {}",
                        self.dtype.name()
                    ))
                })?;
                let ctx = buf.ctx();
                let total = self.elem_count();
                let out = alloc_cuda_uninit(ctx, self.shape().clone(), self.dtype)?;
                let dims_i64: Vec<i64> = self.dims().iter().map(|&d| d as i64).collect();
                let strides_i64: Vec<i64> =
                    self.layout.strides().iter().map(|&s| s as i64).collect();
                let base_src = buf.as_ptr();
                // SAFETY: `base_src` spans the full view layout; `out` is freshly allocated for `total * elem_bytes`.
                let rc = unsafe {
                    anima_op_contiguous(
                        base_src,
                        out.cuda_mut_ptr()?,
                        elem_bytes as i32,
                        dims_i64.len() as i32,
                        dims_i64.as_ptr(),
                        strides_i64.as_ptr(),
                        self.layout.offset_elems() as i64,
                        total,
                        ctx.compute_stream(),
                    )
                };
                check_op("anima_op_contiguous", rc)?;
                Ok(out)
            }
        }
    }

    pub fn to_dtype(&self, target: DType) -> Result<Tensor> {
        if self.dtype == target {
            return Ok(self.clone());
        }
        let src = self.contiguous()?;
        match &src.storage {
            Storage::Cpu(_) => {
                let out_bytes = cpu_cast_bytes(src.host_bytes()?, src.dtype, target)?;
                Ok(Tensor::from_parts(
                    Storage::Cpu(Arc::new(CpuBuffer::from_vec(out_bytes))),
                    Layout::contiguous(src.shape().clone()),
                    target,
                ))
            }
            #[cfg(feature = "cuda")]
            Storage::Cuda(buf) => {
                let ctx = buf.ctx();
                let out = alloc_cuda_uninit(ctx, src.shape().clone(), target)?;
                // SAFETY: `src` and `out` are contiguous CUDA tensors of matching element count.
                let rc = unsafe {
                    anima_op_cast(
                        src.cuda_ptr()?,
                        out.cuda_mut_ptr()?,
                        float_dtype_code(src.dtype)?,
                        float_dtype_code(target)?,
                        src.elem_count(),
                        ctx.compute_stream(),
                    )
                };
                check_op("anima_op_cast", rc)?;
                Ok(out)
            }
        }
    }

    pub fn cat(tensors: &[&Tensor], dim: usize) -> Result<Tensor> {
        if tensors.is_empty() {
            return Err(Error::InvalidArg("cat expects non-empty slice".to_string()));
        }
        let first = tensors[0];
        let device = first.device();
        let dtype = first.dtype();
        let rank = first.rank();
        if dim >= rank {
            return Err(Error::InvalidArg(format!(
                "cat dim {dim} out of range for rank {rank}"
            )));
        }
        let elem_bytes = dtype.size_in_bytes().ok_or_else(|| {
            Error::Unsupported(format!("cat unsupported for dtype {}", dtype.name()))
        })?;
        let mut out_dims = first.dims().to_vec();
        out_dims[dim] = 0;
        let contigs: Vec<Tensor> = tensors
            .iter()
            .map(|t| {
                if !t.device().same_device(&device) {
                    return Err(Error::DeviceMismatch(format!(
                        "cat device mismatch: {:?} vs {:?}",
                        t.device(),
                        device
                    )));
                }
                if t.dtype() != dtype {
                    return Err(Error::DTypeMismatch {
                        expected: dtype,
                        actual: t.dtype(),
                    });
                }
                if t.rank() != rank {
                    return Err(Error::ShapeMismatch(format!(
                        "cat rank mismatch: {:?} vs {:?}",
                        t.dims(),
                        first.dims()
                    )));
                }
                for d in 0..rank {
                    if d != dim && t.dims()[d] != first.dims()[d] {
                        return Err(Error::ShapeMismatch(format!(
                            "cat shape mismatch at dim {d}: {:?} vs {:?}",
                            t.dims(),
                            first.dims()
                        )));
                    }
                }
                out_dims[dim] += t.dims()[dim];
                t.contiguous()
            })
            .collect::<Result<Vec<_>>>()?;

        match device {
            Device::Cpu => ops_cpu::cat_cpu(&contigs, dim, &out_dims, dtype, elem_bytes),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let out = alloc_cuda_uninit(&ctx, Shape::from_dims(&out_dims), dtype)?;
                let outer: i64 = out_dims[..dim].iter().product::<usize>() as i64;
                let trailing: usize = out_dims[dim + 1..].iter().product();
                let dst_inner_bytes = (out_dims[dim] * trailing * elem_bytes) as i64;
                let mut offset_bytes = 0i64;
                for t in &contigs {
                    let src_inner_bytes = (t.dims()[dim] * trailing * elem_bytes) as i64;
                    // SAFETY: Source and destination slices are contiguous CUDA buffers with validated offsets.
                    let rc = unsafe {
                        anima_op_cat_copy(
                            t.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            outer,
                            src_inner_bytes,
                            dst_inner_bytes,
                            offset_bytes,
                            ctx.compute_stream(),
                        )
                    };
                    check_op("anima_op_cat_copy", rc)?;
                    offset_bytes += src_inner_bytes;
                }
                Ok(out)
            }
        }
    }

    pub fn index_select(&self, ids: &Tensor, dim: usize) -> Result<Tensor> {
        if dim != 0 {
            return Err(Error::Unsupported(format!(
                "index_select currently only supports dim=0, got {dim}"
            )));
        }
        if !self.device().same_device(&ids.device()) {
            return Err(Error::DeviceMismatch(format!(
                "index_select device mismatch: {:?} vs {:?}",
                self.device(),
                ids.device()
            )));
        }
        let table = self.contiguous()?;
        let indices = ids.contiguous()?;
        let elem_bytes = table.dtype().size_in_bytes().ok_or_else(|| {
            Error::Unsupported(format!(
                "index_select unsupported dtype {}",
                table.dtype().name()
            ))
        })?;
        let mut out_dims = indices.dims().to_vec();
        out_dims.extend_from_slice(&table.dims()[1..]);
        match table.device() {
            Device::Cpu => ops_cpu::index_select_cpu(&table, &indices, &out_dims, elem_bytes),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let idx_code = match indices.dtype() {
                    DType::I32 => 0,
                    DType::U32 => 1,
                    DType::I64 => 2,
                    other => {
                        return Err(Error::InvalidArg(format!(
                            "index_select unsupported index dtype {}",
                            other.name()
                        )));
                    }
                };
                let vocab = table.dims()[0] as i64;
                let row_elems = (table.elem_count() / table.dims()[0]) as i64;
                let out = alloc_cuda_uninit(&ctx, Shape::from_dims(&out_dims), table.dtype())?;
                // SAFETY: All tensors are contiguous CUDA allocations with validated sizes.
                let rc = unsafe {
                    anima_op_index_select(
                        table.cuda_ptr()?,
                        indices.cuda_ptr()?,
                        out.cuda_mut_ptr()?,
                        idx_code,
                        elem_bytes as i32,
                        indices.elem_count() as i64,
                        row_elems,
                        vocab,
                        ctx.compute_stream(),
                    )
                };
                check_op("anima_op_index_select", rc)?;
                Ok(out)
            }
        }
    }

    fn binary_op(&self, rhs: &Tensor, opcode: i32) -> Result<Tensor> {
        if self.dtype != rhs.dtype {
            return Err(Error::DTypeMismatch {
                expected: self.dtype,
                actual: rhs.dtype,
            });
        }
        if !self.device().same_device(&rhs.device()) {
            return Err(Error::DeviceMismatch(format!(
                "binary op device mismatch: {:?} vs {:?}",
                self.device(),
                rhs.device()
            )));
        }
        let a = self.contiguous()?;
        let b = rhs.contiguous()?;
        let (out_dims, sa, sb) = broadcast_layout(a.dims(), b.dims())?;
        match a.device() {
            Device::Cpu => ops_cpu::binary_op_cpu(&a, &b, &out_dims, &sa, &sb, opcode),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let dims_i64: Vec<i64> = out_dims.iter().map(|&d| d as i64).collect();
                let out = alloc_cuda_uninit(&ctx, Shape::from_dims(&out_dims), a.dtype)?;
                let total = out.elem_count();
                // SAFETY: Contiguous CUDA pointers match the validated broadcast descriptors.
                let rc = unsafe {
                    match a.dtype {
                        DType::BF16 => anima_op_binary_bf16(
                            a.cuda_ptr()?,
                            b.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            opcode,
                            dims_i64.len() as i32,
                            dims_i64.as_ptr(),
                            sa.as_ptr(),
                            sb.as_ptr(),
                            total,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_binary_f32(
                            a.cuda_ptr()?,
                            b.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            opcode,
                            dims_i64.len() as i32,
                            dims_i64.as_ptr(),
                            sa.as_ptr(),
                            sb.as_ptr(),
                            total,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "binary op unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_binary", rc)?;
                Ok(out)
            }
        }
    }

    pub fn broadcast_add(&self, rhs: &Tensor) -> Result<Tensor> {
        self.binary_op(rhs, 0)
    }
    pub fn broadcast_sub(&self, rhs: &Tensor) -> Result<Tensor> {
        self.binary_op(rhs, 1)
    }
    pub fn broadcast_mul(&self, rhs: &Tensor) -> Result<Tensor> {
        self.binary_op(rhs, 2)
    }
    pub fn broadcast_div(&self, rhs: &Tensor) -> Result<Tensor> {
        self.binary_op(rhs, 3)
    }
    pub fn add(&self, rhs: &Tensor) -> Result<Tensor> {
        self.broadcast_add(rhs)
    }
    pub fn sub(&self, rhs: &Tensor) -> Result<Tensor> {
        self.broadcast_sub(rhs)
    }
    pub fn mul(&self, rhs: &Tensor) -> Result<Tensor> {
        self.broadcast_mul(rhs)
    }
    pub fn div(&self, rhs: &Tensor) -> Result<Tensor> {
        self.broadcast_div(rhs)
    }

    pub fn affine(&self, scale: f32, bias: f32) -> Result<Tensor> {
        let x = self.contiguous()?;
        match x.device() {
            Device::Cpu => ops_cpu::affine_cpu(&x, scale, bias),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let out = alloc_cuda_uninit(&ctx, x.shape().clone(), x.dtype)?;
                // SAFETY: `x` and `out` are contiguous CUDA tensors of matching shape/dtype.
                let rc = unsafe {
                    match x.dtype {
                        DType::BF16 => anima_op_affine_bf16(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            scale,
                            bias,
                            x.elem_count(),
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_affine_f32(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            scale,
                            bias,
                            x.elem_count(),
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "affine unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_affine", rc)?;
                Ok(out)
            }
        }
    }

    fn unary_op(&self, opcode: i32) -> Result<Tensor> {
        let x = self.contiguous()?;
        match x.device() {
            Device::Cpu => ops_cpu::unary_op_cpu(&x, opcode),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let out = alloc_cuda_uninit(&ctx, x.shape().clone(), x.dtype)?;
                // SAFETY: `x` and `out` are contiguous CUDA tensors of matching shape/dtype.
                let rc = unsafe {
                    match x.dtype {
                        DType::BF16 => anima_op_unary_bf16(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            opcode,
                            x.elem_count(),
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_unary_f32(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            opcode,
                            x.elem_count(),
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "unary op unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_unary", rc)?;
                Ok(out)
            }
        }
    }

    pub fn silu(&self) -> Result<Tensor> {
        self.unary_op(0)
    }
    pub fn sigmoid(&self) -> Result<Tensor> {
        self.unary_op(1)
    }
    pub fn gelu(&self) -> Result<Tensor> {
        self.unary_op(2)
    }
    pub fn tanh(&self) -> Result<Tensor> {
        self.unary_op(3)
    }
    pub fn relu(&self) -> Result<Tensor> {
        self.unary_op(4)
    }
    pub fn exp(&self) -> Result<Tensor> {
        self.unary_op(5)
    }
    pub fn sqrt(&self) -> Result<Tensor> {
        self.unary_op(6)
    }
    pub fn abs(&self) -> Result<Tensor> {
        self.unary_op(7)
    }
    pub fn neg(&self) -> Result<Tensor> {
        self.unary_op(8)
    }

    pub fn clamp(&self, min_v: f32, max_v: f32) -> Result<Tensor> {
        let x = self.contiguous()?;
        match x.device() {
            Device::Cpu => ops_cpu::clamp_cpu(&x, min_v, max_v),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let out = alloc_cuda_uninit(&ctx, x.shape().clone(), x.dtype)?;
                // SAFETY: `x` and `out` are contiguous CUDA tensors of matching shape/dtype.
                let rc = unsafe {
                    match x.dtype {
                        DType::BF16 => anima_op_clamp_bf16(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            min_v,
                            max_v,
                            x.elem_count(),
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_clamp_f32(
                            x.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            min_v,
                            max_v,
                            x.elem_count(),
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "clamp unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_clamp", rc)?;
                Ok(out)
            }
        }
    }
}
