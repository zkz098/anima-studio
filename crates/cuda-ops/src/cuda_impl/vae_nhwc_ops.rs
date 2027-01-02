use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, CustomOp3, DType, Layout, Result, Shape, Storage, Tensor,
    bail,
};
use half::bf16;

use super::bf16_ptr;
use super::ffi::{anima_conv2d_nhwc_bf16, anima_fused_nhwc_groupnorm_bf16};

struct Conv2dNhwcBf16Op<'a> {
    bias: Option<&'a Tensor>,
    skip: Option<&'a Tensor>,
    b: usize,
    h: usize,
    w: usize,
    c_in: usize,
    c_out: usize,
    kh: usize,
    pad: usize,
}

impl CustomOp2 for Conv2dNhwcBf16Op<'_> {
    fn name(&self) -> &'static str {
        "anima_conv2d_nhwc_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_conv2d_nhwc_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        let out_shape = Shape::from_dims(&[self.b, self.h, self.w, self.c_out]);
        // SAFETY: Output buffer is completely written by the CUDA kernel / cuBLASLt GEMM immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.h * self.w * self.c_out) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
        let b_pair = self.bias.map(Tensor::storage_and_layout);
        let (bp, _gb) = if let Some((bs, bl)) = &b_pair {
            let Storage::Cuda(sc) = &**bs else {
                bail!("bias must be on CUDA");
            };
            let (p, g) = bf16_ptr(sc, bl, &stream)?;
            (p as *const c_void, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let s_pair = self.skip.map(Tensor::storage_and_layout);
        let (sp, _gs) = if let Some((ss, sl)) = &s_pair {
            let Storage::Cuda(sc) = &**ss else {
                bail!("skip must be on CUDA");
            };
            let (p, g) = bf16_ptr(sc, sl, &stream)?;
            (p as *const c_void, Some(g))
        } else {
            (std::ptr::null(), None)
        };
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: Device pointers originate from live validated CUDA allocations on the active stream.
            unsafe {
                anima_conv2d_nhwc_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    bp,
                    sp,
                    op as *mut c_void,
                    self.b as i32,
                    self.h as i32,
                    self.w as i32,
                    self.c_in as i32,
                    self.c_out as i32,
                    self.kh as i32,
                    self.pad as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_conv2d_nhwc_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            out_shape,
        ))
    }
}

/// NHWC BF16 Conv2d (`kh=1, pad=0` or `kh=3, pad=1`) using cuDNN 9 when available,
/// otherwise pure CUDA row-tiled vectorized im2col + cached cuBLASLt BF16 Tensor Core GEMM.
pub fn conv2d_nhwc_bf16(
    x: &Tensor,
    w_nhwc: &Tensor,
    bias: Option<&Tensor>,
    skip: Option<&Tensor>,
    kh: usize,
    pad: usize,
) -> Result<Tensor> {
    let (b, h, w, c_in) = x.dims4()?;
    let (c_out, k1, k2, wc_in) = w_nhwc.dims4()?;
    if x.dtype() != DType::BF16 || w_nhwc.dtype() != DType::BF16 {
        bail!("conv2d_nhwc_bf16 expects BF16 x and w_nhwc");
    }
    if k1 != kh || k2 != kh || wc_in != c_in {
        bail!(
            "conv2d_nhwc_bf16 weight shape mismatch: x={:?}, w={:?}, kh={kh}",
            x.dims(),
            w_nhwc.dims()
        );
    }
    let x_c = x.contiguous()?;
    let w_c = w_nhwc.contiguous()?;
    let b_c = bias.map(Tensor::contiguous).transpose()?;
    let s_c = skip.map(Tensor::contiguous).transpose()?;
    x_c.apply_op2_no_bwd(
        &w_c,
        &Conv2dNhwcBf16Op {
            bias: b_c.as_ref(),
            skip: s_c.as_ref(),
            b,
            h,
            w,
            c_in,
            c_out,
            kh,
            pad,
        },
    )
}

struct FusedNhwcGroupNormOp {
    b: usize,
    hw: usize,
    c: usize,
    groups: usize,
    eps: f32,
    apply_silu: bool,
}

impl CustomOp3 for FusedNhwcGroupNormOp {
    fn name(&self) -> &'static str {
        "anima_fused_nhwc_groupnorm_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_fused_nhwc_groupnorm_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_b: &CudaStorage,
        l_b: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.hw * self.c) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
        let (bp, _gb) = bf16_ptr(s_b, l_b, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: Device pointers originate from live validated CUDA allocations on the active stream.
            unsafe {
                anima_fused_nhwc_groupnorm_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    bp as *const c_void,
                    op as *mut c_void,
                    self.b as i32,
                    self.hw as i32,
                    self.c as i32,
                    self.groups as i32,
                    self.eps,
                    i32::from(self.apply_silu),
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_nhwc_groupnorm_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            l_x.shape().clone(),
        ))
    }
}

/// Fused two-pass F64-accumulated NHWC GroupNorm (+ optional SiLU) on BF16 `[B, H, W, C]`.
pub fn fused_nhwc_groupnorm_bf16(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    groups: usize,
    eps: f32,
    apply_silu: bool,
) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    if x.dtype() != DType::BF16 {
        bail!("fused_nhwc_groupnorm_bf16 expects BF16 x");
    }
    let x_c = x.contiguous()?;
    let w_c = weight.reshape((c,))?.contiguous()?;
    let b_c = bias.reshape((c,))?.contiguous()?;
    x_c.apply_op3_no_bwd(
        &w_c,
        &b_c,
        &FusedNhwcGroupNormOp {
            b,
            hw: h * w,
            c,
            groups,
            eps,
            apply_silu,
        },
    )
}
