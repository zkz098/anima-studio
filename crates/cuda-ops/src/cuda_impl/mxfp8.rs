use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, CustomOp3, Layout, Result,
    Shape, Storage, Tensor, bail,
};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, u8_ptr};

struct GeluMxfp8LinearOp;

impl CustomOp3 for GeluMxfp8LinearOp {
    fn name(&self) -> &'static str {
        "anima_gelu_mxfp8_linear_bf16"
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
        bail!("anima_gelu_mxfp8_linear_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_s: &CudaStorage,
        l_s: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (m, k) = l_x.shape().dims2()?;
        let (n, kw) = l_w.shape().dims2()?;
        if k != kw {
            bail!("gelu_mxfp8_linear shape mismatch: x has K={k}, w has K={kw}");
        }
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
        let rc = {
            let (yp, _gy) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_gelu_mxfp8_linear_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_gelu_mxfp8_linear_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    sp as *const c_void,
                    yp as *mut c_void,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_gelu_mxfp8_linear_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m, n])))
    }
}

pub fn gelu_mxfp8_linear(
    x: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
) -> Result<Tensor> {
    let orig_dims = x.dims();
    let k = orig_dims[orig_dims.len() - 1];
    let m: usize = orig_dims[..orig_dims.len() - 1].iter().product();
    let x2 = x.reshape((m, k))?.contiguous()?;
    let y2 = x2.apply_op3_no_bwd(w_fp8, w_scale_blocked, &GeluMxfp8LinearOp)?;
    let n = y2.dims()[1];
    let mut out_dims = orig_dims[..orig_dims.len() - 1].to_vec();
    out_dims.push(n);
    y2.reshape(out_dims)
}

struct AdalnMxfp8LinearPackedOp<'a> {
    w_fp8: &'a Tensor,
    w_scale: &'a Tensor,
    g: usize,
    s: usize,
    k: usize,
    mod_stride: usize,
    eps: f32,
}

impl CustomOp2 for AdalnMxfp8LinearPackedOp<'_> {
    fn name(&self) -> &'static str {
        "anima_adaln_mxfp8_linear_packed_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_adaln_mxfp8_linear_packed_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_m: &CudaStorage,
        l_m: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let m = self.g * self.s;
        let (ws_s, ws_l) = self.w_fp8.storage_and_layout();
        let (wss_s, wss_l) = self.w_scale.storage_and_layout();
        let (Storage::Cuda(wc), Storage::Cuda(wsc)) = (&*ws_s, &*wss_s) else {
            bail!("adaln_mxfp8_linear_packed requires CUDA weight tensors");
        };
        let n = ws_l.dims()[0];
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (mp, _gm) = bf16_ptr(s_m, l_m, &stream)?;
        let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
        let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;
        let rc = {
            let (yp, _gy) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_adaln_mxfp8_linear_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_adaln_mxfp8_linear_packed_bf16(
                    xp as *const c_void,
                    mp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    yp as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    n as i32,
                    self.k as i32,
                    self.mod_stride as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_adaln_mxfp8_linear_packed_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m, n])))
    }
}

pub fn adaln_mxfp8_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let x_dims = x.dims();
    let k = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0 || k == 0 || mod_stride < 2 * k || !total.is_multiple_of(g * k) {
        bail!(
            "adaln_mxfp8_linear_packed shape mismatch: x={:?}, mod_sum={:?}",
            x.shape(),
            mod_sum.shape()
        );
    }
    let s = total / (g * k);
    let x = x.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    let y2 = x.apply_op2_no_bwd(
        &mod_sum,
        &AdalnMxfp8LinearPackedOp {
            w_fp8,
            w_scale: w_scale_blocked,
            g,
            s,
            k,
            mod_stride,
            eps,
        },
    )?;
    let n = y2.dims()[1];
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    y2.reshape(out_dims)
}

struct ResidualGateAdalnMxfp8LinearPackedOp<'a> {
    mod_next: &'a Tensor,
    w_fp8: &'a Tensor,
    w_scale: &'a Tensor,
    g: usize,
    s: usize,
    k: usize,
    mod_prev_stride: usize,
    mod_next_stride: usize,
    eps: f32,
}

impl CustomOp3 for ResidualGateAdalnMxfp8LinearPackedOp<'_> {
    fn name(&self) -> &'static str {
        "anima_residual_gate_adaln_mxfp8_linear_packed_bf16"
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
        bail!("anima_residual_gate_adaln_mxfp8_linear_packed_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_y: &CudaStorage,
        l_y: &Layout,
        s_mp: &CudaStorage,
        l_mp: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let m = self.g * self.s;
        let (mn_s, mn_l) = self.mod_next.storage_and_layout();
        let (ws_s, ws_l) = self.w_fp8.storage_and_layout();
        let (wss_s, wss_l) = self.w_scale.storage_and_layout();
        let (Storage::Cuda(mnc), Storage::Cuda(wc), Storage::Cuda(wsc)) =
            (&*mn_s, &*ws_s, &*wss_s)
        else {
            bail!("residual_gate_adaln_mxfp8_linear_packed requires CUDA tensors");
        };
        let n = ws_l.dims()[0];
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * (self.k + n)) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
        let (mpp, _gmp) = bf16_ptr(s_mp, l_mp, &stream)?;
        let (mnp, _gmn) = bf16_ptr(mnc, mn_l, &stream)?;
        let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
        let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;

        let rc = {
            let (op_base, _go) = out_slice.device_ptr(&stream);
            let x_bytes = (m * self.k * 2) as u64;
            // SAFETY: All device pointers passed to `anima_residual_gate_adaln_mxfp8_linear_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_residual_gate_adaln_mxfp8_linear_packed_bf16(
                    xp as *const c_void,
                    yp as *const c_void,
                    mpp as *const c_void,
                    mnp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    op_base as *mut c_void,
                    (op_base + x_bytes) as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    n as i32,
                    self.k as i32,
                    self.mod_prev_stride as i32,
                    self.mod_next_stride as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!(
                "anima_residual_gate_adaln_mxfp8_linear_packed_bf16 failed with error code {rc}"
            );
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m * (self.k + n)])))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn residual_gate_adaln_mxfp8_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<(Tensor, Tensor)> {
    let orig_shape = x.shape().clone();
    let x_dims = x.dims();
    let k = x_dims[x_dims.len() - 1];
    let (g, mod_prev_stride) = mod_prev.dims2()?;
    let (g2, mod_next_stride) = mod_next.dims2()?;
    let total = x.elem_count();
    if g == 0
        || g != g2
        || k == 0
        || mod_prev_stride < 3 * k
        || mod_next_stride < 2 * k
        || !total.is_multiple_of(g * k)
        || y.shape() != x.shape()
    {
        bail!(
            "residual_gate_adaln_mxfp8_linear_packed shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
            x.shape(),
            y.shape(),
            mod_prev.shape(),
            mod_next.shape()
        );
    }
    let s = total / (g * k);
    let m = g * s;
    let n = w_fp8.dims()[0];
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let mod_prev = mod_prev.contiguous()?;
    let mod_next = mod_next.contiguous()?;
    let packed = x.apply_op3_no_bwd(
        &y,
        &mod_prev,
        &ResidualGateAdalnMxfp8LinearPackedOp {
            mod_next: &mod_next,
            w_fp8,
            w_scale: w_scale_blocked,
            g,
            s,
            k,
            mod_prev_stride,
            mod_next_stride,
            eps,
        },
    )?;
    let out_x = packed.narrow(0, 0, m * k)?.reshape(orig_shape)?;
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    let out_lin = packed.narrow(0, m * k, m * n)?.reshape(out_dims)?;
    Ok((out_x, out_lin))
}

