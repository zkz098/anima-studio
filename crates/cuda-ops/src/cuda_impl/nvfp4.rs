use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, CustomOp3, DType, Layout, Result,
    Shape, Storage, Tensor, bail,
};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, f32_ptr, u8_ptr};

pub fn adaln_quantize_nvfp4_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<crate::Nvfp4Quantized> {
    let (g, d) = scale.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || (d % 16) != 0 || !total.is_multiple_of(g * d) {
        bail!(
            "adaln_quantize_nvfp4_bf16 shape mismatch: x={:?}, scale={:?}",
            x.shape(),
            scale.shape()
        );
    }
    let s = total / (g * d);
    let m = g * s;
    let m_pad = m.div_ceil(128) * 128;
    let scale_cols = d / 16;
    let n_cb = scale_cols.div_ceil(4);
    let scale_cols_pad = n_cb * 4;
    let packed_cols = d / 2;

    let x = x.contiguous()?;
    let scale = scale.contiguous()?;
    let shift = shift.contiguous()?;
    let dev = x.device();

    let q = Tensor::zeros((m_pad, packed_cols), DType::U8, dev)?;
    let q_scale = Tensor::zeros((m_pad, scale_cols_pad), DType::U8, dev)?;
    let amax = Tensor::zeros((1,), DType::F32, dev)?;

    {
        let (xs, xl) = x.storage_and_layout();
        let (scs, scl) = scale.storage_and_layout();
        let (shs, shl) = shift.storage_and_layout();
        let (qs, ql) = q.storage_and_layout();
        let (qss, qsl) = q_scale.storage_and_layout();
        let (ams, aml) = amax.storage_and_layout();
        let (
            Storage::Cuda(xc),
            Storage::Cuda(scc),
            Storage::Cuda(shc),
            Storage::Cuda(qc),
            Storage::Cuda(qsc),
            Storage::Cuda(amc),
        ) = (&*xs, &*scs, &*shs, &*qs, &*qss, &*ams)
        else {
            bail!("adaln_quantize_nvfp4_bf16 requires CUDA tensors");
        };
        let stream = xc.device.cuda_stream();
        let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
        let (scp, _gsc) = bf16_ptr(scc, scl, &stream)?;
        let (shp, _gsh) = bf16_ptr(shc, shl, &stream)?;
        let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
        let (qsp, _gqs) = u8_ptr(qsc, qsl, &stream)?;
        let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
        // SAFETY: All device pointers passed to `anima_adaln_quantize_nvfp4_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        let rc = unsafe {
            anima_adaln_quantize_nvfp4_bf16(
                xp as *const c_void,
                scp as *const c_void,
                shp as *const c_void,
                qp as *mut c_void,
                qsp as *mut c_void,
                amp as *mut c_void,
                g as i32,
                s as i32,
                d as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_adaln_quantize_nvfp4_bf16 failed with error code {rc}");
        }
    }

    Ok(crate::Nvfp4Quantized {
        q,
        scale: q_scale,
        amax,
        m,
        k: d,
    })
}

struct Nvfp4LinearPrequantOp<'a> {
    x_scale: &'a Tensor,
    x_amax: &'a Tensor,
    m: usize,
    k: usize,
    scale_2: f32,
}

impl CustomOp3 for Nvfp4LinearPrequantOp<'_> {
    fn name(&self) -> &'static str {
        "anima_nvfp4_linear_prequant_bf16"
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
        bail!("anima_nvfp4_linear_prequant_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_xq: &CudaStorage,
        l_xq: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_ws: &CudaStorage,
        l_ws: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (n, _packed_k) = l_w.shape().dims2()?;
        let dev = s_xq.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.m * n) }?;

        let (xss, xsl) = self.x_scale.storage_and_layout();
        let (ams, aml) = self.x_amax.storage_and_layout();
        let (Storage::Cuda(xsc), Storage::Cuda(amc)) = (&*xss, &*ams) else {
            bail!("nvfp4_linear_prequant requires CUDA scale/amax tensors");
        };

        let (xqp, _gxq) = u8_ptr(s_xq, l_xq, &stream)?;
        let (xsp, _gxs) = u8_ptr(xsc, xsl, &stream)?;
        let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (wsp, _gws) = u8_ptr(s_ws, l_ws, &stream)?;

        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_nvfp4_linear_prequant_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_nvfp4_linear_prequant_bf16(
                    xqp as *const c_void,
                    xsp as *const c_void,
                    amp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    self.scale_2,
                    op as *mut c_void,
                    self.m as i32,
                    n as i32,
                    self.k as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_nvfp4_linear_prequant_bf16 failed with error code {rc}");
        }

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[self.m, n])))
    }
}

pub fn nvfp4_linear_prequant(
    xq: &crate::Nvfp4Quantized,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let y2 = xq.q.apply_op3_no_bwd(
        w_fp4,
        w_scale_blocked,
        &Nvfp4LinearPrequantOp {
            x_scale: &xq.scale,
            x_amax: &xq.amax,
            m: xq.m,
            k: xq.k,
            scale_2: w_scale_2,
        },
    )?;
    let n = y2.dims()[1];
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    y2.reshape(out_dims)
}


struct GeluNvfp4LinearOp {
    scale_2: f32,
}

impl CustomOp3 for GeluNvfp4LinearOp {
    fn name(&self) -> &'static str {
        "anima_gelu_nvfp4_linear_bf16"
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
        bail!("anima_gelu_nvfp4_linear_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_ws: &CudaStorage,
        l_ws: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (m, k) = l_x.shape().dims2()?;
        let (n, _packed_k) = l_w.shape().dims2()?;
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (wsp, _gws) = u8_ptr(s_ws, l_ws, &stream)?;

        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_gelu_nvfp4_linear_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_gelu_nvfp4_linear_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    self.scale_2,
                    op as *mut c_void,
                    m as i32,
                    n as i32,
                    k as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_gelu_nvfp4_linear_bf16 failed with error code {rc}");
        }

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m, n])))
    }
}

pub fn gelu_nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
) -> Result<Tensor> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let y2 = x2.apply_op3_no_bwd(
        w_fp4,
        w_scale_blocked,
        &GeluNvfp4LinearOp { scale_2: w_scale_2 },
    )?;
    let n = y2.dims()[1];
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    let out = y2.reshape(out_dims)?;
    if out.dtype() != x.dtype() {
        out.to_dtype(x.dtype())
    } else {
        Ok(out)
    }
}

struct AdalnNvfp4LinearOp<'a> {
    w_fp4: &'a Tensor,
    w_scale: &'a Tensor,
    scale_2: f32,
    g: usize,
    s: usize,
    k: usize,
    eps: f32,
}

impl CustomOp3 for AdalnNvfp4LinearOp<'_> {
    fn name(&self) -> &'static str {
        "anima_adaln_nvfp4_linear_bf16"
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
        bail!("anima_adaln_nvfp4_linear_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_sc: &CudaStorage,
        l_sc: &Layout,
        s_sh: &CudaStorage,
        l_sh: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let m = self.g * self.s;
        let (ws_s, ws_l) = self.w_fp4.storage_and_layout();
        let (wss_s, wss_l) = self.w_scale.storage_and_layout();
        let (Storage::Cuda(wc), Storage::Cuda(wsc)) = (&*ws_s, &*wss_s) else {
            bail!("adaln_nvfp4_linear requires CUDA weights");
        };
        let n = ws_l.dims()[0];
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
        let (shp, _gsh) = bf16_ptr(s_sh, l_sh, &stream)?;
        let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
        let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;

        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_adaln_nvfp4_linear_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_adaln_nvfp4_linear_bf16(
                    xp as *const c_void,
                    scp as *const c_void,
                    shp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    self.scale_2,
                    op as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    n as i32,
                    self.k as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_adaln_nvfp4_linear_bf16 failed with error code {rc}");
        }

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m, n])))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let (g, k) = scale.dims2()?;
    let s = x.elem_count() / (g * k);
    let x = x.contiguous()?;
    let scale = scale.contiguous()?;
    let shift = shift.contiguous()?;
    let y2 = x.apply_op3_no_bwd(
        &scale,
        &shift,
        &AdalnNvfp4LinearOp {
            w_fp4,
            w_scale: w_scale_blocked,
            scale_2: w_scale_2,
            g,
            s,
            k,
            eps,
        },
    )?;
    let n = y2.dims()[1];
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    y2.reshape(out_dims)
}

struct AdalnNvfp4LinearPackedOp<'a> {
    w_fp4: &'a Tensor,
    w_scale: &'a Tensor,
    scale_2: f32,
    g: usize,
    s: usize,
    k: usize,
    mod_stride: usize,
    eps: f32,
}

impl CustomOp2 for AdalnNvfp4LinearPackedOp<'_> {
    fn name(&self) -> &'static str {
        "anima_adaln_nvfp4_linear_packed_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_adaln_nvfp4_linear_packed_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_m: &CudaStorage,
        l_m: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let m = self.g * self.s;
        let (ws_s, ws_l) = self.w_fp4.storage_and_layout();
        let (wss_s, wss_l) = self.w_scale.storage_and_layout();
        let (Storage::Cuda(wc), Storage::Cuda(wsc)) = (&*ws_s, &*wss_s) else {
            bail!("adaln_nvfp4_linear_packed requires CUDA weights");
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
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_adaln_nvfp4_linear_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_adaln_nvfp4_linear_packed_bf16(
                    xp as *const c_void,
                    mp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    self.scale_2,
                    op as *mut c_void,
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
            bail!("anima_adaln_nvfp4_linear_packed_bf16 failed with error code {rc}");
        }

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m, n])))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let x_dims = x.dims();
    let k = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    if g == 0 || k == 0 || mod_stride < 2 * k {
        bail!(
            "adaln_nvfp4_linear_packed shape mismatch: x={:?}, mod_sum={:?}",
            x.shape(),
            mod_sum.shape()
        );
    }
    let s = x.elem_count() / (g * k);
    let x = x.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    let y2 = x.apply_op2_no_bwd(
        &mod_sum,
        &AdalnNvfp4LinearPackedOp {
            w_fp4,
            w_scale: w_scale_blocked,
            scale_2: w_scale_2,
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


struct ResidualGateAdalnNvfp4LinearPackedOp<'a> {
    mod_next: &'a Tensor,
    w_fp4: &'a Tensor,
    w_scale: &'a Tensor,
    scale_2: f32,
    g: usize,
    s: usize,
    k: usize,
    mod_prev_stride: usize,
    mod_next_stride: usize,
    eps: f32,
}

impl CustomOp3 for ResidualGateAdalnNvfp4LinearPackedOp<'_> {
    fn name(&self) -> &'static str {
        "anima_residual_gate_adaln_nvfp4_linear_packed_bf16"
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
        bail!("anima_residual_gate_adaln_nvfp4_linear_packed_bf16 is CUDA-only")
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
        let (ws_s, ws_l) = self.w_fp4.storage_and_layout();
        let (wss_s, wss_l) = self.w_scale.storage_and_layout();
        let (Storage::Cuda(mnc), Storage::Cuda(wc), Storage::Cuda(wsc)) =
            (&*mn_s, &*ws_s, &*wss_s)
        else {
            bail!("residual_gate_adaln_nvfp4_linear_packed requires CUDA tensors");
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
            // SAFETY: All device pointers passed to `anima_residual_gate_adaln_nvfp4_linear_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_residual_gate_adaln_nvfp4_linear_packed_bf16(
                    xp as *const c_void,
                    yp as *const c_void,
                    mpp as *const c_void,
                    mnp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    self.scale_2,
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
                "anima_residual_gate_adaln_nvfp4_linear_packed_bf16 failed with error code {rc}"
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
pub fn residual_gate_adaln_nvfp4_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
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
            "residual_gate_adaln_nvfp4_linear_packed shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
            x.shape(),
            y.shape(),
            mod_prev.shape(),
            mod_next.shape()
        );
    }
    let s = total / (g * k);
    let m = g * s;
    let n = w_fp4.dims()[0];
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let mod_prev = mod_prev.contiguous()?;
    let mod_next = mod_next.contiguous()?;
    let packed = x.apply_op3_no_bwd(
        &y,
        &mod_prev,
        &ResidualGateAdalnNvfp4LinearPackedOp {
            mod_next: &mod_next,
            w_fp4,
            w_scale: w_scale_blocked,
            scale_2: w_scale_2,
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

