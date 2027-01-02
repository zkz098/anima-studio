use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp3, DType, Layout, Result, Shape, Storage, Tensor, bail,
};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, f32_ptr, u8_ptr};

fn ensure_f32_contig(t: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::F32 {
        t.contiguous()
    } else {
        t.to_dtype(DType::F32)?.contiguous()
    }
}

struct MossAdalnInt8LinearOp<'a> {
    norm_w: &'a Tensor,
    w_u8: &'a Tensor,
    w_scale: &'a Tensor,
    b: usize,
    s: usize,
    d: usize,
    n: usize,
    convrot_groupsize: usize,
    eps: f32,
}

impl CustomOp3 for MossAdalnInt8LinearOp<'_> {
    fn name(&self) -> &'static str {
        "anima_moss_adaln_int8_convrot_linear_bf16"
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
        bail!("anima_moss_adaln_int8_convrot_linear_bf16 is CUDA-only")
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
        let (nws, nwl) = self.norm_w.storage_and_layout();
        let (ws, wl) = self.w_u8.storage_and_layout();
        let (ss, sl) = self.w_scale.storage_and_layout();
        let (Storage::Cuda(nwc), Storage::Cuda(wc), Storage::Cuda(sc)) = (&*nws, &*ws, &*ss) else {
            bail!("moss_adaln_int8_convrot_linear_bf16 requires CUDA tensors");
        };
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel sequence before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.n) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (nwp, _gnw) = bf16_ptr(nwc, nwl, &stream)?;
        let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
        let (shp, _gsh) = bf16_ptr(s_sh, l_sh, &stream)?;
        let (wp, _gw) = u8_ptr(wc, wl, &stream)?;
        let (wsp, _gws) = f32_ptr(sc, sl, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_moss_adaln_int8_convrot_linear_bf16(
                    xp as *const c_void,
                    nwp as *const c_void,
                    scp as *const c_void,
                    shp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    op as *mut c_void,
                    self.b as i32,
                    self.s as i32,
                    self.d as i32,
                    self.n as i32,
                    sl.shape().elem_count() as i32,
                    self.convrot_groupsize as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_moss_adaln_int8_convrot_linear_bf16 failed with error code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[self.b, self.s, self.n]),
        ))
    }
}

/// Fused Modulated RMSNorm + ConvRot-256 + INT8 quant + `cublasLt` INT8 GEMM + dual-scale BF16.
#[allow(clippy::too_many_arguments)]
pub fn moss_adaln_int8_convrot_linear_bf16(
    x: &Tensor,
    norm_w: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let (n, kw) = w_u8.dims2()?;
    if d != kw {
        bail!("moss_adaln_int8_convrot_linear_bf16 K mismatch: x={d}, w={kw}");
    }
    let xc = x.contiguous()?;
    let nwc = norm_w.reshape((d,))?.contiguous()?;
    let sc_c = scale.reshape((b, d))?.contiguous()?;
    let sh_c = shift.reshape((b, d))?.contiguous()?;
    let wc = w_u8.contiguous()?;
    let wsc = ensure_f32_contig(w_scale)?;
    xc.apply_op3_no_bwd(
        &sc_c,
        &sh_c,
        &MossAdalnInt8LinearOp {
            norm_w: &nwc,
            w_u8: &wc,
            w_scale: &wsc,
            b,
            s,
            d,
            n,
            convrot_groupsize,
            eps,
        },
    )
}

struct MossInt8LinearResGateOp<'a> {
    w_u8: &'a Tensor,
    w_scale: &'a Tensor,
    b: usize,
    s: usize,
    k: usize,
    n: usize,
    convrot_groupsize: usize,
}

impl CustomOp3 for MossInt8LinearResGateOp<'_> {
    fn name(&self) -> &'static str {
        "anima_moss_int8_convrot_linear_res_gate_bf16"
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
        bail!("anima_moss_int8_convrot_linear_res_gate_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_res: &CudaStorage,
        l_res: &Layout,
        s_gate: &CudaStorage,
        l_gate: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (ws, wl) = self.w_u8.storage_and_layout();
        let (ss, sl) = self.w_scale.storage_and_layout();
        let (Storage::Cuda(wc), Storage::Cuda(sc)) = (&*ws, &*ss) else {
            bail!("moss_int8_convrot_linear_res_gate_bf16 requires CUDA tensors");
        };
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel sequence before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.n) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (rp, _gr) = bf16_ptr(s_res, l_res, &stream)?;
        let (gp, _gg) = bf16_ptr(s_gate, l_gate, &stream)?;
        let (wp, _gw) = u8_ptr(wc, wl, &stream)?;
        let (wsp, _gws) = f32_ptr(sc, sl, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_moss_int8_convrot_linear_res_gate_bf16(
                    xp as *const c_void,
                    rp as *const c_void,
                    gp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    op as *mut c_void,
                    self.b as i32,
                    self.s as i32,
                    self.k as i32,
                    self.n as i32,
                    sl.shape().elem_count() as i32,
                    self.convrot_groupsize as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_moss_int8_convrot_linear_res_gate_bf16 failed with error code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[self.b, self.s, self.n]),
        ))
    }
}

/// Fused ConvRot-256 + INT8 quant + `cublasLt` INT8 GEMM + dual-scale + residual gate add.
#[allow(clippy::too_many_arguments)]
pub fn moss_int8_convrot_linear_res_gate_bf16(
    x_in: &Tensor,
    res: &Tensor,
    gate: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    let (b, s, k) = x_in.dims3()?;
    let (n, kw) = w_u8.dims2()?;
    if k != kw || res.dims() != [b, s, n] {
        bail!(
            "moss_int8_convrot_linear_res_gate_bf16 shape mismatch: x_in={:?}, res={:?}, w={:?}",
            x_in.dims(),
            res.dims(),
            w_u8.dims()
        );
    }
    let xc = x_in.contiguous()?;
    let rc = res.contiguous()?;
    let gc = gate.reshape((b, n))?.contiguous()?;
    let wc = w_u8.contiguous()?;
    let wsc = ensure_f32_contig(w_scale)?;
    xc.apply_op3_no_bwd(
        &rc,
        &gc,
        &MossInt8LinearResGateOp {
            w_u8: &wc,
            w_scale: &wsc,
            b,
            s,
            k,
            n,
            convrot_groupsize,
        },
    )
}

struct MossFfnInt8ResGateOp<'a> {
    norm_w: &'a Tensor,
    gate: &'a Tensor,
    w_up_u8: &'a Tensor,
    w_up_scale: &'a Tensor,
    up_gs: usize,
    w_down_u8: &'a Tensor,
    w_down_scale: &'a Tensor,
    down_gs: usize,
    b: usize,
    s: usize,
    d: usize,
    ffn_dim: usize,
    eps: f32,
}

impl CustomOp3 for MossFfnInt8ResGateOp<'_> {
    fn name(&self) -> &'static str {
        "anima_moss_ffn_int8_res_gate_bf16"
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
        bail!("anima_moss_ffn_int8_res_gate_bf16 is CUDA-only")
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
        let (nws, nwl) = self.norm_w.storage_and_layout();
        let (gs, gl) = self.gate.storage_and_layout();
        let (wus, wul) = self.w_up_u8.storage_and_layout();
        let (wuss, wusl) = self.w_up_scale.storage_and_layout();
        let (wds, wdl) = self.w_down_u8.storage_and_layout();
        let (wdss, wdsl) = self.w_down_scale.storage_and_layout();
        let (
            Storage::Cuda(nwc),
            Storage::Cuda(gc),
            Storage::Cuda(wuc),
            Storage::Cuda(wusc),
            Storage::Cuda(wdc),
            Storage::Cuda(wdsc),
        ) = (&*nws, &*gs, &*wus, &*wuss, &*wds, &*wdss)
        else {
            bail!("moss_ffn_int8_res_gate_bf16 requires CUDA tensors");
        };
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel sequence before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (nwp, _gnw) = bf16_ptr(nwc, nwl, &stream)?;
        let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
        let (shp, _gsh) = bf16_ptr(s_sh, l_sh, &stream)?;
        let (gp, _gg) = bf16_ptr(gc, gl, &stream)?;
        let (wup, _gwu) = u8_ptr(wuc, wul, &stream)?;
        let (wusp, _gwus) = f32_ptr(wusc, wusl, &stream)?;
        let (wdp, _gwd) = u8_ptr(wdc, wdl, &stream)?;
        let (wdsp, _gwds) = f32_ptr(wdsc, wdsl, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_moss_ffn_int8_res_gate_bf16(
                    xp as *const c_void,
                    nwp as *const c_void,
                    scp as *const c_void,
                    shp as *const c_void,
                    gp as *const c_void,
                    wup as *const c_void,
                    wusp as *const c_void,
                    wusl.shape().elem_count() as i32,
                    self.up_gs as i32,
                    wdp as *const c_void,
                    wdsp as *const c_void,
                    wdsl.shape().elem_count() as i32,
                    self.down_gs as i32,
                    op as *mut c_void,
                    self.b as i32,
                    self.s as i32,
                    self.d as i32,
                    self.ffn_dim as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_moss_ffn_int8_res_gate_bf16 failed with error code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[self.b, self.s, self.d]),
        ))
    }
}

/// Full fused MOSS FFN super-op:
/// `norm2 -> ConvRot -> INT8 -> ffn_up_gate(INT32) -> SiTU -> ConvRot -> INT8 -> ffn_down(INT32) -> res_gate`.
#[allow(clippy::too_many_arguments)]
pub fn moss_ffn_int8_res_gate_bf16(
    x: &Tensor,
    norm_w: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    gate: &Tensor,
    w_up_u8: &Tensor,
    w_up_scale: &Tensor,
    up_convrot_groupsize: usize,
    w_down_u8: &Tensor,
    w_down_scale: &Tensor,
    down_convrot_groupsize: usize,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let (two_ffn, d_up) = w_up_u8.dims2()?;
    let (d_dn, ffn_dim) = w_down_u8.dims2()?;
    if d_up != d || d_dn != d || two_ffn != 2 * ffn_dim {
        bail!(
            "moss_ffn_int8_res_gate_bf16 shape mismatch: x={:?}, w_up={:?}, w_down={:?}",
            x.dims(),
            w_up_u8.dims(),
            w_down_u8.dims()
        );
    }
    let xc = x.contiguous()?;
    let nwc = norm_w.reshape((d,))?.contiguous()?;
    let sc_c = scale.reshape((b, d))?.contiguous()?;
    let sh_c = shift.reshape((b, d))?.contiguous()?;
    let gc = gate.reshape((b, d))?.contiguous()?;
    let wuc = w_up_u8.contiguous()?;
    let wusc = ensure_f32_contig(w_up_scale)?;
    let wdc = w_down_u8.contiguous()?;
    let wdsc = ensure_f32_contig(w_down_scale)?;
    xc.apply_op3_no_bwd(
        &sc_c,
        &sh_c,
        &MossFfnInt8ResGateOp {
            norm_w: &nwc,
            gate: &gc,
            w_up_u8: &wuc,
            w_up_scale: &wusc,
            up_gs: up_convrot_groupsize,
            w_down_u8: &wdc,
            w_down_scale: &wdsc,
            down_gs: down_convrot_groupsize,
            b,
            s,
            d,
            ffn_dim,
            eps,
        },
    )
}
