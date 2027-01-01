use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CpuStorage, CudaStorage, CustomOp3, Layout, Result, Shape, Tensor, bail};
use half::bf16;

use super::bf16_ptr;
use super::cutile_fa_aot::{
    cutile_fa_aot_bhsd_bf16, cutile_fa_aot_bshd_bf16, cutile_fa_aot_bshd_strided_v_bf16,
    cutile_fa_aot_supported,
};
use super::ffi::*;

struct FlashAttnOp {
    scale: f32,
    is_causal: bool,
}

impl CustomOp3 for FlashAttnOp {
    fn name(&self) -> &'static str {
        "anima_flash_attn_bf16"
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
        bail!("anima_flash_attn_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_q: &CudaStorage,
        l_q: &Layout,
        s_k: &CudaStorage,
        l_k: &Layout,
        s_v: &CudaStorage,
        l_v: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (b, h, sq, d) = l_q.shape().dims4()?;
        let (_bk, _hk, sk, _dk) = l_k.shape().dims4()?;
        let dev = s_q.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(b * h * sq * d) }?;

        let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
        let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
        let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_flash_attn_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_flash_attn_bf16(
                    qp as *const c_void,
                    kp as *const c_void,
                    vp as *const c_void,
                    op as *mut c_void,
                    b as i32,
                    h as i32,
                    sq as i32,
                    sk as i32,
                    d as i32,
                    self.scale,
                    i32::from(self.is_causal),
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_flash_attn_bf16 failed with error code {rc} (D={d})");
        }

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[b, h, sq, d])))
    }
}

fn repeat_kv_heads_bhsd(x: &Tensor, repeat: usize) -> Result<Tensor> {
    if repeat == 1 {
        return Ok(x.clone());
    }
    let (b, h_k, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .broadcast_as((b, h_k, repeat, s, d))?
        .contiguous()?
        .reshape((b, h_k * repeat, s, d))
}

pub fn flash_attn_fa2_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    if cutile_fa_aot_supported(q.device()) {
        return cutile_fa_aot_bhsd_bf16(q, k, v, scale, is_causal);
    }
    let (_b, h, _sq, _d) = q.dims4()?;
    let (_bk, h_k, _sk, _dk) = k.dims4()?;
    if h_k == 0 || !h.is_multiple_of(h_k) {
        bail!("flash_attn_fa2_bf16 invalid head counts: h={h}, h_k={h_k}");
    }
    let repeat = h / h_k;
    let k = repeat_kv_heads_bhsd(k, repeat)?;
    let v = repeat_kv_heads_bhsd(v, repeat)?;
    flash_attn_bf16(q, &k, &v, scale, is_causal)
}

pub fn flash_attn_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    q.apply_op3_no_bwd(&k, &v, &FlashAttnOp { scale, is_causal })
}

pub fn flash_attn_fa2_bshd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    if cutile_fa_aot_supported(q.device()) {
        return cutile_fa_aot_bshd_bf16(q, k, v, scale, is_causal);
    }
    let qt = q.transpose(1, 2)?.contiguous()?;
    let kt = k.transpose(1, 2)?.contiguous()?;
    let vt = v.transpose(1, 2)?.contiguous()?;
    flash_attn_fa2_bf16(&qt, &kt, &vt, scale, is_causal)?
        .transpose(1, 2)?
        .contiguous()
}

pub fn flash_attn_fa2_bshd_strided_v(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    if cutile_fa_aot_supported(q.device()) {
        return cutile_fa_aot_bshd_strided_v_bf16(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        );
    }
    let (b, sk, h_k, d) = k.dims4()?;
    let v = v_packed
        .narrow(2, v_col_offset, h_k * d)?
        .contiguous()?
        .reshape((b, sk, h_k, d))?;
    flash_attn_fa2_bshd(q, k, &v, scale, is_causal)
}

struct Sage2ppBshdAttnOp {
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
}

impl CustomOp3 for Sage2ppBshdAttnOp {
    fn name(&self) -> &'static str {
        "anima_sage2pp_bshd_bf16"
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
        bail!("anima_sage2pp_bshd_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_q: &CudaStorage,
        l_q: &Layout,
        s_k: &CudaStorage,
        l_k: &Layout,
        s_v: &CudaStorage,
        l_v: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (b, sq, h, d) = l_q.shape().dims4()?;
        let (bk, sk, h_k, dk) = l_k.shape().dims4()?;
        if bk != b || dk != d || h_k == 0 || h % h_k != 0 || (d != 64 && d != 128) {
            bail!(
                "anima_sage2pp_bshd_bf16 invalid shapes: q={:?}, k={:?}, v={:?}",
                l_q.shape(),
                l_k.shape(),
                l_v.shape()
            );
        }
        let dev = s_q.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(b * sq * h * d) }?;
        let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
        let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
        let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_sage2pp_bshd_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_sage2pp_bshd_bf16(
                    qp as *const c_void,
                    kp as *const c_void,
                    vp as *const c_void,
                    op as *mut c_void,
                    b as i32,
                    sq as i32,
                    sk as i32,
                    h as i32,
                    h_k as i32,
                    d as i32,
                    self.v_row_stride as i32,
                    self.v_col_offset as i32,
                    self.scale,
                    i32::from(self.is_causal),
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_sage2pp_bshd_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[b, sq, h, d])))
    }
}

pub fn sage2pp_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (_b, _sk, h_k, d) = k.dims4()?;
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    q.apply_op3_no_bwd(
        &k,
        &v,
        &Sage2ppBshdAttnOp {
            v_row_stride: h_k * d,
            v_col_offset: 0,
            scale,
            is_causal,
        },
    )
}

pub fn sage2pp_bshd_strided_v_bf16(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v_packed = v_packed.contiguous()?;
    q.apply_op3_no_bwd(
        &k,
        &v_packed,
        &Sage2ppBshdAttnOp {
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        },
    )
}
