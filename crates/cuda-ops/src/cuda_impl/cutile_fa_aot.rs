use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::{Mutex, OnceLock};

use candle_core::cuda_backend::cudarc::driver::{CudaStream, DevicePtr, result, sys};
use candle_core::{Device, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::bf16_ptr;
use super::cutile_fa_cubins::{FaArch, FaLayout, lookup_cubin};

const AOT_BM: usize = 64;
const AOT_BN: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KernelKey {
    device_ordinal: usize,
    arch: FaArch,
    layout: FaLayout,
    d: usize,
    is_causal: bool,
    even_k: bool,
}

struct LoadedKernel {
    _module: sys::CUmodule,
    func: sys::CUfunction,
}

// SAFETY: CUDA driver module/function handles are process-lifetime context-bound objects;
// callers always bind the device context before launching via `cuLaunchKernel`.
unsafe impl Send for LoadedKernel {}

fn get_or_load_kernel(stream: &CudaStream, key: KernelKey) -> Result<sys::CUfunction> {
    static CACHE: OnceLock<Mutex<HashMap<KernelKey, LoadedKernel>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(loaded) = guard.get(&key) {
        return Ok(loaded.func);
    }

    let (cubin, entry_name) = lookup_cubin(key.arch, key.layout, key.d, key.is_causal, key.even_k)?;
    stream
        .context()
        .bind_to_thread()
        .map_err(|e| candle_core::Error::Msg(format!("cutile_fa_aot bind_to_thread: {e}")))?;
    // SAFETY: `cubin` is an embedded, complete ELF cubin image produced by `tileiras` for this SM.
    let module = unsafe { result::module::load_data(cubin.as_ptr().cast::<c_void>()) }
        .map_err(|e| candle_core::Error::Msg(format!("cutile_fa_aot load_data: {e}")))?;
    let cname = CString::new(entry_name)
        .map_err(|e| candle_core::Error::Msg(format!("cutile_fa_aot CString: {e}")))?;
    // SAFETY: `module` was just successfully loaded into the currently bound CUDA context.
    let func = unsafe { result::module::get_function(module, cname) }
        .map_err(|e| candle_core::Error::Msg(format!("cutile_fa_aot get_function: {e}")))?;
    guard.insert(
        key,
        LoadedKernel {
            _module: module,
            func,
        },
    );
    Ok(func)
}

fn stream_arch(stream: &CudaStream) -> Result<FaArch> {
    let cc = stream
        .context()
        .compute_capability()
        .map_err(|e| candle_core::Error::Msg(format!("compute_capability failed: {e}")))?;
    FaArch::from_cc(cc).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "cutile_fa_aot has no embedded cubin for sm_{}{}",
            cc.0, cc.1
        ))
    })
}

pub fn cutile_fa_aot_supported(dev: &Device) -> bool {
    let Ok(cuda_dev) = dev.as_cuda_device() else {
        return false;
    };
    cuda_dev
        .cuda_stream()
        .context()
        .compute_capability()
        .is_ok_and(|cc| FaArch::from_cc(cc).is_some())
}

#[allow(clippy::too_many_arguments)]
fn launch_bshd_common(
    stream: &CudaStream,
    qp: u64,
    kp: u64,
    vp: u64,
    op: u64,
    b: usize,
    sq: usize,
    sk: usize,
    h: usize,
    h_k: usize,
    d: usize,
    v_row_stride: usize,
    scale: f32,
    is_causal: bool,
) -> Result<()> {
    let key = KernelKey {
        device_ordinal: stream.context().ordinal(),
        arch: stream_arch(stream)?,
        layout: FaLayout::Bshd,
        d,
        is_causal,
        even_k: sk.is_multiple_of(AOT_BN),
    };
    let func = get_or_load_kernel(stream, key)?;

    let mut q_ptr = qp;
    let mut k_ptr = kp;
    let mut v_ptr = vp;
    let mut o_ptr = op;
    let q_row = (h * d) as i32;
    let k_row = (h_k * d) as i32;
    let v_row = v_row_stride as i32;
    let d_i = d as i32;
    let mut o_shape = [b as i32, sq as i32, q_row];
    let mut o_strides = [sq as i32 * q_row, q_row, 1i32];
    let mut p_shape = [1i32, AOT_BM as i32, d_i];
    let mut p_strides = o_strides;
    let mut q_shape = [b as i32, h as i32, sq as i32, d_i];
    let mut q_strides = [sq as i32 * q_row, d_i, q_row, 1i32];
    let mut k_shape = [b as i32, h_k as i32, sk as i32, d_i];
    let mut k_strides = [sk as i32 * k_row, d_i, k_row, 1i32];
    let mut v_shape = [b as i32, h_k as i32, sk as i32, d_i];
    let mut v_strides = [sk as i32 * v_row, d_i, v_row, 1i32];
    let mut scale_arg = scale;
    let mut gqa_arg = (h / h_k) as i32;

    let mut params: [*mut c_void; 37] = [
        (&mut o_ptr as *mut u64).cast(),
        (&mut o_shape[0] as *mut i32).cast(),
        (&mut o_shape[1] as *mut i32).cast(),
        (&mut o_shape[2] as *mut i32).cast(),
        (&mut o_strides[0] as *mut i32).cast(),
        (&mut o_strides[1] as *mut i32).cast(),
        (&mut o_strides[2] as *mut i32).cast(),
        (&mut p_shape[0] as *mut i32).cast(),
        (&mut p_shape[1] as *mut i32).cast(),
        (&mut p_shape[2] as *mut i32).cast(),
        (&mut p_strides[0] as *mut i32).cast(),
        (&mut p_strides[1] as *mut i32).cast(),
        (&mut p_strides[2] as *mut i32).cast(),
        (&mut q_ptr as *mut u64).cast(),
        (&mut q_shape[0] as *mut i32).cast(),
        (&mut q_shape[1] as *mut i32).cast(),
        (&mut q_shape[2] as *mut i32).cast(),
        (&mut q_shape[3] as *mut i32).cast(),
        (&mut q_strides[0] as *mut i32).cast(),
        (&mut q_strides[1] as *mut i32).cast(),
        (&mut q_strides[2] as *mut i32).cast(),
        (&mut q_strides[3] as *mut i32).cast(),
        (&mut k_ptr as *mut u64).cast(),
        (&mut k_shape[0] as *mut i32).cast(),
        (&mut k_shape[1] as *mut i32).cast(),
        (&mut k_shape[2] as *mut i32).cast(),
        (&mut k_shape[3] as *mut i32).cast(),
        (&mut k_strides[0] as *mut i32).cast(),
        (&mut k_strides[1] as *mut i32).cast(),
        (&mut k_strides[2] as *mut i32).cast(),
        (&mut k_strides[3] as *mut i32).cast(),
        (&mut v_ptr as *mut u64).cast(),
        (&mut v_shape[0] as *mut i32).cast(),
        (&mut v_shape[1] as *mut i32).cast(),
        (&mut v_shape[2] as *mut i32).cast(),
        (&mut v_shape[3] as *mut i32).cast(),
        (&mut v_strides[0] as *mut i32).cast(),
    ];
    let mut full_params = Vec::with_capacity(42);
    full_params.extend_from_slice(&params);
    full_params.push((&mut v_strides[1] as *mut i32).cast());
    full_params.push((&mut v_strides[2] as *mut i32).cast());
    full_params.push((&mut v_strides[3] as *mut i32).cast());
    full_params.push((&mut scale_arg as *mut f32).cast());
    full_params.push((&mut gqa_arg as *mut i32).cast());
    let _ = &mut params;

    let grid = (b as u32, sq.div_ceil(AOT_BM) as u32, h as u32);
    // SAFETY: All pointers in `full_params` live until `launch_kernel` returns, and the Tile IR
    // ABI order, grid, and block_dim `(1, 1, 1)` match `fmha_bshd_bf16_entry`.
    unsafe {
        result::launch_kernel(
            func,
            grid,
            (1, 1, 1),
            0,
            stream.cu_stream(),
            &mut full_params,
        )
    }
    .map_err(|e| candle_core::Error::Msg(format!("cutile_fa_aot BSHD launch failed: {e}")))
}

#[allow(clippy::too_many_arguments)]
fn launch_bhsd_common(
    stream: &CudaStream,
    qp: u64,
    kp: u64,
    vp: u64,
    op: u64,
    b: usize,
    h: usize,
    h_k: usize,
    sq: usize,
    sk: usize,
    d: usize,
    scale: f32,
    is_causal: bool,
) -> Result<()> {
    let key = KernelKey {
        device_ordinal: stream.context().ordinal(),
        arch: stream_arch(stream)?,
        layout: FaLayout::Bhsd,
        d,
        is_causal,
        even_k: sk.is_multiple_of(AOT_BN),
    };
    let func = get_or_load_kernel(stream, key)?;

    let mut q_ptr = qp;
    let mut k_ptr = kp;
    let mut v_ptr = vp;
    let mut o_ptr = op;
    let d_i = d as i32;
    let mut o_shape = [(b * h) as i32, sq as i32, d_i];
    let mut o_strides = [sq as i32 * d_i, d_i, 1i32];
    let mut p_shape = [1i32, AOT_BM as i32, d_i];
    let mut p_strides = o_strides;
    let mut q_shape = [b as i32, h as i32, sq as i32, d_i];
    let mut q_strides = [(h * sq * d) as i32, (sq * d) as i32, d_i, 1i32];
    let mut k_shape = [b as i32, h_k as i32, sk as i32, d_i];
    let mut k_strides = [(h_k * sk * d) as i32, (sk * d) as i32, d_i, 1i32];
    let mut v_shape = k_shape;
    let mut v_strides = k_strides;
    let mut scale_arg = scale;
    let mut num_q_heads_arg = h as i32;
    let mut gqa_arg = (h / h_k) as i32;

    let mut params: Vec<*mut c_void> = vec![
        (&mut o_ptr as *mut u64).cast(),
        (&mut o_shape[0] as *mut i32).cast(),
        (&mut o_shape[1] as *mut i32).cast(),
        (&mut o_shape[2] as *mut i32).cast(),
        (&mut o_strides[0] as *mut i32).cast(),
        (&mut o_strides[1] as *mut i32).cast(),
        (&mut o_strides[2] as *mut i32).cast(),
        (&mut p_shape[0] as *mut i32).cast(),
        (&mut p_shape[1] as *mut i32).cast(),
        (&mut p_shape[2] as *mut i32).cast(),
        (&mut p_strides[0] as *mut i32).cast(),
        (&mut p_strides[1] as *mut i32).cast(),
        (&mut p_strides[2] as *mut i32).cast(),
        (&mut q_ptr as *mut u64).cast(),
        (&mut q_shape[0] as *mut i32).cast(),
        (&mut q_shape[1] as *mut i32).cast(),
        (&mut q_shape[2] as *mut i32).cast(),
        (&mut q_shape[3] as *mut i32).cast(),
        (&mut q_strides[0] as *mut i32).cast(),
        (&mut q_strides[1] as *mut i32).cast(),
        (&mut q_strides[2] as *mut i32).cast(),
        (&mut q_strides[3] as *mut i32).cast(),
        (&mut k_ptr as *mut u64).cast(),
        (&mut k_shape[0] as *mut i32).cast(),
        (&mut k_shape[1] as *mut i32).cast(),
        (&mut k_shape[2] as *mut i32).cast(),
        (&mut k_shape[3] as *mut i32).cast(),
        (&mut k_strides[0] as *mut i32).cast(),
        (&mut k_strides[1] as *mut i32).cast(),
        (&mut k_strides[2] as *mut i32).cast(),
        (&mut k_strides[3] as *mut i32).cast(),
        (&mut v_ptr as *mut u64).cast(),
        (&mut v_shape[0] as *mut i32).cast(),
        (&mut v_shape[1] as *mut i32).cast(),
        (&mut v_shape[2] as *mut i32).cast(),
        (&mut v_shape[3] as *mut i32).cast(),
        (&mut v_strides[0] as *mut i32).cast(),
        (&mut v_strides[1] as *mut i32).cast(),
        (&mut v_strides[2] as *mut i32).cast(),
        (&mut v_strides[3] as *mut i32).cast(),
        (&mut scale_arg as *mut f32).cast(),
        (&mut num_q_heads_arg as *mut i32).cast(),
        (&mut gqa_arg as *mut i32).cast(),
    ];

    let grid = ((b * h) as u32, sq.div_ceil(AOT_BM) as u32, 1u32);
    // SAFETY: All pointers in `params` live until `launch_kernel` returns, and the Tile IR
    // ABI order, grid, and block_dim `(1, 1, 1)` match `fmha_bhsd_bf16_entry`.
    unsafe { result::launch_kernel(func, grid, (1, 1, 1), 0, stream.cu_stream(), &mut params) }
        .map_err(|e| candle_core::Error::Msg(format!("cutile_fa_aot BHSD launch failed: {e}")))
}

fn cutile_fa_aot_bshd_impl(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
    v_strided: Option<(usize, usize)>,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let (b, sq, h, d) = q.dims4()?;
    let (bk, sk, h_k, dk) = k.dims4()?;
    if bk != b || dk != d || h_k == 0 || !h.is_multiple_of(h_k) || (d != 64 && d != 128) {
        bail!(
            "cutile_fa_aot_bshd invalid shapes: q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        );
    }
    let (v_row_stride, v_col_offset) = match v_strided {
        None => {
            let (bv, sv, h_v, dv) = v.dims4()?;
            if bv != b || sv != sk || h_v != h_k || dv != d {
                bail!("cutile_fa_aot_bshd v shape mismatch: {:?}", v.shape());
            }
            (h_k * d, 0)
        }
        Some((stride, offset)) => {
            if !offset.is_multiple_of(8) || !stride.is_multiple_of(8) {
                bail!(
                    "cutile_fa_aot_bshd_strided_v requires 16-byte aligned V (offset={offset}, stride={stride})"
                );
            }
            (stride, offset)
        }
    };
    let (sq_s, lq) = q.storage_and_layout();
    let (sk_s, lk) = k.storage_and_layout();
    let (sv_s, lv) = v.storage_and_layout();
    let (Storage::Cuda(s_q), Storage::Cuda(s_k), Storage::Cuda(s_v)) = (&*sq_s, &*sk_s, &*sv_s)
    else {
        bail!("cutile_fa_aot_bshd_bf16 is CUDA-only");
    };
    let dev = s_q.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully overwritten by `fmha_bshd_bf16_entry` before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * sq * h * d) }?;
    let (qp, _gq) = bf16_ptr(s_q, lq, &stream)?;
    let (kp, _gk) = bf16_ptr(s_k, lk, &stream)?;
    let (vp_base, _gv) = bf16_ptr(s_v, lv, &stream)?;
    let vp = vp_base + (v_col_offset * 2) as u64;
    {
        let (op, _go) = out_slice.device_ptr(&stream);
        launch_bshd_common(
            &stream,
            qp,
            kp,
            vp,
            op,
            b,
            sq,
            sk,
            h,
            h_k,
            d,
            v_row_stride,
            scale,
            is_causal,
        )?;
    }
    Ok(super::bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, sq, h, d]),
    ))
}

pub fn cutile_fa_aot_bhsd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let (b, h, sq, d) = q.dims4()?;
    let (bk, h_k, sk, dk) = k.dims4()?;
    let (bv, h_v, sv, dv) = v.dims4()?;
    if bk != b || bv != b || sv != sk || h_v != h_k || dk != d || dv != d {
        bail!(
            "cutile_fa_aot_bhsd shape mismatch: q={:?}, k={:?}, v={:?}",
            q.shape(),
            k.shape(),
            v.shape()
        );
    }
    if h_k == 0 || !h.is_multiple_of(h_k) || (d != 64 && d != 128) {
        bail!("cutile_fa_aot_bhsd invalid heads/dim: h={h}, h_k={h_k}, d={d}");
    }
    let (sq_s, lq) = q.storage_and_layout();
    let (sk_s, lk) = k.storage_and_layout();
    let (sv_s, lv) = v.storage_and_layout();
    let (Storage::Cuda(s_q), Storage::Cuda(s_k), Storage::Cuda(s_v)) = (&*sq_s, &*sk_s, &*sv_s)
    else {
        bail!("cutile_fa_aot_bhsd_bf16 is CUDA-only");
    };
    let dev = s_q.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully overwritten by `fmha_bhsd_bf16_entry` before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * h * sq * d) }?;
    let (qp, _gq) = bf16_ptr(s_q, lq, &stream)?;
    let (kp, _gk) = bf16_ptr(s_k, lk, &stream)?;
    let (vp, _gv) = bf16_ptr(s_v, lv, &stream)?;
    {
        let (op, _go) = out_slice.device_ptr(&stream);
        launch_bhsd_common(
            &stream, qp, kp, vp, op, b, h, h_k, sq, sk, d, scale, is_causal,
        )?;
    }
    Ok(super::bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, h, sq, d]),
    ))
}

pub fn cutile_fa_aot_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    cutile_fa_aot_bshd_impl(q, k, v, scale, is_causal, None)
}

pub fn cutile_fa_aot_bshd_strided_v_bf16(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    cutile_fa_aot_bshd_impl(
        q,
        k,
        v_packed,
        scale,
        is_causal,
        Some((v_row_stride, v_col_offset)),
    )
}
