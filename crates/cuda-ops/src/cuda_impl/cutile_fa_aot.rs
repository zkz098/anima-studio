use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::{Mutex, OnceLock};

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::{CudaStream, DevicePtr, result, sys};
use candle_core::{
    CpuStorage, CudaStorage, CustomOp3, Device, Layout, Result, Shape, Tensor, bail,
};
use half::bf16;

use super::bf16_ptr;

const AOT_BM: usize = 64;
const AOT_BN: usize = 64;

const BSHD_D64_C0_E0: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d64_c0_e0.cubin");
const BSHD_D64_C0_E1: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d64_c0_e1.cubin");
const BSHD_D64_C1_E0: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d64_c1_e0.cubin");
const BSHD_D64_C1_E1: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d64_c1_e1.cubin");
const BSHD_D128_C0_E0: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d128_c0_e0.cubin");
const BSHD_D128_C0_E1: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d128_c0_e1.cubin");
const BSHD_D128_C1_E0: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d128_c1_e0.cubin");
const BSHD_D128_C1_E1: &[u8] = include_bytes!("../../cubins/sm_120/bshd_d128_c1_e1.cubin");

const BHSD_D64_C0_E0: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d64_c0_e0.cubin");
const BHSD_D64_C0_E1: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d64_c0_e1.cubin");
const BHSD_D64_C1_E0: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d64_c1_e0.cubin");
const BHSD_D64_C1_E1: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d64_c1_e1.cubin");
const BHSD_D128_C0_E0: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d128_c0_e0.cubin");
const BHSD_D128_C0_E1: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d128_c0_e1.cubin");
const BHSD_D128_C1_E0: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d128_c1_e0.cubin");
const BHSD_D128_C1_E1: &[u8] = include_bytes!("../../cubins/sm_120/bhsd_d128_c1_e1.cubin");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FaLayout {
    Bshd,
    Bhsd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KernelKey {
    device_ordinal: usize,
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

fn lookup_cubin(
    layout: FaLayout,
    d: usize,
    is_causal: bool,
    even_k: bool,
) -> Result<(&'static [u8], &'static str)> {
    let bytes = match (layout, d, is_causal, even_k) {
        (FaLayout::Bshd, 64, false, false) => BSHD_D64_C0_E0,
        (FaLayout::Bshd, 64, false, true) => BSHD_D64_C0_E1,
        (FaLayout::Bshd, 64, true, false) => BSHD_D64_C1_E0,
        (FaLayout::Bshd, 64, true, true) => BSHD_D64_C1_E1,
        (FaLayout::Bshd, 128, false, false) => BSHD_D128_C0_E0,
        (FaLayout::Bshd, 128, false, true) => BSHD_D128_C0_E1,
        (FaLayout::Bshd, 128, true, false) => BSHD_D128_C1_E0,
        (FaLayout::Bshd, 128, true, true) => BSHD_D128_C1_E1,
        (FaLayout::Bhsd, 64, false, false) => BHSD_D64_C0_E0,
        (FaLayout::Bhsd, 64, false, true) => BHSD_D64_C0_E1,
        (FaLayout::Bhsd, 64, true, false) => BHSD_D64_C1_E0,
        (FaLayout::Bhsd, 64, true, true) => BHSD_D64_C1_E1,
        (FaLayout::Bhsd, 128, false, false) => BHSD_D128_C0_E0,
        (FaLayout::Bhsd, 128, false, true) => BHSD_D128_C0_E1,
        (FaLayout::Bhsd, 128, true, false) => BHSD_D128_C1_E0,
        (FaLayout::Bhsd, 128, true, true) => BHSD_D128_C1_E1,
        _ => bail!("cutile_fa_aot unsupported specialization: layout={layout:?} D={d}"),
    };
    let entry = match layout {
        FaLayout::Bshd => "fmha_bshd_bf16_entry",
        FaLayout::Bhsd => "fmha_bhsd_bf16_entry",
    };
    Ok((bytes, entry))
}

fn get_or_load_kernel(stream: &CudaStream, key: KernelKey) -> Result<sys::CUfunction> {
    static CACHE: OnceLock<Mutex<HashMap<KernelKey, LoadedKernel>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(loaded) = guard.get(&key) {
        return Ok(loaded.func);
    }

    let (cubin, entry_name) = lookup_cubin(key.layout, key.d, key.is_causal, key.even_k)?;
    stream
        .context()
        .bind_to_thread()
        .map_err(|e| candle_core::Error::Msg(format!("cutile_fa_aot bind_to_thread: {e}")))?;
    // SAFETY: `cubin` is an embedded, complete ELF cubin image produced by `tileiras` for sm_120.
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

pub fn cutile_fa_aot_supported(dev: &Device) -> bool {
    let Ok(cuda_dev) = dev.as_cuda_device() else {
        return false;
    };
    cuda_dev
        .cuda_stream()
        .context()
        .compute_capability()
        .is_ok_and(|cc| cc == (12, 0))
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

struct CutileFaAotBhsdOp {
    scale: f32,
    is_causal: bool,
}

impl CustomOp3 for CutileFaAotBhsdOp {
    fn name(&self) -> &'static str {
        "cutile_fa_aot_bhsd_bf16"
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
        bail!("cutile_fa_aot_bhsd_bf16 is CUDA-only")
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
        let (bk, h_k, sk, dk) = l_k.shape().dims4()?;
        let (bv, h_v, sv, dv) = l_v.shape().dims4()?;
        if bk != b || bv != b || sv != sk || h_v != h_k || dk != d || dv != d {
            bail!(
                "cutile_fa_aot_bhsd shape mismatch: q={:?}, k={:?}, v={:?}",
                l_q.shape(),
                l_k.shape(),
                l_v.shape()
            );
        }
        if h_k == 0 || !h.is_multiple_of(h_k) || (d != 64 && d != 128) {
            bail!("cutile_fa_aot_bhsd invalid heads/dim: h={h}, h_k={h_k}, d={d}");
        }
        let dev = s_q.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully overwritten by `fmha_bhsd_bf16_entry` before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(b * h * sq * d) }?;
        let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
        let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
        let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;
        {
            let (op, _go) = out_slice.device_ptr(&stream);
            launch_bhsd_common(
                &stream,
                qp,
                kp,
                vp,
                op,
                b,
                h,
                h_k,
                sq,
                sk,
                d,
                self.scale,
                self.is_causal,
            )?;
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[b, h, sq, d]),
        ))
    }
}

struct CutileFaAotBshdOp {
    scale: f32,
    is_causal: bool,
    v_strided: Option<(usize, usize)>,
}

impl CustomOp3 for CutileFaAotBshdOp {
    fn name(&self) -> &'static str {
        "cutile_fa_aot_bshd_bf16"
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
        bail!("cutile_fa_aot_bshd_bf16 is CUDA-only")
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
        if bk != b || dk != d || h_k == 0 || !h.is_multiple_of(h_k) || (d != 64 && d != 128) {
            bail!(
                "cutile_fa_aot_bshd invalid shapes: q={:?}, k={:?}, v={:?}",
                l_q.shape(),
                l_k.shape(),
                l_v.shape()
            );
        }
        let (v_row_stride, v_col_offset) = match self.v_strided {
            None => {
                let (bv, sv, h_v, dv) = l_v.shape().dims4()?;
                if bv != b || sv != sk || h_v != h_k || dv != d {
                    bail!("cutile_fa_aot_bshd v shape mismatch: {:?}", l_v.shape());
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

        let dev = s_q.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully overwritten by `fmha_bshd_bf16_entry` before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(b * sq * h * d) }?;
        let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
        let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
        let (vp_base, _gv) = bf16_ptr(s_v, l_v, &stream)?;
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
                self.scale,
                self.is_causal,
            )?;
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[b, sq, h, d]),
        ))
    }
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
    q.apply_op3_no_bwd(&k, &v, &CutileFaAotBhsdOp { scale, is_causal })
}

pub fn cutile_fa_aot_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    q.apply_op3_no_bwd(
        &k,
        &v,
        &CutileFaAotBshdOp {
            scale,
            is_causal,
            v_strided: None,
        },
    )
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
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v_packed = v_packed.contiguous()?;
    q.apply_op3_no_bwd(
        &k,
        &v_packed,
        &CutileFaAotBshdOp {
            scale,
            is_causal,
            v_strided: Some((v_row_stride, v_col_offset)),
        },
    )
}
