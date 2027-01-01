use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{Device, Result, Storage, Tensor, bail};
use cutile::compile_api::KernelCompiler;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::{
    Context as CutileContext, Function as CutileFunction, LaunchConfig, Module as CutileModule,
    Stream as CutileStream,
};
use cutile::cutile_compiler::specialization::DivHint;

use super::bf16_ptr;
use super::cutile_ext::{build_compile_options, cutile_ext_kernels, validate_bshd};

#[cutile::module]
pub(super) mod cutile_bhsd_aot_kernels {
    use cutile::core::*;

    /// Contiguous BHSD FlashAttention-2 with runtime `B`, `H`, `H_k`, `Sq`, `Sk` (no `const H`).
    /// `out` is viewed as `[B*H, Sq, D]` partitioned as `[1, BM, D]` -> grid `(B*H, ceil(Sq/BM), 1)`.
    #[cutile::entry(
        optimization_hints = (
            sm_120 = (num_cta_in_cga = 1, max_divisibility = 16,),
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn fmha_bhsd_bf16<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const CAUSAL: i32,
        const EVEN_K: i32,
    >(
        out: &mut Tensor<bf16, { [1, BM, D] }>,
        q: &Tensor<bf16, { [-1, -1, -1, -1] }>,
        k: &Tensor<bf16, { [-1, -1, -1, -1] }>,
        v: &Tensor<bf16, { [-1, -1, -1, -1] }>,
        qk_scale: f32,
        num_q_heads: i32,
        query_group_size: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let batch_idx = pid.0 / num_q_heads;
        let q_head_idx = pid.0 % num_q_heads;
        let q_m_idx = pid.1;
        let kv_head_idx = q_head_idx / query_group_size;

        let two: Tile<f32, { [] }> = constant(2.0f32, shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(qk_scale / log2, shape![BM, BN]);

        let mut m_i: Tile<f32, { [BM, 1] }> = constant(f32::NEG_INFINITY, shape![BM, 1]);
        let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, shape![BM, D]);

        let tq: Tile<bf16, { [BM, D] }> = q
            .partition(shape![1, 1, BM, D])
            .load([batch_idx, q_head_idx, q_m_idx, 0i32])
            .reshape(shape![BM, D]);

        let k_seqlen: i32 = get_shape_dim(k.shape(), 2i32);
        let m_end: i32 = (q_m_idx + 1i32) * BM;
        let mut mask_start: i32 = k_seqlen / BN;
        let mut tc: i32 = ceil_div(k_seqlen, BN);
        if CAUSAL == 1i32 {
            mask_start = min((q_m_idx * BM) / BN, k_seqlen / BN);
            tc = ceil_div(min(m_end, k_seqlen), BN);
        }

        let k_part = k.partition(shape![1, 1, BN, D]);
        let v_part = v.partition(shape![1, 1, BN, D]);
        let offs_n_iota: Tile<i32, { [BN] }> = iota(shape![BN]);
        let offs_n_tile: Tile<i32, { [BM, BN] }> =
            offs_n_iota.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let offs_m_iota: Tile<i32, { [BM] }> = iota(shape![BM]);
        let offs_m_1d: Tile<i32, { [BM, 1] }> =
            broadcast_scalar(q_m_idx * BM, shape![BM, 1]) + offs_m_iota.reshape(shape![BM, 1]);
        let offs_m: Tile<i32, { [BM, BN] }> = offs_m_1d.broadcast(shape![BM, BN]);
        let k_seqlen_tile: Tile<i32, { [BM, BN] }> = k_seqlen.broadcast(shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let mask_false: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);

        for j in 0i32..tc {
            let k_tile_trans: Tile<bf16, { [D, BN] }> = k_part
                .load([batch_idx, kv_head_idx, j, 0i32])
                .reshape(shape![BN, D])
                .transpose();
            let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
            qk = mma(tq, k_tile_trans, qk);

            if (CAUSAL == 1i32 || EVEN_K == 0i32) && j >= mask_start {
                let offs_n: Tile<i32, { [BM, BN] }> =
                    broadcast_scalar(j * BN, shape![BM, BN]) + offs_n_tile;
                let mut mask: Tile<bool, { [BM, BN] }> = constant(true, shape![BM, BN]);
                if EVEN_K == 0i32 {
                    mask = mask & lt_tile(offs_n, k_seqlen_tile);
                }
                if CAUSAL == 1i32 {
                    mask = mask & ge_tile(offs_m, offs_n);
                }
                qk = qk + select(mask, mask_true, mask_false);
            }

            qk = qk * qk_scale_t;
            let qk_max_1d: Tile<f32, { [BM] }> = reduce_max(qk, 1);
            let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max_1d.reshape(shape![BM, 1]));
            let p: Tile<f32, { [BM, BN] }> =
                exp2(qk - m_ij.broadcast(shape![BM, BN]), ftz::Enabled);
            let l_ij_1d: Tile<f32, { [BM] }> = reduce_sum(p, 1);
            let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Enabled);
            l_i = l_i * alpha + l_ij_1d.reshape(shape![BM, 1]);
            acc = acc * alpha.broadcast(shape![BM, D]);

            let v_tile: Tile<bf16, { [BN, D] }> = v_part
                .load([batch_idx, kv_head_idx, j, 0i32])
                .reshape(shape![BN, D]);
            let p_bf16: Tile<bf16, { [BM, BN] }> = convert_tile(p);
            acc = mma(p_bf16, v_tile, acc);
            m_i = m_ij;
        }

        let norm_acc: Tile<f32, { [BM, D] }> = true_div(acc, l_i.broadcast(shape![BM, D]));
        let out_bf16: Tile<bf16, { [BM, D] }> = convert_tile(norm_acc);
        out.store(out_bf16.reshape(shape![1, BM, D]));
    }
}

fn find_tileiras_binary() -> PathBuf {
    let exe_name = if cfg!(windows) {
        "tileiras.exe"
    } else {
        "tileiras"
    };
    for env_key in ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"] {
        if let Ok(root) = std::env::var(env_key) {
            let candidate = PathBuf::from(root).join("bin").join(exe_name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    let default_unix = PathBuf::from("/usr/local/cuda/bin").join(exe_name);
    if default_unix.is_file() {
        return default_unix;
    }
    PathBuf::from(exe_name)
}

fn run_tileiras_for_host(
    bytecode: &[u8],
    target_sm: &str,
    host_os: &str,
    host_arch: &str,
    opt_level: u32,
) -> Result<Vec<u8>> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let stem = format!("anima_tileir_{}_{seq}", std::process::id());
    let bc_path = std::env::temp_dir().join(format!("{stem}.bc"));
    let cubin_path = std::env::temp_dir().join(format!("{stem}.cubin"));

    std::fs::write(&bc_path, bytecode)
        .map_err(|e| candle_core::Error::Msg(format!("AOT write bytecode failed: {e}")))?;

    let tileiras = find_tileiras_binary();
    let opt_str = opt_level.to_string();
    let output = Command::new(&tileiras)
        .args([
            "--gpu-name",
            target_sm,
            "--host-os",
            host_os,
            "--host-arch",
            host_arch,
            "--opt-level",
            &opt_str,
            "-o",
        ])
        .arg(&cubin_path)
        .arg(&bc_path)
        .output();

    let _ = std::fs::remove_file(&bc_path);
    let output = match output {
        Ok(out) => out,
        Err(e) => {
            let _ = std::fs::remove_file(&cubin_path);
            bail!(
                "AOT tileiras launch failed ({}): {e}",
                tileiras.to_string_lossy()
            );
        }
    };
    if !output.status.success() {
        let _ = std::fs::remove_file(&cubin_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "AOT tileiras ({host_os}/{host_arch}/{target_sm}) failed ({}): {stderr}{stdout}",
            output.status
        );
    }
    let cubin = std::fs::read(&cubin_path);
    let _ = std::fs::remove_file(&cubin_path);
    cubin.map_err(|e| candle_core::Error::Msg(format!("AOT read cubin failed: {e}")))
}

/// Offline-compiles `fmha_bshd_bf16` to a raw `.cubin` for a specified host OS/arch.
/// Uses dynamic BSHD strides (last dim contiguous = 1) and 16-byte aligned pointers.
#[allow(clippy::too_many_arguments)]
pub fn compile_fmha_bshd_aot_cubin_for_host(
    bm: usize,
    bn: usize,
    d: usize,
    is_causal: bool,
    even_k: bool,
    occupancy: Option<i32>,
    target_sm: &str,
    host_os: &str,
    host_arch: &str,
) -> Result<Vec<u8>> {
    let opts = build_compile_options(occupancy);
    let generics = vec![
        bm.to_string(),
        bn.to_string(),
        d.to_string(),
        i32::from(is_causal).to_string(),
        i32::from(even_k).to_string(),
    ];
    let artifacts = KernelCompiler::new(
        cutile_ext_kernels::__module_ast_self,
        "cutile_ext_kernels",
        "fmha_bshd_bf16",
    )
    .generics(generics)
    .strides(&[
        ("out", &[-1, -1, 1]),
        ("q", &[-1, d as i32, -1, 1]),
        ("k", &[-1, d as i32, -1, 1]),
        ("v", &[-1, d as i32, -1, 1]),
    ])
    .scalar_hints(&[
        ("out", DivHint::from_ptr(16)),
        ("q", DivHint::from_ptr(16)),
        ("k", DivHint::from_ptr(16)),
        ("v", DivHint::from_ptr(16)),
    ])
    .target(target_sm)
    .options(opts)
    .compile()
    .map_err(|e| candle_core::Error::Msg(format!("AOT compile failed: {e}")))?;
    let bytecode = artifacts
        .bytecode()
        .map_err(|e| candle_core::Error::Msg(format!("AOT bytecode failed: {e}")))?;
    run_tileiras_for_host(&bytecode, target_sm, host_os, host_arch, 3)
}

/// Offline-compiles `fmha_bshd_bf16` to a raw Linux x86_64 `.cubin` for embedding.
pub fn compile_fmha_bshd_aot_cubin(
    bm: usize,
    bn: usize,
    d: usize,
    is_causal: bool,
    even_k: bool,
    occupancy: Option<i32>,
    target_sm: &str,
) -> Result<Vec<u8>> {
    compile_fmha_bshd_aot_cubin_for_host(
        bm, bn, d, is_causal, even_k, occupancy, target_sm, "linux", "x86_64",
    )
}

/// Offline-compiles `fmha_bhsd_bf16` to a raw `.cubin` for a specified host OS/arch.
/// Uses contiguous BHSD strides and 16-byte aligned pointers.
#[allow(clippy::too_many_arguments)]
pub fn compile_fmha_bhsd_aot_cubin_for_host(
    bm: usize,
    bn: usize,
    d: usize,
    is_causal: bool,
    even_k: bool,
    occupancy: Option<i32>,
    target_sm: &str,
    host_os: &str,
    host_arch: &str,
) -> Result<Vec<u8>> {
    let opts = build_compile_options(occupancy);
    let generics = vec![
        bm.to_string(),
        bn.to_string(),
        d.to_string(),
        i32::from(is_causal).to_string(),
        i32::from(even_k).to_string(),
    ];
    let artifacts = KernelCompiler::new(
        cutile_bhsd_aot_kernels::__module_ast_self,
        "cutile_bhsd_aot_kernels",
        "fmha_bhsd_bf16",
    )
    .generics(generics)
    .strides(&[
        ("out", &[-1, d as i32, 1]),
        ("q", &[-1, -1, d as i32, 1]),
        ("k", &[-1, -1, d as i32, 1]),
        ("v", &[-1, -1, d as i32, 1]),
    ])
    .scalar_hints(&[
        ("out", DivHint::from_ptr(16)),
        ("q", DivHint::from_ptr(16)),
        ("k", DivHint::from_ptr(16)),
        ("v", DivHint::from_ptr(16)),
    ])
    .target(target_sm)
    .options(opts)
    .compile()
    .map_err(|e| candle_core::Error::Msg(format!("AOT BHSD compile failed: {e}")))?;
    let bytecode = artifacts
        .bytecode()
        .map_err(|e| candle_core::Error::Msg(format!("AOT BHSD bytecode failed: {e}")))?;
    run_tileiras_for_host(&bytecode, target_sm, host_os, host_arch, 3)
}

/// Offline-compiles `fmha_bhsd_bf16` to a raw Linux x86_64 `.cubin` for embedding.
pub fn compile_fmha_bhsd_aot_cubin(
    bm: usize,
    bn: usize,
    d: usize,
    is_causal: bool,
    even_k: bool,
    occupancy: Option<i32>,
    target_sm: &str,
) -> Result<Vec<u8>> {
    compile_fmha_bhsd_aot_cubin_for_host(
        bm, bn, d, is_causal, even_k, occupancy, target_sm, "linux", "x86_64",
    )
}

/// Pre-loaded `.cubin` module executed via CUDA driver API with zero `tileiras` / JIT dependency.
pub struct AotFmhaBshdModule {
    _candle_dev: Arc<candle_core::cuda_backend::CudaDevice>,
    ctx: Arc<CutileContext>,
    _module: Arc<CutileModule>,
    func: Arc<CutileFunction>,
    bm: usize,
    bn: usize,
    d: usize,
    is_causal: bool,
    even_k: bool,
}

impl AotFmhaBshdModule {
    pub fn load(
        device: &Device,
        cubin: &[u8],
        bm: usize,
        bn: usize,
        d: usize,
        is_causal: bool,
        even_k: bool,
    ) -> Result<Self> {
        let candle_dev = device.as_cuda_device()?.clone();
        let stream = candle_dev.cuda_stream();
        let cu_ctx = stream.context().cu_ctx() as *mut c_void;
        let cu_dev = stream.context().cu_device();
        let ordinal = stream.context().ordinal();
        // SAFETY: `_candle_dev` is retained inside `Self`, keeping `cu_ctx` valid past `_module` drop.
        let ctx = unsafe { CutileContext::borrow_raw(cu_ctx, cu_dev, ordinal) };
        // SAFETY: Caller supplies a complete `.cubin` ELF image compiled for this GPU architecture.
        let module = unsafe { ctx.load_module_from_bytes(cubin) }
            .map_err(|e| candle_core::Error::Msg(format!("load_module_from_bytes failed: {e}")))?;
        let func = module
            .load_function("fmha_bshd_bf16_entry")
            .map_err(|e| candle_core::Error::Msg(format!("load_function failed: {e}")))?;
        Ok(Self {
            _candle_dev: Arc::new(candle_dev),
            ctx,
            _module: module,
            func: Arc::new(func),
            bm,
            bn,
            d,
            is_causal,
            even_k,
        })
    }

    pub fn launch_into(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<()> {
        let meta = validate_bshd(q, k, v, out, None)?;
        if meta.d != self.d
            || is_causal != self.is_causal
            || meta.sk.is_multiple_of(self.bn) != self.even_k
        {
            bail!(
                "AOT module specialization mismatch (loaded D={} causal={} even_k={}, got D={} causal={} even_k={})",
                self.d,
                self.is_causal,
                self.even_k,
                meta.d,
                is_causal,
                meta.sk.is_multiple_of(self.bn)
            );
        }

        let stream = q.device().as_cuda_device()?.cuda_stream();
        let (sq_st, lq) = q.storage_and_layout();
        let (sk_st, lk) = k.storage_and_layout();
        let (sv_st, lv) = v.storage_and_layout();
        let (so_st, lo) = out.storage_and_layout();
        let (Storage::Cuda(cs_q), Storage::Cuda(cs_k), Storage::Cuda(cs_v), Storage::Cuda(cs_o)) =
            (&*sq_st, &*sk_st, &*sv_st, &*so_st)
        else {
            bail!("AotFmhaBshdModule expects CUDA storage");
        };
        let (qp, _gq) = bf16_ptr(cs_q, lq, &stream)?;
        let (kp, _gk) = bf16_ptr(cs_k, lk, &stream)?;
        let (vp, _gv) = bf16_ptr(cs_v, lv, &stream)?;
        let (op, _go) = bf16_ptr(cs_o, lo, &stream)?;

        let raw_stream = stream.cu_stream() as *mut c_void;
        // SAFETY: `raw_stream` belongs to `self._candle_dev` and outlives the borrowed handle.
        let cutile_stream = unsafe { CutileStream::borrow_raw(raw_stream, &self.ctx) };

        let mut builder = AsyncKernelLaunchBuilder::new(self.func.clone());
        // Exact Tile IR ABI for partitioned `&mut out` (`[B, Sq, H*D]`, partition `[1, BM, D]`):
        // SAFETY: `op` is a live disjoint BF16 allocation matching the ABI metadata pushed below.
        unsafe { builder.push_device_ptr(op) };
        for &dim in &meta.o_shape {
            builder.push_arg(dim);
        }
        for &stride in &meta.o_strides {
            builder.push_arg(stride);
        }
        for &pdim in &[1i32, self.bm as i32, self.d as i32] {
            builder.push_arg(pdim);
        }
        for &pstride in &meta.o_strides {
            builder.push_arg(pstride);
        }
        for (ptr, shape, strides) in [
            (qp, &meta.q_shape, &meta.q_strides),
            (kp, &meta.k_shape, &meta.k_strides),
            (vp, &meta.v_shape, &meta.v_strides),
        ] {
            // SAFETY: Input pointer is a live BF16 allocation matching its pushed shape/strides.
            unsafe { builder.push_device_ptr(ptr) };
            for &dim in shape {
                builder.push_arg(dim);
            }
            for &stride in strides {
                builder.push_arg(stride);
            }
        }
        builder.push_arg(scale);
        builder.push_arg(meta.query_group_size);

        let cfg = LaunchConfig {
            grid_dim: (
                meta.b as u32,
                meta.sq.div_ceil(self.bm) as u32,
                meta.h as u32,
            ),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Argument list and Tile IR launch config match `fmha_bshd_bf16` compiled above.
        let launch = unsafe { builder.finalize_unchecked(cfg) };
        let exec_ctx = ExecutionContext::new(cutile_stream);
        // SAFETY: Buffers remain valid on `cutile_stream` for the async driver launch.
        unsafe { launch.execute(&exec_ctx) }
            .map_err(|e| candle_core::Error::Msg(format!("AOT launch failed: {e}")))?;
        Ok(())
    }
}
