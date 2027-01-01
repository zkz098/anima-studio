use std::ffi::c_void;
use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::CudaStream;
use candle_core::{DType, Result, Storage, Tensor, bail};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context as CutileContext, Stream as CutileStream};
use cutile::tensor::{PartitionMut, Tensor as CutileTensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};
use half::bf16;

use super::bf16_ptr;

#[cutile::module]
mod cutile_poc_kernels {
    use cutile::core::*;

    #[cutile::entry(
        optimization_hints = (
            sm_120 = (num_cta_in_cga = 1, max_divisibility = 16,),
        )
    )]
    pub fn rmsnorm_bf16<const BM: i32, const D: i32>(
        out: &mut Tensor<bf16, { [BM, D] }>,
        x: &Tensor<bf16, { [-1, -1] }>,
        w: &Tensor<bf16, { [-1] }>,
        inv_d: f32,
        eps: f32,
    ) {
        let x_tile: Tile<bf16, { [BM, D] }> = load_tile_like(x, out);
        let xf: Tile<f32, { [BM, D] }> = convert_tile(x_tile);
        let w_part: Partition<bf16, { [D] }> = w.partition(shape![D]);
        let w_tile: Tile<bf16, { [D] }> = w_part.load([0i32]);
        let wf_1d: Tile<f32, { [D] }> = convert_tile(w_tile);
        let wf: Tile<f32, { [BM, D] }> = wf_1d.reshape(shape![1, D]).broadcast(shape![BM, D]);

        let sum_sq: Tile<f32, { [BM] }> = reduce_sum(xf * xf, 1i32);
        let inv_d_t: Tile<f32, { [BM] }> = broadcast_scalar(inv_d, shape![BM]);
        let eps_t: Tile<f32, { [BM] }> = broadcast_scalar(eps, shape![BM]);
        let inv_rms: Tile<f32, { [BM] }> = rsqrt(sum_sq * inv_d_t + eps_t, ftz::Enabled);
        let inv_rms_b: Tile<f32, { [BM, D] }> =
            inv_rms.reshape(shape![BM, 1]).broadcast(shape![BM, D]);
        let yf: Tile<f32, { [BM, D] }> = xf * inv_rms_b * wf;
        let y: Tile<bf16, { [BM, D] }> = convert_tile(yf);
        out.store(y);
    }

    #[cutile::entry(
        optimization_hints = (
            sm_120 = (num_cta_in_cga = 1, max_divisibility = 16,),
        )
    )]
    pub fn fmha_bf16<
        const BM: i32,
        const BN: i32,
        const D: i32,
        const H: i32,
        const CAUSAL: i32,
        const EVEN_K: i32,
    >(
        out: &mut Tensor<bf16, { [1, BM, D] }>,
        q: &Tensor<bf16, { [-1, -1, -1, -1] }>,
        k: &Tensor<bf16, { [-1, -1, -1, -1] }>,
        v: &Tensor<bf16, { [-1, -1, -1, -1] }>,
        qk_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let batch_idx = pid.0 / H;
        let head_idx = pid.0 % H;
        let q_m_idx = pid.1;

        let two: Tile<f32, { [] }> = constant(2.0f32, shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(qk_scale / log2, shape![BM, BN]);

        let mut m_i: Tile<f32, { [BM, 1] }> = constant(f32::NEG_INFINITY, shape![BM, 1]);
        let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, shape![BM, D]);

        let q_part: Partition<bf16, { [1, 1, BM, D] }> = q.partition(shape![1, 1, BM, D]);
        let tq: Tile<bf16, { [BM, D] }> = q_part
            .load([batch_idx, head_idx, q_m_idx, 0i32])
            .reshape(shape![BM, D]);

        let k_seqlen: i32 = get_shape_dim(k.shape(), 2i32);
        let m_end: i32 = (q_m_idx + 1i32) * BM;
        let mut mask_start: i32 = k_seqlen / BN;
        let mut tc: i32 = ceil_div(k_seqlen, BN);
        if CAUSAL == 1i32 {
            mask_start = (q_m_idx * BM) / BN;
            let k_seqlen_tiles = k_seqlen / BN;
            mask_start = min(mask_start, k_seqlen_tiles);
            tc = ceil_div(min(m_end, k_seqlen), BN);
        }

        let k_part: Partition<bf16, { [1, 1, BN, D] }> = k.partition(shape![1, 1, BN, D]);
        let v_part: Partition<bf16, { [1, 1, BN, D] }> = v.partition(shape![1, 1, BN, D]);

        let offs_n_tile: Tile<i32, { [BN] }> = iota(shape![BN]);
        let offs_n_tile: Tile<i32, { [BM, BN] }> =
            offs_n_tile.reshape(shape![1, BN]).broadcast(shape![BM, BN]);

        let offs_m_iota: Tile<i32, { [BM] }> = iota(shape![BM]);
        let offs_m_iota = offs_m_iota.reshape(shape![BM, 1]);
        let offs_m: Tile<i32, { [BM, 1] }> =
            broadcast_scalar(q_m_idx * BM, shape![BM, 1]) + offs_m_iota;
        let offs_m: Tile<i32, { [BM, BN] }> = offs_m.broadcast(shape![BM, BN]);
        let k_seqlen_tile: Tile<i32, { [BM, BN] }> = k_seqlen.broadcast(shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let mask_false: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);

        for j in 0i32..tc {
            let k_tile: Tile<bf16, { [BN, D] }> = k_part
                .load([batch_idx, head_idx, j, 0i32])
                .reshape(shape![BN, D]);
            let k_tile_trans: Tile<bf16, { [D, BN] }> = k_tile.transpose();
            let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
            qk = mma(tq, k_tile_trans, qk);

            if (CAUSAL == 1i32 || EVEN_K == 0i32) && j >= mask_start {
                let offs_n: Tile<i32, { [BM, BN] }> =
                    broadcast_scalar(j * BN, shape![BM, BN]) + offs_n_tile;
                let mut mask: Tile<bool, { [BM, BN] }> = constant(true, shape![BM, BN]);
                if EVEN_K == 0i32 {
                    let lt_res: Tile<bool, { [BM, BN] }> = lt_tile(offs_n, k_seqlen_tile);
                    mask = mask & lt_res;
                }
                if CAUSAL == 1i32 {
                    let ge_res: Tile<bool, { [BM, BN] }> = ge_tile(offs_m, offs_n);
                    mask = mask & ge_res;
                }
                qk = qk + select(mask, mask_true, mask_false);
            }

            qk = qk * qk_scale_t;
            let qk_max: Tile<f32, { [BM] }> = reduce_max(qk, 1);
            let qk_max: Tile<f32, { [BM, 1] }> = qk_max.reshape(shape![BM, 1]);
            let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max);
            let qk = qk - m_ij.broadcast(shape![BM, BN]);

            let p: Tile<f32, { [BM, BN] }> = exp2(qk, ftz::Enabled);
            let l_ij: Tile<f32, { [BM] }> = reduce_sum(p, 1);
            let l_ij: Tile<f32, { [BM, 1] }> = l_ij.reshape(shape![BM, 1]);
            let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Enabled);
            l_i = l_i * alpha + l_ij;
            acc = acc * alpha.broadcast(shape![BM, D]);

            let v_tile: Tile<bf16, { [BN, D] }> = v_part
                .load([batch_idx, head_idx, j, 0i32])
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

fn borrow_context_and_stream(stream: &Arc<CudaStream>) -> (Arc<CutileContext>, Arc<CutileStream>) {
    let cu_ctx = stream.context().cu_ctx() as *mut c_void;
    let cu_dev = stream.context().cu_device();
    let ordinal = stream.context().ordinal();
    // SAFETY: `stream` and its `CudaContext` outlive this call; `borrow_raw` is non-owning.
    let ctx = unsafe { CutileContext::borrow_raw(cu_ctx, cu_dev, ordinal) };
    let raw_stream = stream.cu_stream() as *mut c_void;
    // SAFETY: `raw_stream` is valid and outlives `cutile_stream` and the launch below.
    let cutile_stream = unsafe { CutileStream::borrow_raw(raw_stream, &ctx) };
    (ctx, cutile_stream)
}

fn contiguous_strides(shape: &[i32]) -> Vec<i32> {
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn check_bf16_cuda(t: &Tensor, name: &str) -> Result<()> {
    if t.dtype() != DType::BF16 {
        bail!("{name} must be BF16, got {:?}", t.dtype());
    }
    if !t.device().is_cuda() {
        bail!("{name} must be on CUDA device");
    }
    if !t.is_contiguous() {
        bail!("{name} must be contiguous");
    }
    Ok(())
}

fn build_compile_options(occupancy: Option<i32>) -> CompileOptions {
    let mut opts = CompileOptions::default();
    if let Some(occ) = occupancy {
        opts = opts.occupancy(occ);
    }
    opts
}

pub fn cutile_rmsnorm_bf16_tuned_into(
    x: &Tensor,
    weight: &Tensor,
    out: &Tensor,
    eps: f32,
    bm: usize,
    occupancy: Option<i32>,
) -> Result<()> {
    check_bf16_cuda(x, "x")?;
    check_bf16_cuda(weight, "weight")?;
    check_bf16_cuda(out, "out")?;

    let dims = x.dims();
    if dims.len() < 2 {
        bail!("cutile_rmsnorm_bf16 expects x rank >= 2, got {dims:?}");
    }
    let d = dims[dims.len() - 1];
    let rows: usize = dims[..dims.len() - 1].iter().product();
    if weight.dims() != [d] {
        bail!(
            "cutile_rmsnorm_bf16 weight shape mismatch: expected [{d}], got {:?}",
            weight.dims()
        );
    }
    if out.dims() != dims {
        bail!(
            "cutile_rmsnorm_bf16 out shape mismatch: expected {dims:?}, got {:?}",
            out.dims()
        );
    }
    if d == 0 || rows == 0 {
        return Ok(());
    }
    if !d.is_power_of_two() {
        bail!("cutile_rmsnorm_bf16 PoC requires power-of-two D, got D={d}");
    }
    if bm == 0 || !bm.is_power_of_two() || !rows.is_multiple_of(bm) {
        bail!("cutile_rmsnorm_bf16_tuned_into invalid bm={bm} for rows={rows}");
    }

    let cuda_dev = x.device().as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();

    let (sx, lx) = x.storage_and_layout();
    let (sw, lw) = weight.storage_and_layout();
    let (so, lo) = out.storage_and_layout();
    let (Storage::Cuda(cs_x), Storage::Cuda(cs_w), Storage::Cuda(cs_o)) = (&*sx, &*sw, &*so) else {
        bail!("cutile_rmsnorm_bf16 expects CUDA storage");
    };

    let (xp, _gx) = bf16_ptr(cs_x, lx, &stream)?;
    let (wp, _gw) = bf16_ptr(cs_w, lw, &stream)?;
    let (op, _go) = bf16_ptr(cs_o, lo, &stream)?;

    let (ctx, cutile_stream) = borrow_context_and_stream(&stream);
    let shape_2d = vec![rows as i32, d as i32];
    let strides_2d = contiguous_strides(&shape_2d);
    let shape_1d = vec![d as i32];
    let strides_1d = vec![1i32];

    // SAFETY: `xp`, `wp`, and `op` are valid, live, contiguous BF16 CUDA allocations held by
    // the storage guards above for the full duration of the kernel launch. `op` is disjoint from
    // `xp` and `wp`, and `cutile_stream` is the active candle stream ensuring ordering.
    let (x_t, w_t, mut o_t) = unsafe {
        (
            CutileTensor::<bf16>::borrow_raw_parts(
                xp,
                ctx.clone(),
                shape_2d.clone(),
                strides_2d.clone(),
            ),
            CutileTensor::<bf16>::borrow_raw_parts(wp, ctx.clone(), shape_1d, strides_1d),
            CutileTensor::<bf16>::borrow_raw_parts(op, ctx, shape_2d, strides_2d),
        )
    };

    let inv_d = 1.0f32 / (d as f32);
    let opts = build_compile_options(occupancy);
    let kernel_op =
        cutile_poc_kernels::rmsnorm_bf16((&mut o_t).partition([bm, d]), &x_t, &w_t, inv_d, eps)
            .generics(vec![bm.to_string(), d.to_string()])
            .compile_options(opts);
    let exec_ctx = ExecutionContext::new(cutile_stream);
    // SAFETY: All borrowed tensors point to valid buffers ordered on `cutile_stream`, and
    // executing `kernel_op` enqueues the kernel asynchronously on that same stream.
    unsafe { kernel_op.execute(&exec_ctx) }
        .map_err(|e| candle_core::Error::Msg(format!("cutile rmsnorm_bf16 failed: {e}")))?;
    Ok(())
}

pub fn cutile_rmsnorm_bf16_into(x: &Tensor, weight: &Tensor, out: &Tensor, eps: f32) -> Result<()> {
    cutile_rmsnorm_bf16_tuned_into(x, weight, out, eps, 1, None)
}

pub fn cutile_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let x = x.contiguous()?;
    let weight = weight.contiguous()?;
    // SAFETY: The output tensor is fully overwritten by `cutile_rmsnorm_bf16_into` before any read.
    let out = unsafe { Tensor::empty(x.shape(), DType::BF16, x.device()) }?;
    cutile_rmsnorm_bf16_into(&x, &weight, &out, eps)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn cutile_flash_attn_bf16_tuned_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    scale: f32,
    is_causal: bool,
    bm: usize,
    bn: usize,
    occupancy: Option<i32>,
) -> Result<()> {
    check_bf16_cuda(q, "q")?;
    check_bf16_cuda(k, "k")?;
    check_bf16_cuda(v, "v")?;
    check_bf16_cuda(out, "out")?;

    let (b, h, sq, d) = q.dims4()?;
    let (bk, hk, sk, dk) = k.dims4()?;
    let (bv, hv, sv, dv) = v.dims4()?;
    if bk != b || bv != b || hk != h || hv != h || sv != sk || dk != d || dv != d {
        bail!(
            "cutile_flash_attn_bf16 shape mismatch: q={:?}, k={:?}, v={:?}",
            q.dims(),
            k.dims(),
            v.dims()
        );
    }
    if out.dims() != [b, h, sq, d] {
        bail!(
            "cutile_flash_attn_bf16 out shape mismatch: expected [{b}, {h}, {sq}, {d}], got {:?}",
            out.dims()
        );
    }
    if d != 64 && d != 128 {
        bail!("cutile_flash_attn_bf16 PoC supports D=64 or D=128, got D={d}");
    }

    let even_k = i32::from(sk.is_multiple_of(bn));
    let causal_i = i32::from(is_causal);

    let cuda_dev = q.device().as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();

    let (sq_st, lq) = q.storage_and_layout();
    let (sk_st, lk) = k.storage_and_layout();
    let (sv_st, lv) = v.storage_and_layout();
    let (so_st, lo) = out.storage_and_layout();
    let (Storage::Cuda(cs_q), Storage::Cuda(cs_k), Storage::Cuda(cs_v), Storage::Cuda(cs_o)) =
        (&*sq_st, &*sk_st, &*sv_st, &*so_st)
    else {
        bail!("cutile_flash_attn_bf16 expects CUDA storage");
    };

    let (qp, _gq) = bf16_ptr(cs_q, lq, &stream)?;
    let (kp, _gk) = bf16_ptr(cs_k, lk, &stream)?;
    let (vp, _gv) = bf16_ptr(cs_v, lv, &stream)?;
    let (op, _go) = bf16_ptr(cs_o, lo, &stream)?;

    let (ctx, cutile_stream) = borrow_context_and_stream(&stream);
    let q_shape = vec![b as i32, h as i32, sq as i32, d as i32];
    let q_strides = contiguous_strides(&q_shape);
    let kv_shape = vec![b as i32, h as i32, sk as i32, d as i32];
    let kv_strides = contiguous_strides(&kv_shape);
    let o_shape = vec![(b * h) as i32, sq as i32, d as i32];
    let o_strides = contiguous_strides(&o_shape);

    // SAFETY: `qp`, `kp`, `vp`, and `op` are valid, live, contiguous BF16 CUDA allocations held by
    // the storage guards above for the full duration of the kernel launch. `op` is disjoint from
    // inputs, and `cutile_stream` is the active candle stream ensuring ordering.
    let (q_t, k_t, v_t, mut o_t) = unsafe {
        (
            CutileTensor::<bf16>::borrow_raw_parts(qp, ctx.clone(), q_shape, q_strides),
            CutileTensor::<bf16>::borrow_raw_parts(
                kp,
                ctx.clone(),
                kv_shape.clone(),
                kv_strides.clone(),
            ),
            CutileTensor::<bf16>::borrow_raw_parts(vp, ctx.clone(), kv_shape, kv_strides),
            CutileTensor::<bf16>::borrow_raw_parts(op, ctx, o_shape, o_strides),
        )
    };

    let generics = vec![
        bm.to_string(),
        bn.to_string(),
        d.to_string(),
        h.to_string(),
        causal_i.to_string(),
        even_k.to_string(),
    ];
    let opts = build_compile_options(occupancy);
    let kernel_op =
        cutile_poc_kernels::fmha_bf16((&mut o_t).partition([1, bm, d]), &q_t, &k_t, &v_t, scale)
            .generics(generics)
            .compile_options(opts);
    let exec_ctx = ExecutionContext::new(cutile_stream);
    // SAFETY: All borrowed tensors point to valid buffers ordered on `cutile_stream`, and
    // executing `kernel_op` enqueues the kernel asynchronously on that same stream.
    unsafe { kernel_op.execute(&exec_ctx) }
        .map_err(|e| candle_core::Error::Msg(format!("cutile fmha_bf16 failed: {e}")))?;
    Ok(())
}

pub fn cutile_flash_attn_bf16_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<()> {
    cutile_flash_attn_bf16_tuned_into(q, k, v, out, scale, is_causal, 64, 64, None)
}

pub fn cutile_flash_attn_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    // SAFETY: The output tensor is fully overwritten by `cutile_flash_attn_bf16_into` before any read.
    let out = unsafe { Tensor::empty(q.shape(), DType::BF16, q.device()) }?;
    cutile_flash_attn_bf16_into(&q, &k, &v, &out, scale, is_causal)?;
    Ok(out)
}
