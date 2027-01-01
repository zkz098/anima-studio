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
pub(super) mod cutile_ext_kernels {
    use cutile::core::*;

    /// Zero-transpose BSHD FlashAttention-2 with runtime `H`/`H_k` (GQA) and arbitrary `Sq`/`Sk`.
    /// `out` is viewed as `[B, Sq, H*D]` partitioned as `[1, BM, D]` -> 3D grid `(B, ceil(Sq/BM), H)`.
    /// `q`, `k`, `v` are viewed logically as `[B, H, Sq, D]` / `[B, H_k, Sk, D]` using BSHD strides.
    #[cutile::entry(
        optimization_hints = (
            sm_120 = (num_cta_in_cga = 1, max_divisibility = 16,),
        )
    )]
    pub fn fmha_bshd_bf16<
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
        query_group_size: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let batch_idx = pid.0;
        let q_m_idx = pid.1;
        let q_head_idx = pid.2;
        let kv_head_idx = q_head_idx / query_group_size;

        let two: Tile<f32, { [] }> = constant(2.0f32, shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(qk_scale / log2, shape![BM, BN]);

        let mut m_i: Tile<f32, { [BM, 1] }> = constant(f32::NEG_INFINITY, shape![BM, 1]);
        let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, shape![BM, D]);

        let q_part: Partition<bf16, { [1, 1, BM, D] }> = q.partition(shape![1, 1, BM, D]);
        let tq: Tile<bf16, { [BM, D] }> = q_part
            .load([batch_idx, q_head_idx, q_m_idx, 0i32])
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
                .load([batch_idx, kv_head_idx, j, 0i32])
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

    /// Single-pass fused VAE D=384 attention (zero intermediate SxS matrix, zero scratch malloc).
    /// Splits D=384 into 3 power-of-two 128-element chunks via disjoint zero-copy tensor views.
    #[cutile::entry(
        optimization_hints = (
            sm_120 = (num_cta_in_cga = 1, max_divisibility = 16,),
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn vae_attn_d384_bf16<const BM: i32, const BN: i32, const EVEN_K: i32>(
        o0: &mut Tensor<bf16, { [1, BM, 128] }>,
        o1: &mut Tensor<bf16, { [1, BM, 128] }>,
        o2: &mut Tensor<bf16, { [1, BM, 128] }>,
        q0: &Tensor<bf16, { [-1, -1, -1] }>,
        q1: &Tensor<bf16, { [-1, -1, -1] }>,
        q2: &Tensor<bf16, { [-1, -1, -1] }>,
        k0: &Tensor<bf16, { [-1, -1, -1] }>,
        k1: &Tensor<bf16, { [-1, -1, -1] }>,
        k2: &Tensor<bf16, { [-1, -1, -1] }>,
        v0: &Tensor<bf16, { [-1, -1, -1] }>,
        v1: &Tensor<bf16, { [-1, -1, -1] }>,
        v2: &Tensor<bf16, { [-1, -1, -1] }>,
        qk_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let batch_idx = pid.0;
        let q_m_idx = pid.1;

        let two: Tile<f32, { [] }> = constant(2.0f32, shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_t: Tile<f32, { [BM, BN] }> = broadcast_scalar(qk_scale / log2, shape![BM, BN]);

        let mut m_i: Tile<f32, { [BM, 1] }> = constant(f32::NEG_INFINITY, shape![BM, 1]);
        let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        let mut acc0: Tile<f32, { [BM, 128] }> = constant(0.0f32, shape![BM, 128]);
        let mut acc1: Tile<f32, { [BM, 128] }> = constant(0.0f32, shape![BM, 128]);
        let mut acc2: Tile<f32, { [BM, 128] }> = constant(0.0f32, shape![BM, 128]);

        let tq0: Tile<bf16, { [BM, 128] }> = q0
            .partition(shape![1, BM, 128])
            .load([batch_idx, q_m_idx, 0i32])
            .reshape(shape![BM, 128]);
        let tq1: Tile<bf16, { [BM, 128] }> = q1
            .partition(shape![1, BM, 128])
            .load([batch_idx, q_m_idx, 0i32])
            .reshape(shape![BM, 128]);
        let tq2: Tile<bf16, { [BM, 128] }> = q2
            .partition(shape![1, BM, 128])
            .load([batch_idx, q_m_idx, 0i32])
            .reshape(shape![BM, 128]);

        let seqlen: i32 = get_shape_dim(k0.shape(), 1i32);
        let mask_start: i32 = seqlen / BN;
        let tc: i32 = ceil_div(seqlen, BN);

        let k0_part = k0.partition(shape![1, BN, 128]);
        let k1_part = k1.partition(shape![1, BN, 128]);
        let k2_part = k2.partition(shape![1, BN, 128]);
        let v0_part = v0.partition(shape![1, BN, 128]);
        let v1_part = v1.partition(shape![1, BN, 128]);
        let v2_part = v2.partition(shape![1, BN, 128]);

        let offs_n_tile: Tile<i32, { [BN] }> = iota(shape![BN]);
        let offs_n_tile: Tile<i32, { [BM, BN] }> =
            offs_n_tile.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let seqlen_tile: Tile<i32, { [BM, BN] }> = seqlen.broadcast(shape![BM, BN]);
        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let mask_false: Tile<f32, { [BM, BN] }> = constant(f32::NEG_INFINITY, shape![BM, BN]);

        for j in 0i32..tc {
            let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
            let tk0_t: Tile<bf16, { [128, BN] }> = k0_part
                .load([batch_idx, j, 0i32])
                .reshape(shape![BN, 128])
                .transpose();
            qk = mma(tq0, tk0_t, qk);
            let tk1_t: Tile<bf16, { [128, BN] }> = k1_part
                .load([batch_idx, j, 0i32])
                .reshape(shape![BN, 128])
                .transpose();
            qk = mma(tq1, tk1_t, qk);
            let tk2_t: Tile<bf16, { [128, BN] }> = k2_part
                .load([batch_idx, j, 0i32])
                .reshape(shape![BN, 128])
                .transpose();
            qk = mma(tq2, tk2_t, qk);

            if EVEN_K == 0i32 && j >= mask_start {
                let offs_n: Tile<i32, { [BM, BN] }> =
                    broadcast_scalar(j * BN, shape![BM, BN]) + offs_n_tile;
                let mask: Tile<bool, { [BM, BN] }> = lt_tile(offs_n, seqlen_tile);
                qk = qk + select(mask, mask_true, mask_false);
            }

            qk = qk * qk_scale_t;
            let qk_max_1d: Tile<f32, { [BM] }> = reduce_max(qk, 1);
            let qk_max: Tile<f32, { [BM, 1] }> = qk_max_1d.reshape(shape![BM, 1]);
            let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max);
            let p: Tile<f32, { [BM, BN] }> =
                exp2(qk - m_ij.broadcast(shape![BM, BN]), ftz::Enabled);
            let l_ij_1d: Tile<f32, { [BM] }> = reduce_sum(p, 1);
            let l_ij: Tile<f32, { [BM, 1] }> = l_ij_1d.reshape(shape![BM, 1]);
            let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Enabled);
            l_i = l_i * alpha + l_ij;
            let alpha_b: Tile<f32, { [BM, 128] }> = alpha.broadcast(shape![BM, 128]);
            acc0 = acc0 * alpha_b;
            acc1 = acc1 * alpha_b;
            acc2 = acc2 * alpha_b;

            let p_bf16: Tile<bf16, { [BM, BN] }> = convert_tile(p);
            let tv0: Tile<bf16, { [BN, 128] }> =
                v0_part.load([batch_idx, j, 0i32]).reshape(shape![BN, 128]);
            let tv1: Tile<bf16, { [BN, 128] }> =
                v1_part.load([batch_idx, j, 0i32]).reshape(shape![BN, 128]);
            let tv2: Tile<bf16, { [BN, 128] }> =
                v2_part.load([batch_idx, j, 0i32]).reshape(shape![BN, 128]);
            acc0 = mma(p_bf16, tv0, acc0);
            acc1 = mma(p_bf16, tv1, acc1);
            acc2 = mma(p_bf16, tv2, acc2);
            m_i = m_ij;
        }

        let denom: Tile<f32, { [BM, 128] }> = l_i.broadcast(shape![BM, 128]);
        let r0: Tile<bf16, { [BM, 128] }> = convert_tile(true_div(acc0, denom));
        let r1: Tile<bf16, { [BM, 128] }> = convert_tile(true_div(acc1, denom));
        let r2: Tile<bf16, { [BM, 128] }> = convert_tile(true_div(acc2, denom));
        o0.store(r0.reshape(shape![1, BM, 128]));
        o1.store(r1.reshape(shape![1, BM, 128]));
        o2.store(r2.reshape(shape![1, BM, 128]));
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

pub(super) fn build_compile_options(occupancy: Option<i32>) -> CompileOptions {
    let mut opts = CompileOptions::default();
    if let Some(occ) = occupancy {
        opts = opts.occupancy(occ);
    }
    opts
}

pub(super) struct BshdMeta {
    pub(super) b: usize,
    pub(super) sq: usize,
    pub(super) h: usize,
    pub(super) sk: usize,
    pub(super) h_k: usize,
    pub(super) d: usize,
    pub(super) query_group_size: i32,
    pub(super) q_shape: Vec<i32>,
    pub(super) q_strides: Vec<i32>,
    pub(super) k_shape: Vec<i32>,
    pub(super) k_strides: Vec<i32>,
    pub(super) v_shape: Vec<i32>,
    pub(super) v_strides: Vec<i32>,
    pub(super) o_shape: Vec<i32>,
    pub(super) o_strides: Vec<i32>,
}

pub(super) fn validate_bshd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    v_strided: Option<(usize, usize)>,
) -> Result<BshdMeta> {
    check_bf16_cuda(q, "q")?;
    check_bf16_cuda(k, "k")?;
    check_bf16_cuda(v, "v")?;
    check_bf16_cuda(out, "out")?;

    let (b, sq, h, d) = q.dims4()?;
    let (bk, sk, h_k, dk) = k.dims4()?;
    if bk != b || dk != d || h_k == 0 || !h.is_multiple_of(h_k) || (d != 64 && d != 128) {
        bail!(
            "cutile_flash_attn_bshd invalid shapes: q={:?}, k={:?}, v={:?}",
            q.dims(),
            k.dims(),
            v.dims()
        );
    }
    if out.dims() != [b, sq, h, d] {
        bail!(
            "cutile_flash_attn_bshd out mismatch: expected [{b}, {sq}, {h}, {d}], got {:?}",
            out.dims()
        );
    }

    let (v_row_stride, v_col_offset) = match v_strided {
        None => {
            let (bv, sv, h_v, dv) = v.dims4()?;
            if bv != b || sv != sk || h_v != h_k || dv != d {
                bail!("cutile_flash_attn_bshd v shape mismatch: {:?}", v.dims());
            }
            (h_k * d, 0)
        }
        Some((stride, offset)) => {
            if !offset.is_multiple_of(8) || !stride.is_multiple_of(8) {
                bail!(
                    "cutile_flash_attn_bshd_strided_v requires 16-byte aligned V offset/stride (offset={offset}, stride={stride})"
                );
            }
            (stride, offset)
        }
    };
    let _ = v_col_offset;

    let q_row = (h * d) as i32;
    let k_row = (h_k * d) as i32;
    let v_row = v_row_stride as i32;
    let d_i = d as i32;
    Ok(BshdMeta {
        b,
        sq,
        h,
        sk,
        h_k,
        d,
        query_group_size: (h / h_k) as i32,
        q_shape: vec![b as i32, h as i32, sq as i32, d_i],
        q_strides: vec![sq as i32 * q_row, d_i, q_row, 1],
        k_shape: vec![b as i32, h_k as i32, sk as i32, d_i],
        k_strides: vec![sk as i32 * k_row, d_i, k_row, 1],
        v_shape: vec![b as i32, h_k as i32, sk as i32, d_i],
        v_strides: vec![sk as i32 * v_row, d_i, v_row, 1],
        o_shape: vec![b as i32, sq as i32, q_row],
        o_strides: vec![sq as i32 * q_row, q_row, 1],
    })
}

#[allow(clippy::too_many_arguments)]
fn launch_bshd_jit_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    scale: f32,
    is_causal: bool,
    v_strided: Option<(usize, usize)>,
    bm: usize,
    bn: usize,
    occupancy: Option<i32>,
) -> Result<()> {
    let meta = validate_bshd(q, k, v, out, v_strided)?;
    let even_k = i32::from(meta.sk.is_multiple_of(bn));
    let causal_i = i32::from(is_causal);
    let v_off_bytes = v_strided.map_or(0u64, |(_, off)| (off * 2) as u64);

    let stream = q.device().as_cuda_device()?.cuda_stream();
    let (sq_st, lq) = q.storage_and_layout();
    let (sk_st, lk) = k.storage_and_layout();
    let (sv_st, lv) = v.storage_and_layout();
    let (so_st, lo) = out.storage_and_layout();
    let (Storage::Cuda(cs_q), Storage::Cuda(cs_k), Storage::Cuda(cs_v), Storage::Cuda(cs_o)) =
        (&*sq_st, &*sk_st, &*sv_st, &*so_st)
    else {
        bail!("cutile_flash_attn_bshd expects CUDA storage");
    };

    let (qp, _gq) = bf16_ptr(cs_q, lq, &stream)?;
    let (kp, _gk) = bf16_ptr(cs_k, lk, &stream)?;
    let (vp_base, _gv) = bf16_ptr(cs_v, lv, &stream)?;
    let (op, _go) = bf16_ptr(cs_o, lo, &stream)?;
    let vp = vp_base + v_off_bytes;

    let (ctx, cutile_stream) = borrow_context_and_stream(&stream);
    // SAFETY: Pointers are live, contiguous BF16 CUDA buffers held by guards above; `op` is disjoint.
    let (q_t, k_t, v_t, mut o_t) = unsafe {
        (
            CutileTensor::<bf16>::borrow_raw_parts(qp, ctx.clone(), meta.q_shape, meta.q_strides),
            CutileTensor::<bf16>::borrow_raw_parts(kp, ctx.clone(), meta.k_shape, meta.k_strides),
            CutileTensor::<bf16>::borrow_raw_parts(vp, ctx.clone(), meta.v_shape, meta.v_strides),
            CutileTensor::<bf16>::borrow_raw_parts(op, ctx, meta.o_shape, meta.o_strides),
        )
    };

    let _ = (meta.b, meta.h, meta.h_k);
    let generics = vec![
        bm.to_string(),
        bn.to_string(),
        meta.d.to_string(),
        causal_i.to_string(),
        even_k.to_string(),
    ];
    let opts = build_compile_options(occupancy);
    let kernel_op = cutile_ext_kernels::fmha_bshd_bf16(
        (&mut o_t).partition([1, bm, meta.d]),
        &q_t,
        &k_t,
        &v_t,
        scale,
        meta.query_group_size,
    )
    .generics(generics)
    .compile_options(opts);
    let exec_ctx = ExecutionContext::new(cutile_stream);
    // SAFETY: All borrowed buffers remain valid and ordered on `cutile_stream` for the async enqueue.
    unsafe { kernel_op.execute(&exec_ctx) }
        .map_err(|e| candle_core::Error::Msg(format!("cutile fmha_bshd_bf16 failed: {e}")))?;
    Ok(())
}

pub fn cutile_flash_attn_bshd_bf16_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<()> {
    launch_bshd_jit_into(q, k, v, out, scale, is_causal, None, 64, 64, Some(2))
}

pub fn cutile_flash_attn_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    // SAFETY: Output tensor is fully overwritten by `cutile_flash_attn_bshd_bf16_into` before read.
    let out = unsafe { Tensor::empty(q.shape(), DType::BF16, q.device()) }?;
    cutile_flash_attn_bshd_bf16_into(&q, &k, &v, &out, scale, is_causal)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn cutile_flash_attn_bshd_strided_v_bf16_into(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    out: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<()> {
    launch_bshd_jit_into(
        q,
        k,
        v_packed,
        out,
        scale,
        is_causal,
        Some((v_row_stride, v_col_offset)),
        64,
        64,
        Some(2),
    )
}

pub fn cutile_flash_attn_bshd_strided_v_bf16(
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
    // SAFETY: Output tensor is fully overwritten by `cutile_flash_attn_bshd_strided_v_bf16_into`.
    let out = unsafe { Tensor::empty(q.shape(), DType::BF16, q.device()) }?;
    cutile_flash_attn_bshd_strided_v_bf16_into(
        &q,
        &k,
        &v_packed,
        v_row_stride,
        v_col_offset,
        &out,
        scale,
        is_causal,
    )?;
    Ok(out)
}

pub fn cutile_vae_attn_d384_qkv_bf16_tuned_into(
    qkv: &Tensor,
    out: &Tensor,
    scale: f32,
    bm: usize,
    bn: usize,
    occupancy: Option<i32>,
) -> Result<()> {
    check_bf16_cuda(qkv, "qkv")?;
    check_bf16_cuda(out, "out")?;

    let (b, hw, c3) = qkv.dims3()?;
    if c3 != 3 * 384 {
        bail!("cutile_vae_attn_d384_qkv_bf16 expected last dim 1152, got {c3}");
    }
    if out.dims() != [b, hw, 384] {
        bail!(
            "cutile_vae_attn_d384_qkv_bf16 out mismatch: expected [{b}, {hw}, 384], got {:?}",
            out.dims()
        );
    }

    let even_k = i32::from(hw.is_multiple_of(bn));
    let stream = qkv.device().as_cuda_device()?.cuda_stream();
    let (sq, lq) = qkv.storage_and_layout();
    let (so, lo) = out.storage_and_layout();
    let (Storage::Cuda(cs_q), Storage::Cuda(cs_o)) = (&*sq, &*so) else {
        bail!("cutile_vae_attn_d384_qkv_bf16 expects CUDA storage");
    };
    let (qkv_p, _gq) = bf16_ptr(cs_q, lq, &stream)?;
    let (out_p, _go) = bf16_ptr(cs_o, lo, &stream)?;

    let (ctx, cutile_stream) = borrow_context_and_stream(&stream);
    let view_shape = vec![b as i32, hw as i32, 128i32];
    let qkv_strides = vec![hw as i32 * 1152, 1152, 1];
    let out_strides = vec![hw as i32 * 384, 384, 1];

    let view_in = |col: u64| -> CutileTensor<bf16> {
        // SAFETY: `qkv_p + col*2` addresses a live 128-wide slice with stride 1152 inside `qkv`.
        unsafe {
            CutileTensor::<bf16>::borrow_raw_parts(
                qkv_p + col * 2,
                ctx.clone(),
                view_shape.clone(),
                qkv_strides.clone(),
            )
        }
    };
    let view_out = |col: u64| -> CutileTensor<bf16> {
        // SAFETY: `out_p + col*2` addresses a disjoint 128-wide slice with stride 384 inside `out`.
        unsafe {
            CutileTensor::<bf16>::borrow_raw_parts(
                out_p + col * 2,
                ctx.clone(),
                view_shape.clone(),
                out_strides.clone(),
            )
        }
    };

    let (mut o0, mut o1, mut o2) = (view_out(0), view_out(128), view_out(256));
    let (q0, q1, q2) = (view_in(0), view_in(128), view_in(256));
    let (k0, k1, k2) = (view_in(384), view_in(512), view_in(640));
    let (v0, v1, v2) = (view_in(768), view_in(896), view_in(1024));

    let generics = vec![bm.to_string(), bn.to_string(), even_k.to_string()];
    let opts = build_compile_options(occupancy);
    let kernel_op = cutile_ext_kernels::vae_attn_d384_bf16(
        (&mut o0).partition([1, bm, 128]),
        (&mut o1).partition([1, bm, 128]),
        (&mut o2).partition([1, bm, 128]),
        &q0,
        &q1,
        &q2,
        &k0,
        &k1,
        &k2,
        &v0,
        &v1,
        &v2,
        scale,
    )
    .generics(generics)
    .compile_options(opts);

    let exec_ctx = ExecutionContext::new(cutile_stream);
    // SAFETY: All borrowed views are live and ordered on `cutile_stream` for the async enqueue.
    unsafe { kernel_op.execute(&exec_ctx) }
        .map_err(|e| candle_core::Error::Msg(format!("cutile vae_attn_d384_bf16 failed: {e}")))?;
    Ok(())
}

pub fn cutile_vae_attn_d384_qkv_bf16_into(qkv: &Tensor, out: &Tensor, scale: f32) -> Result<()> {
    cutile_vae_attn_d384_qkv_bf16_tuned_into(qkv, out, scale, 32, 32, Some(2))
}

pub fn cutile_vae_attn_d384_qkv_bf16(qkv: &Tensor, scale: f32) -> Result<Tensor> {
    let qkv = qkv.contiguous()?;
    let (b, hw, c3) = qkv.dims3()?;
    if c3 != 3 * 384 {
        bail!("cutile_vae_attn_d384_qkv_bf16 expected last dim 1152, got {c3}");
    }
    // SAFETY: Output tensor is fully overwritten by `cutile_vae_attn_d384_qkv_bf16_into`.
    let out = unsafe { Tensor::empty((b, hw, 384), DType::BF16, qkv.device()) }?;
    cutile_vae_attn_d384_qkv_bf16_into(&qkv, &out, scale)?;
    Ok(out)
}
