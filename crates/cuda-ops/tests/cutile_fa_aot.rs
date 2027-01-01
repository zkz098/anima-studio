#![cfg(feature = "cuda")]

use anima_cuda_ops::{
    capture_cuda_graph, copy_tensor_inplace, cutile_fa_aot_bhsd_bf16, cutile_fa_aot_bshd_bf16,
    cutile_fa_aot_bshd_strided_v_bf16, cutile_fa_aot_supported, flash_attn_wmma_bf16,
    launch_cuda_graph,
};
use candle_core::{DType, Device, Result, Tensor};
use std::time::Instant;

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

fn repeat_kv_bhsd(x: &Tensor, repeat: usize) -> Result<Tensor> {
    if repeat == 1 {
        return Ok(x.clone());
    }
    let (b, h_k, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .broadcast_as((b, h_k, repeat, s, d))?
        .contiguous()?
        .reshape((b, h_k * repeat, s, d))
}

fn sdpa_ref_bhsd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (_b, h, sq, _d) = q.dims4()?;
    let (_bk, h_k, sk, _dk) = k.dims4()?;
    let qf = q.to_dtype(DType::F32)?;
    let kf = repeat_kv_bhsd(&k.to_dtype(DType::F32)?, h / h_k)?;
    let vf = repeat_kv_bhsd(&v.to_dtype(DType::F32)?, h / h_k)?;
    let mut scores = (qf.matmul(&kf.transpose(2, 3)?.contiguous()?)? * scale as f64)?;
    if is_causal {
        let mut mask = vec![0.0f32; sq * sk];
        for i in 0..sq {
            for j in (i + 1)..sk {
                mask[i * sk + j] = f32::NEG_INFINITY;
            }
        }
        let mt = Tensor::from_vec(mask, (1, 1, sq, sk), q.device())?;
        scores = scores.broadcast_add(&mt)?;
    }
    let max = scores.max_keepdim(scores.rank() - 1)?;
    let exp = scores.broadcast_sub(&max)?.exp()?;
    let sum = exp.sum_keepdim(scores.rank() - 1)?;
    let attn = exp.broadcast_div(&sum)?;
    attn.matmul(&vf)
}

#[test]
fn cutile_fa_aot_all_16_cubins_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    if !cutile_fa_aot_supported(&dev) {
        println!("SKIP: GPU does not match embedded sm_120 cubins");
        return Ok(());
    }
    println!("\n=== Pure-Driver AOT cutile FA (16 sm_120 cubins vs F32 SDPA reference) ===");

    for d in [64usize, 128usize] {
        for is_causal in [false, true] {
            for even_k in [false, true] {
                let (b, h, h_k) = (2usize, 16usize, 4usize);
                let sq = if even_k { 128 } else { 137 };
                let sk = if is_causal {
                    sq
                } else if even_k {
                    128
                } else {
                    193
                };
                let scale = (d as f64).powf(-0.5) as f32;

                // BSHD
                let q = Tensor::randn(0.0f32, 0.5, (b, sq, h, d), &dev)?.to_dtype(DType::BF16)?;
                let k = Tensor::randn(0.0f32, 0.5, (b, sk, h_k, d), &dev)?.to_dtype(DType::BF16)?;
                let v = Tensor::randn(0.0f32, 0.5, (b, sk, h_k, d), &dev)?.to_dtype(DType::BF16)?;
                let ref_bshd = sdpa_ref_bhsd(
                    &q.transpose(1, 2)?.contiguous()?,
                    &k.transpose(1, 2)?.contiguous()?,
                    &v.transpose(1, 2)?.contiguous()?,
                    scale,
                    is_causal,
                )?
                .transpose(1, 2)?
                .contiguous()?;
                let aot_bshd = cutile_fa_aot_bshd_bf16(&q, &k, &v, scale, is_causal)?;
                dev.synchronize()?;
                let cos = cosine_sim(&to_f32_vec(&aot_bshd)?, &to_f32_vec(&ref_bshd)?);
                let err = max_abs_err(&to_f32_vec(&aot_bshd)?, &to_f32_vec(&ref_bshd)?);
                println!(
                    "  BSHD D={d:>3} causal={is_causal:<5} even_k={even_k:<5} [{b},{sq}/{sk},H={h}/{h_k}]: cos={cos:.7} err={err:.5}"
                );
                assert!(
                    cos > 0.9995 && err < 0.05,
                    "BSHD mismatch cos={cos} err={err}"
                );

                // BHSD
                let qb = Tensor::randn(0.0f32, 0.5, (b, h, sq, d), &dev)?.to_dtype(DType::BF16)?;
                let kb =
                    Tensor::randn(0.0f32, 0.5, (b, h_k, sk, d), &dev)?.to_dtype(DType::BF16)?;
                let vb =
                    Tensor::randn(0.0f32, 0.5, (b, h_k, sk, d), &dev)?.to_dtype(DType::BF16)?;
                let ref_bhsd = sdpa_ref_bhsd(&qb, &kb, &vb, scale, is_causal)?;
                let aot_bhsd = cutile_fa_aot_bhsd_bf16(&qb, &kb, &vb, scale, is_causal)?;
                dev.synchronize()?;
                let cos_b = cosine_sim(&to_f32_vec(&aot_bhsd)?, &to_f32_vec(&ref_bhsd)?);
                let err_b = max_abs_err(&to_f32_vec(&aot_bhsd)?, &to_f32_vec(&ref_bhsd)?);
                println!(
                    "  BHSD D={d:>3} causal={is_causal:<5} even_k={even_k:<5} [{b},H={h}/{h_k},{sq}/{sk}]: cos={cos_b:.7} err={err_b:.5}"
                );
                assert!(
                    cos_b > 0.9995 && err_b < 0.05,
                    "BHSD mismatch cos={cos_b} err={err_b}"
                );
            }
        }
    }

    // Strided V with 16-byte-only aligned offset (v_col_offset = 8 elems = 16 bytes, NOT 256B!)
    let (b, sq, sk, h, h_k, d) = (2usize, 137usize, 193usize, 16usize, 4usize, 128usize);
    let q = Tensor::randn(0.0f32, 0.5, (b, sq, h, d), &dev)?.to_dtype(DType::BF16)?;
    let k = Tensor::randn(0.0f32, 0.5, (b, sk, h_k, d), &dev)?.to_dtype(DType::BF16)?;
    let v_col_offset = 8usize;
    let row_stride = h_k * d + 24;
    let v_packed = Tensor::randn(0.0f32, 0.5, (b, sk, row_stride), &dev)?.to_dtype(DType::BF16)?;
    let v_slice = v_packed
        .narrow(2, v_col_offset, h_k * d)?
        .contiguous()?
        .reshape((b, sk, h_k, d))?;
    let scale = (d as f64).powf(-0.5) as f32;
    let ref_sv = sdpa_ref_bhsd(
        &q.transpose(1, 2)?.contiguous()?,
        &k.transpose(1, 2)?.contiguous()?,
        &v_slice.transpose(1, 2)?.contiguous()?,
        scale,
        false,
    )?
    .transpose(1, 2)?
    .contiguous()?;
    let aot_sv = cutile_fa_aot_bshd_strided_v_bf16(
        &q,
        &k,
        &v_packed,
        row_stride,
        v_col_offset,
        scale,
        false,
    )?;
    dev.synchronize()?;
    let cos_sv = cosine_sim(&to_f32_vec(&aot_sv)?, &to_f32_vec(&ref_sv)?);
    let err_sv = max_abs_err(&to_f32_vec(&aot_sv)?, &to_f32_vec(&ref_sv)?);
    println!(
        "  Strided-V (16B-only offset=8, stride={row_stride}): cos={cos_sv:.7} err={err_sv:.5}"
    );
    assert!(cos_sv > 0.9995 && err_sv < 0.05);
    Ok(())
}

#[test]
fn cutile_fa_aot_cuda_graph_capture_and_replay() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    if !cutile_fa_aot_supported(&dev) {
        return Ok(());
    }
    let (b, s, h, d) = (2usize, 512usize, 8usize, 128usize);
    let scale = (d as f64).powf(-0.5) as f32;

    // BSHD graph capture/replay
    let q = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
    let k = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
    let v = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
    let eager = cutile_fa_aot_bshd_bf16(&q, &k, &v, scale, false)?;
    let out_g = Tensor::zeros(q.shape(), DType::BF16, &dev)?;
    dev.synchronize()?;
    let mut kept_bshd: Option<Tensor> = None;
    let g_bshd = capture_cuda_graph(&dev, || {
        let tmp = cutile_fa_aot_bshd_bf16(&q, &k, &v, scale, false)?;
        copy_tensor_inplace(&out_g, &tmp)?;
        kept_bshd = Some(tmp);
        Ok(())
    })?;
    launch_cuda_graph(&g_bshd, &dev)?;
    dev.synchronize()?;
    drop(kept_bshd);
    let err_bshd = max_abs_err(&to_f32_vec(&eager)?, &to_f32_vec(&out_g)?);
    println!("CUDA Graph AOT BSHD: max_err={err_bshd:.6}");
    assert_eq!(err_bshd, 0.0);

    // BHSD graph capture/replay
    let qb = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
    let kb = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
    let vb = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
    let eager_b = cutile_fa_aot_bhsd_bf16(&qb, &kb, &vb, scale, true)?;
    let out_gb = Tensor::zeros(qb.shape(), DType::BF16, &dev)?;
    dev.synchronize()?;
    let mut kept_bhsd: Option<Tensor> = None;
    let g_bhsd = capture_cuda_graph(&dev, || {
        let tmp = cutile_fa_aot_bhsd_bf16(&qb, &kb, &vb, scale, true)?;
        copy_tensor_inplace(&out_gb, &tmp)?;
        kept_bhsd = Some(tmp);
        Ok(())
    })?;
    launch_cuda_graph(&g_bhsd, &dev)?;
    dev.synchronize()?;
    drop(kept_bhsd);
    let err_bhsd = max_abs_err(&to_f32_vec(&eager_b)?, &to_f32_vec(&out_gb)?);
    println!("CUDA Graph AOT BHSD: max_err={err_bhsd:.6}");
    assert_eq!(err_bhsd, 0.0);
    Ok(())
}

#[test]
fn cutile_fa_aot_release_bench() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    if !cutile_fa_aot_supported(&dev) {
        return Ok(());
    }
    let iters = 20usize;
    println!("\n=== Pure-Driver AOT cutile FA vs WMMA Benchmark ===");

    for &(b, s, h, d, is_bshd) in &[
        (2usize, 4096usize, 16usize, 128usize, true),
        (2usize, 4096usize, 16usize, 128usize, false),
        (2usize, 4096usize, 16usize, 64usize, true),
    ] {
        let scale = (d as f64).powf(-0.5) as f32;
        if is_bshd {
            let q = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let qb = q.transpose(1, 2)?.contiguous()?;
            let kb = k.transpose(1, 2)?.contiguous()?;
            let vb = v.transpose(1, 2)?.contiguous()?;
            for _ in 0..5 {
                let _ = flash_attn_wmma_bf16(&qb, &kb, &vb, scale, false)?;
                let _ = cutile_fa_aot_bshd_bf16(&q, &k, &v, scale, false)?;
            }
            dev.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = flash_attn_wmma_bf16(&qb, &kb, &vb, scale, false)?;
            }
            dev.synchronize()?;
            let wmma_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = cutile_fa_aot_bshd_bf16(&q, &k, &v, scale, false)?;
            }
            dev.synchronize()?;
            let aot_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!(
                "  BSHD [{b},{s},{h},{d}]: wmma_bhsd={wmma_ms:.3}ms | cutile_aot={aot_ms:.3}ms ({:.2}x)",
                wmma_ms / aot_ms
            );
        } else {
            let q = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
            for _ in 0..5 {
                let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
                let _ = cutile_fa_aot_bhsd_bf16(&q, &k, &v, scale, false)?;
            }
            dev.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
            }
            dev.synchronize()?;
            let wmma_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = cutile_fa_aot_bhsd_bf16(&q, &k, &v, scale, false)?;
            }
            dev.synchronize()?;
            let aot_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!(
                "  BHSD [{b},{h},{s},{d}]: wmma={wmma_ms:.3}ms | cutile_aot={aot_ms:.3}ms ({:.2}x)",
                wmma_ms / aot_ms
            );
        }
    }
    Ok(())
}
