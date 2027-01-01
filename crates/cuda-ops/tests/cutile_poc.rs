#![cfg(all(feature = "cuda", feature = "cutile"))]

use anima_cuda_ops::{
    capture_cuda_graph, cutile_flash_attn_bf16, cutile_flash_attn_bf16_into,
    cutile_flash_attn_bf16_tuned_into, cutile_rmsnorm_bf16, cutile_rmsnorm_bf16_into,
    cutile_rmsnorm_bf16_tuned_into, flash_attn_bf16, flash_attn_fa2, fused_rmsnorm_bf16,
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

fn run_with_large_stack<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(f)
        .expect("spawn thread with 16 MiB stack")
        .join()
        .expect("thread panicked")
}

#[test]
fn cutile_rmsnorm_accuracy_jit_and_bench() -> Result<()> {
    run_with_large_stack(|| {
        let _ = cutile::jit_cache::enable_default();
        let dev = Device::new_cuda(0)?;
        let eps = 1e-6f32;

        println!("\n=== BF16 RMSNorm PoC (cutile-rs vs CUDA C++) ===");
        for &(rows, d) in &[(8192usize, 128usize), (4096usize, 2048usize)] {
            let x = Tensor::randn(0.0f32, 1.0, (rows, d), &dev)?.to_dtype(DType::BF16)?;
            let w = Tensor::randn(0.5f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
            dev.synchronize()?;

            // Reference CUDA C++ kernel
            let ref_out = fused_rmsnorm_bf16(&x, &w, eps)?;
            dev.synchronize()?;

            // Cold launch (includes JIT compile or disk cache load)
            let t0 = Instant::now();
            let ct_out = cutile_rmsnorm_bf16(&x, &w, eps)?;
            dev.synchronize()?;
            let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

            // Accuracy
            let ref_v = to_f32_vec(&ref_out)?;
            let ct_v = to_f32_vec(&ct_out)?;
            let cos = cosine_sim(&ct_v, &ref_v);
            let err = max_abs_err(&ct_v, &ref_v);
            assert!(cos > 0.99999, "RMSNorm [{rows}, {d}] cos={cos}");
            assert!(err < 0.05, "RMSNorm [{rows}, {d}] max_err={err}");

            // Warmup both
            let iters = 100usize;
            for _ in 0..10 {
                let _ = fused_rmsnorm_bf16(&x, &w, eps)?;
                let _ = cutile_rmsnorm_bf16(&x, &w, eps)?;
            }
            dev.synchronize()?;

            // Bench CUDA C++
            let t_cu = Instant::now();
            for _ in 0..iters {
                let _ = fused_rmsnorm_bf16(&x, &w, eps)?;
            }
            dev.synchronize()?;
            let cu_ms = t_cu.elapsed().as_secs_f64() * 1e3 / iters as f64;

            // Bench cutile
            let t_ct = Instant::now();
            for _ in 0..iters {
                let _ = cutile_rmsnorm_bf16(&x, &w, eps)?;
            }
            dev.synchronize()?;
            let ct_ms = t_ct.elapsed().as_secs_f64() * 1e3 / iters as f64;

            // Also bench zero-alloc `_into` path
            // SAFETY: Output buffer is overwritten by `cutile_rmsnorm_bf16_into` before any read.
            let out_buf = unsafe { Tensor::empty(x.shape(), DType::BF16, &dev) }?;
            for _ in 0..10 {
                cutile_rmsnorm_bf16_into(&x, &w, &out_buf, eps)?;
            }
            dev.synchronize()?;
            let t_ct_into = Instant::now();
            for _ in 0..iters {
                cutile_rmsnorm_bf16_into(&x, &w, &out_buf, eps)?;
            }
            dev.synchronize()?;
            let ct_into_ms = t_ct_into.elapsed().as_secs_f64() * 1e3 / iters as f64;

            println!(
                "RMSNorm [{rows}x{d}]: cold={cold_ms:.2}ms | cuda={cu_ms:.4}ms | cutile={ct_ms:.4}ms ({:.2}x) | cutile_into={ct_into_ms:.4}ms ({:.2}x) | cos={cos:.7} max_err={err:.5}",
                cu_ms / ct_ms,
                cu_ms / ct_into_ms
            );
        }
        println!(
            "JIT cache stats (after RMSNorm): {:?}",
            cutile::jit_cache::stats()
        );
        Ok(())
    })
}

#[test]
fn cutile_flash_attn_accuracy_jit_and_bench() -> Result<()> {
    run_with_large_stack(|| {
        let _ = cutile::jit_cache::enable_default();
        let dev = Device::new_cuda(0)?;

        println!("\n=== BF16 FlashAttention PoC (cutile-rs vs FA2 vs WMMA) ===");
        // Accuracy checks on smaller shape: causal & non-causal
        for &is_causal in &[false, true] {
            let (b, h, s, d) = (2usize, 4usize, 128usize, 128usize);
            let q = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;

            let ref_fa2 = flash_attn_fa2(&q, &k, &v, scale, is_causal)?;
            dev.synchronize()?;

            let t0 = Instant::now();
            let ct = cutile_flash_attn_bf16(&q, &k, &v, scale, is_causal)?;
            dev.synchronize()?;
            let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

            let ref_v = to_f32_vec(&ref_fa2)?;
            let ct_v = to_f32_vec(&ct)?;
            let cos = cosine_sim(&ct_v, &ref_v);
            let err = max_abs_err(&ct_v, &ref_v);
            println!(
                "FMHA [{b},{h},{s},{d}] causal={is_causal}: cold={cold_ms:.2}ms | cos={cos:.7} max_err={err:.5}"
            );
            assert!(cos > 0.9995, "FMHA causal={is_causal} cos={cos}");
            assert!(err < 0.05, "FMHA causal={is_causal} max_err={err}");
        }

        // Benchmark at DiT 1024x1024 self-attention shape: [B=2, H=16, S=4096, D=128]
        let (b, h, s, d) = (2usize, 16usize, 4096usize, 128usize);
        let q = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = (d as f64).powf(-0.5) as f32;

        let ref_fa2 = flash_attn_fa2(&q, &k, &v, scale, false)?;
        let _ = flash_attn_bf16(&q, &k, &v, scale, false)?;
        dev.synchronize()?;

        let t0 = Instant::now();
        let ct_out = cutile_flash_attn_bf16(&q, &k, &v, scale, false)?;
        dev.synchronize()?;
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;

        let ref_v = to_f32_vec(&ref_fa2)?;
        let ct_v = to_f32_vec(&ct_out)?;
        let cos = cosine_sim(&ct_v, &ref_v);
        let err = max_abs_err(&ct_v, &ref_v);
        assert!(cos > 0.9995, "FMHA 4096 cos={cos}");
        assert!(err < 0.05, "FMHA 4096 max_err={err}");

        let iters = 20usize;
        for _ in 0..5 {
            let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
            let _ = flash_attn_bf16(&q, &k, &v, scale, false)?;
            let _ = cutile_flash_attn_bf16(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;

        let t_fa2 = Instant::now();
        for _ in 0..iters {
            let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let fa2_ms = t_fa2.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t_wmma = Instant::now();
        for _ in 0..iters {
            let _ = flash_attn_bf16(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let wmma_ms = t_wmma.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t_ct = Instant::now();
        for _ in 0..iters {
            let _ = cutile_flash_attn_bf16(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let ct_ms = t_ct.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // SAFETY: Output buffer is overwritten by `cutile_flash_attn_bf16_into` before any read.
        let out_buf = unsafe { Tensor::empty(q.shape(), DType::BF16, &dev) }?;
        for _ in 0..5 {
            cutile_flash_attn_bf16_into(&q, &k, &v, &out_buf, scale, false)?;
        }
        dev.synchronize()?;
        let t_ct_into = Instant::now();
        for _ in 0..iters {
            cutile_flash_attn_bf16_into(&q, &k, &v, &out_buf, scale, false)?;
        }
        dev.synchronize()?;
        let ct_into_ms = t_ct_into.elapsed().as_secs_f64() * 1e3 / iters as f64;

        println!(
            "FMHA [{b},{h},{s},{d}]: cold={cold_ms:.2}ms | fa2={fa2_ms:.3}ms | wmma={wmma_ms:.3}ms | cutile={ct_ms:.3}ms (vs fa2 {:.2}x) | cutile_into={ct_into_ms:.3}ms (vs fa2 {:.2}x) | cos={cos:.7} max_err={err:.5}",
            fa2_ms / ct_ms,
            fa2_ms / ct_into_ms
        );
        println!(
            "JIT cache stats (after FMHA): {:?}",
            cutile::jit_cache::stats()
        );
        Ok(())
    })
}

#[test]
fn cutile_cuda_graph_capture_and_replay() -> Result<()> {
    run_with_large_stack(|| {
        let _ = cutile::jit_cache::enable_default();
        let dev = Device::new_cuda(0)?;
        let eps = 1e-6f32;

        println!("\n=== CUDA Graph Capture & Replay PoC ===");

        // 1. RMSNorm CUDA Graph capture & replay
        let (rows, d) = (1024usize, 2048usize);
        let x = Tensor::randn(0.0f32, 1.0, (rows, d), &dev)?.to_dtype(DType::BF16)?;
        let w = Tensor::randn(0.5f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
        // SAFETY: Output buffer is overwritten by `cutile_rmsnorm_bf16_into` before any read.
        let out_eager = unsafe { Tensor::empty(x.shape(), DType::BF16, &dev) }?;
        let out_graph = Tensor::zeros(x.shape(), DType::BF16, &dev)?;

        // Warm up JIT BEFORE entering CUDA Graph capture.
        cutile_rmsnorm_bf16_into(&x, &w, &out_eager, eps)?;
        dev.synchronize()?;

        let graph_rms =
            capture_cuda_graph(&dev, || cutile_rmsnorm_bf16_into(&x, &w, &out_graph, eps))?;
        launch_cuda_graph(&graph_rms, &dev)?;
        dev.synchronize()?;

        let eager_v = to_f32_vec(&out_eager)?;
        let graph_v = to_f32_vec(&out_graph)?;
        let err = max_abs_err(&eager_v, &graph_v);
        println!("CUDA Graph RMSNorm [{rows}x{d}]: max_err={err:.6}");
        assert!(err < 1e-4, "Graph RMSNorm mismatch: max_err={err}");

        // 2. FlashAttention CUDA Graph capture & replay
        let (b, h, s, hd) = (2usize, 8usize, 512usize, 128usize);
        let q = Tensor::randn(0.0f32, 0.5, (b, h, s, hd), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h, s, hd), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h, s, hd), &dev)?.to_dtype(DType::BF16)?;
        let scale = (hd as f64).powf(-0.5) as f32;
        // SAFETY: Output buffer is overwritten by `cutile_flash_attn_bf16_into` before any read.
        let out_attn_eager = unsafe { Tensor::empty(q.shape(), DType::BF16, &dev) }?;
        let out_attn_graph = Tensor::zeros(q.shape(), DType::BF16, &dev)?;

        // Warm up JIT BEFORE entering CUDA Graph capture.
        cutile_flash_attn_bf16_into(&q, &k, &v, &out_attn_eager, scale, false)?;
        dev.synchronize()?;

        let graph_attn = capture_cuda_graph(&dev, || {
            cutile_flash_attn_bf16_into(&q, &k, &v, &out_attn_graph, scale, false)
        })?;
        launch_cuda_graph(&graph_attn, &dev)?;
        dev.synchronize()?;

        let eager_a = to_f32_vec(&out_attn_eager)?;
        let graph_a = to_f32_vec(&out_attn_graph)?;
        let err_a = max_abs_err(&eager_a, &graph_a);
        println!("CUDA Graph FMHA [{b},{h},{s},{hd}]: max_err={err_a:.6}");
        assert!(err_a < 1e-4, "Graph FMHA mismatch: max_err={err_a}");

        Ok(())
    })
}

#[test]
fn cutile_tuning_sweep() -> Result<()> {
    run_with_large_stack(|| {
        let _ = cutile::jit_cache::enable_default();
        let dev = Device::new_cuda(0)?;

        println!("\n=== FMHA [2,16,4096,128] Tuning Sweep (Release, ftz::Enabled) ===");
        let (b, h, s, d) = (2usize, 16usize, 4096usize, 128usize);
        let q = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = (d as f64).powf(-0.5) as f32;

        let ref_fa2 = flash_attn_fa2(&q, &k, &v, scale, false)?;
        let _ = flash_attn_bf16(&q, &k, &v, scale, false)?;
        let ref_v = to_f32_vec(&ref_fa2)?;
        dev.synchronize()?;

        let fa2_iters = 20usize;
        for _ in 0..5 {
            let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
            let _ = flash_attn_bf16(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let t_fa2 = Instant::now();
        for _ in 0..fa2_iters {
            let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let fa2_ms = t_fa2.elapsed().as_secs_f64() * 1e3 / fa2_iters as f64;
        let t_wmma = Instant::now();
        for _ in 0..fa2_iters {
            let _ = flash_attn_bf16(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let wmma_ms = t_wmma.elapsed().as_secs_f64() * 1e3 / fa2_iters as f64;
        println!("Baseline: fa2={fa2_ms:.3}ms | wmma={wmma_ms:.3}ms");

        // SAFETY: Output buffer is overwritten by each kernel launch before any read.
        let out_buf = unsafe { Tensor::empty(q.shape(), DType::BF16, &dev) }?;
        let fmha_configs: &[(usize, usize, Option<i32>)] = &[
            (64, 64, None),
            (64, 64, Some(1)),
            (64, 64, Some(2)),
            (128, 64, None),
            (128, 64, Some(1)),
            (128, 64, Some(2)),
            (64, 128, None),
            (64, 128, Some(1)),
            (128, 128, None),
            (128, 128, Some(1)),
            (256, 64, None),
            (256, 64, Some(1)),
        ];

        for &(bm, bn, occ) in fmha_configs {
            let t0 = Instant::now();
            match cutile_flash_attn_bf16_tuned_into(&q, &k, &v, &out_buf, scale, false, bm, bn, occ)
            {
                Ok(()) => {
                    if let Err(e) = dev.synchronize() {
                        println!("  BM={bm:>3} BN={bn:>3} occ={occ:?} -> SYNC ERR: {e}");
                        continue;
                    }
                    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let ct_v = to_f32_vec(&out_buf)?;
                    let cos = cosine_sim(&ct_v, &ref_v);
                    let err = max_abs_err(&ct_v, &ref_v);
                    if cos <= 0.9995 || err >= 0.05 {
                        println!(
                            "  BM={bm:>3} BN={bn:>3} occ={occ:?} -> ACCURACY FAIL cos={cos:.7} max_err={err:.5}"
                        );
                        continue;
                    }
                    for _ in 0..5 {
                        cutile_flash_attn_bf16_tuned_into(
                            &q, &k, &v, &out_buf, scale, false, bm, bn, occ,
                        )?;
                    }
                    dev.synchronize()?;
                    let t = Instant::now();
                    for _ in 0..fa2_iters {
                        cutile_flash_attn_bf16_tuned_into(
                            &q, &k, &v, &out_buf, scale, false, bm, bn, occ,
                        )?;
                    }
                    dev.synchronize()?;
                    let avg_ms = t.elapsed().as_secs_f64() * 1e3 / fa2_iters as f64;
                    println!(
                        "  BM={bm:>3} BN={bn:>3} occ={occ:?}: cold={cold_ms:>7.2}ms | avg={avg_ms:.3}ms | vs_fa2={:.2}x | cos={cos:.7} max_err={err:.5}",
                        fa2_ms / avg_ms
                    );
                }
                Err(e) => {
                    println!("  BM={bm:>3} BN={bn:>3} occ={occ:?} -> COMPILE/LAUNCH ERR: {e}");
                }
            }
        }

        println!("\n=== RMSNorm Tuning Sweep (Release, ftz::Enabled) ===");
        let eps = 1e-6f32;
        type RmsSweepEntry<'a> = (usize, usize, &'a [(usize, Option<i32>)]);
        let rms_sweeps: &[RmsSweepEntry<'_>] = &[
            (
                8192,
                128,
                &[
                    (1, None),
                    (1, Some(2)),
                    (4, None),
                    (4, Some(2)),
                    (8, None),
                    (8, Some(2)),
                    (16, None),
                    (16, Some(2)),
                    (32, None),
                    (32, Some(2)),
                ],
            ),
            (
                4096,
                2048,
                &[
                    (1, None),
                    (1, Some(2)),
                    (2, None),
                    (2, Some(2)),
                    (4, None),
                    (4, Some(2)),
                ],
            ),
        ];

        for &(rows, dim, cfgs) in rms_sweeps {
            let x = Tensor::randn(0.0f32, 1.0, (rows, dim), &dev)?.to_dtype(DType::BF16)?;
            let w = Tensor::randn(0.5f32, 0.2, (dim,), &dev)?.to_dtype(DType::BF16)?;
            // SAFETY: Output buffer is overwritten by each kernel launch before any read.
            let out_buf = unsafe { Tensor::empty(x.shape(), DType::BF16, &dev) }?;
            let ref_out = fused_rmsnorm_bf16(&x, &w, eps)?;
            let ref_v = to_f32_vec(&ref_out)?;
            dev.synchronize()?;

            let iters = 100usize;
            for _ in 0..10 {
                let _ = fused_rmsnorm_bf16(&x, &w, eps)?;
            }
            dev.synchronize()?;
            let t_cu = Instant::now();
            for _ in 0..iters {
                let _ = fused_rmsnorm_bf16(&x, &w, eps)?;
            }
            dev.synchronize()?;
            let cu_ms = t_cu.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("RMSNorm [{rows}x{dim}] baseline: cuda={cu_ms:.4}ms");

            for &(bm, occ) in cfgs.iter() {
                let t0 = Instant::now();
                match cutile_rmsnorm_bf16_tuned_into(&x, &w, &out_buf, eps, bm, occ) {
                    Ok(()) => {
                        if let Err(e) = dev.synchronize() {
                            println!("  BM={bm:>2} occ={occ:?} -> SYNC ERR: {e}");
                            continue;
                        }
                        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
                        let ct_v = to_f32_vec(&out_buf)?;
                        let cos = cosine_sim(&ct_v, &ref_v);
                        let err = max_abs_err(&ct_v, &ref_v);
                        if cos <= 0.99999 {
                            println!(
                                "  BM={bm:>2} occ={occ:?} -> ACCURACY FAIL cos={cos:.7} max_err={err:.5}"
                            );
                            continue;
                        }
                        for _ in 0..10 {
                            cutile_rmsnorm_bf16_tuned_into(&x, &w, &out_buf, eps, bm, occ)?;
                        }
                        dev.synchronize()?;
                        let t = Instant::now();
                        for _ in 0..iters {
                            cutile_rmsnorm_bf16_tuned_into(&x, &w, &out_buf, eps, bm, occ)?;
                        }
                        dev.synchronize()?;
                        let avg_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
                        println!(
                            "  BM={bm:>2} occ={occ:?}: cold={cold_ms:>6.2}ms | avg={avg_ms:.4}ms | vs_cuda={:.2}x | cos={cos:.7} max_err={err:.5}",
                            cu_ms / avg_ms
                        );
                    }
                    Err(e) => {
                        println!("  BM={bm:>2} occ={occ:?} -> COMPILE/LAUNCH ERR: {e}");
                    }
                }
            }
        }

        println!(
            "\nJIT cache stats (after sweep): {:?}",
            cutile::jit_cache::stats()
        );
        Ok(())
    })
}
