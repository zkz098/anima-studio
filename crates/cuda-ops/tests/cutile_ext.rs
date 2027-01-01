#![cfg(all(feature = "cuda", feature = "cutile"))]

use anima_cuda_ops::{
    AotFmhaBshdModule, capture_cuda_graph, compile_fmha_bshd_aot_cubin,
    cutile_flash_attn_bshd_bf16, cutile_flash_attn_bshd_bf16_into,
    cutile_flash_attn_bshd_strided_v_bf16, cutile_vae_attn_d384_qkv_bf16,
    cutile_vae_attn_d384_qkv_bf16_into, cutile_vae_attn_d384_qkv_bf16_tuned_into,
    flash_attn_fa2_bshd, flash_attn_fa2_bshd_strided_v, launch_cuda_graph, vae_attn_d384_qkv_bf16,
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
fn cutile_bshd_and_strided_v_accuracy_and_bench() -> Result<()> {
    run_with_large_stack(|| {
        let _ = cutile::jit_cache::enable_default();
        let dev = Device::new_cuda(0)?;
        println!("\n=== BSHD FMHA (Zero-Transpose, GQA, Non-Divisible, Strided V) ===");

        // 1. GQA + non-divisible Sq/Sk + causal/non-causal + D=64/128
        for &(d, is_causal) in &[(64usize, false), (64, true), (128, false), (128, true)] {
            let (b, sq, sk, h, h_k) = (2usize, 137usize, if is_causal { 137 } else { 193 }, 16, 4);
            let q = Tensor::randn(0.0f32, 0.5, (b, sq, h, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, sk, h_k, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0.0f32, 0.5, (b, sk, h_k, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;

            let ref_out = flash_attn_fa2_bshd(&q, &k, &v, scale, is_causal)?;
            let ct_out = cutile_flash_attn_bshd_bf16(&q, &k, &v, scale, is_causal)?;
            dev.synchronize()?;
            let ref_v = to_f32_vec(&ref_out)?;
            let ct_v = to_f32_vec(&ct_out)?;
            let cos = cosine_sim(&ct_v, &ref_v);
            let err = max_abs_err(&ct_v, &ref_v);
            println!(
                "  GQA [{b},{sq}/{sk},H={h}/{h_k},D={d}] causal={is_causal}: cos={cos:.7} max_err={err:.5}"
            );
            assert!(cos > 0.9995, "GQA D={d} causal={is_causal} cos={cos}");
            assert!(err < 0.05, "GQA D={d} causal={is_causal} max_err={err}");
        }

        // 2. Strided packed QKV (V at offset 2*H_k*D, stride 3*H_k*D)
        {
            let (b, sq, sk, h, h_k, d) = (2usize, 137usize, 193usize, 16usize, 4usize, 128usize);
            let q = Tensor::randn(0.0f32, 0.5, (b, sq, h, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, sk, h_k, d), &dev)?.to_dtype(DType::BF16)?;
            let row_stride = 3 * h_k * d;
            let v_col_offset = 2 * h_k * d;
            let v_packed =
                Tensor::randn(0.0f32, 0.5, (b, sk, row_stride), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;

            let ref_out = flash_attn_fa2_bshd_strided_v(
                &q,
                &k,
                &v_packed,
                row_stride,
                v_col_offset,
                scale,
                false,
            )?;
            let ct_out = cutile_flash_attn_bshd_strided_v_bf16(
                &q,
                &k,
                &v_packed,
                row_stride,
                v_col_offset,
                scale,
                false,
            )?;
            dev.synchronize()?;
            let ref_v = to_f32_vec(&ref_out)?;
            let ct_v = to_f32_vec(&ct_out)?;
            let cos = cosine_sim(&ct_v, &ref_v);
            let err = max_abs_err(&ct_v, &ref_v);
            println!(
                "  Strided-V [{b},{sq}/{sk},H={h}/{h_k},D={d}]: cos={cos:.7} max_err={err:.5}"
            );
            assert!(cos > 0.9995, "strided V cos={cos}");
            assert!(err < 0.05, "strided V max_err={err}");
        }

        // 3. Benchmark at DiT 1024x1024 shape [B=2, S=4096, H=16, D=128]
        {
            let (b, s, h, d) = (2usize, 4096usize, 16usize, 128usize);
            let q = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;
            // SAFETY: Output buffer is overwritten by each kernel launch before read.
            let out_buf = unsafe { Tensor::empty(q.shape(), DType::BF16, &dev) }?;

            let ref_out = flash_attn_fa2_bshd(&q, &k, &v, scale, false)?;
            cutile_flash_attn_bshd_bf16_into(&q, &k, &v, &out_buf, scale, false)?;
            dev.synchronize()?;
            let cos = cosine_sim(&to_f32_vec(&out_buf)?, &to_f32_vec(&ref_out)?);
            let err = max_abs_err(&to_f32_vec(&out_buf)?, &to_f32_vec(&ref_out)?);
            assert!(cos > 0.9995 && err < 0.05);

            let iters = 20usize;
            for _ in 0..5 {
                let _ = flash_attn_fa2_bshd(&q, &k, &v, scale, false)?;
                cutile_flash_attn_bshd_bf16_into(&q, &k, &v, &out_buf, scale, false)?;
            }
            dev.synchronize()?;
            let t_fa2 = Instant::now();
            for _ in 0..iters {
                let _ = flash_attn_fa2_bshd(&q, &k, &v, scale, false)?;
            }
            dev.synchronize()?;
            let fa2_ms = t_fa2.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let t_ct = Instant::now();
            for _ in 0..iters {
                cutile_flash_attn_bshd_bf16_into(&q, &k, &v, &out_buf, scale, false)?;
            }
            dev.synchronize()?;
            let ct_ms = t_ct.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!(
                "  Bench [{b},{s},{h},{d}] BSHD: fa2={fa2_ms:.3}ms | cutile_bshd={ct_ms:.3}ms ({:.2}x vs fa2) | cos={cos:.7} max_err={err:.5}",
                fa2_ms / ct_ms
            );
        }
        Ok(())
    })
}

#[test]
fn cutile_vae_attn_d384_accuracy_and_bench() -> Result<()> {
    run_with_large_stack(|| {
        let _ = cutile::jit_cache::enable_default();
        let dev = Device::new_cuda(0)?;
        let scale = (384.0f64).powf(-0.5) as f32;
        println!("\n=== Single-Pass Fused VAE D=384 Attention (cutile vs cublasLt 3-stage) ===");

        // Accuracy on non-divisible + realistic VAE shapes
        for &hw in &[137usize, 1024usize, 4096usize] {
            let qkv =
                Tensor::randn(0.0f32, 0.5, (1usize, hw, 1152usize), &dev)?.to_dtype(DType::BF16)?;
            let ref_out = vae_attn_d384_qkv_bf16(&qkv, scale)?;
            let ct_out = cutile_vae_attn_d384_qkv_bf16(&qkv, scale)?;
            dev.synchronize()?;
            let ref_v = to_f32_vec(&ref_out)?;
            let ct_v = to_f32_vec(&ct_out)?;
            let cos = cosine_sim(&ct_v, &ref_v);
            let err = max_abs_err(&ct_v, &ref_v);
            println!("  Accuracy [1,{hw},1152]: cos={cos:.7} max_err={err:.5}");
            assert!(cos > 0.9995, "VAE D=384 hw={hw} cos={cos}");
            assert!(err < 0.05, "VAE D=384 hw={hw} max_err={err}");

            if hw >= 1024 {
                // SAFETY: Output buffer is overwritten by each kernel launch before read.
                let out_buf = unsafe { Tensor::empty((1usize, hw, 384usize), DType::BF16, &dev) }?;
                let iters = 20usize;
                for _ in 0..5 {
                    let _ = vae_attn_d384_qkv_bf16(&qkv, scale)?;
                }
                dev.synchronize()?;
                let t_ref = Instant::now();
                for _ in 0..iters {
                    let _ = vae_attn_d384_qkv_bf16(&qkv, scale)?;
                }
                dev.synchronize()?;
                let ref_ms = t_ref.elapsed().as_secs_f64() * 1e3 / iters as f64;
                println!("  Bench [1,{hw},1152] baseline cublasLt 3-stage: {ref_ms:.3}ms");

                let cfgs: &[(usize, usize, Option<i32>)] = &[
                    (32, 32, Some(1)),
                    (32, 32, Some(2)),
                    (64, 32, Some(1)),
                    (64, 32, Some(2)),
                    (64, 64, Some(1)),
                    (64, 64, Some(2)),
                ];
                for &(bm, bn, occ) in cfgs {
                    match cutile_vae_attn_d384_qkv_bf16_tuned_into(
                        &qkv, &out_buf, scale, bm, bn, occ,
                    ) {
                        Ok(()) => {
                            if let Err(e) = dev.synchronize() {
                                println!("    BM={bm:>2} BN={bn:>2} occ={occ:?} -> SYNC ERR: {e}");
                                continue;
                            }
                            for _ in 0..5 {
                                cutile_vae_attn_d384_qkv_bf16_tuned_into(
                                    &qkv, &out_buf, scale, bm, bn, occ,
                                )?;
                            }
                            dev.synchronize()?;
                            let t_ct = Instant::now();
                            for _ in 0..iters {
                                cutile_vae_attn_d384_qkv_bf16_tuned_into(
                                    &qkv, &out_buf, scale, bm, bn, occ,
                                )?;
                            }
                            dev.synchronize()?;
                            let ct_ms = t_ct.elapsed().as_secs_f64() * 1e3 / iters as f64;
                            println!(
                                "    BM={bm:>2} BN={bn:>2} occ={occ:?}: {ct_ms:.3}ms ({:.2}x vs cublasLt)",
                                ref_ms / ct_ms
                            );
                        }
                        Err(e) => {
                            println!("    BM={bm:>2} BN={bn:>2} occ={occ:?} -> ERR: {e}");
                        }
                    }
                }
            }
        }

        // CUDA Graph capture & replay
        let qkv = Tensor::randn(0.0f32, 0.5, (1usize, 1024usize, 1152usize), &dev)?
            .to_dtype(DType::BF16)?;
        // SAFETY: Output buffers are overwritten before read.
        let out_eager = unsafe { Tensor::empty((1usize, 1024usize, 384usize), DType::BF16, &dev) }?;
        let out_graph = Tensor::zeros((1usize, 1024usize, 384usize), DType::BF16, &dev)?;
        cutile_vae_attn_d384_qkv_bf16_into(&qkv, &out_eager, scale)?;
        dev.synchronize()?;
        let graph = capture_cuda_graph(&dev, || {
            cutile_vae_attn_d384_qkv_bf16_into(&qkv, &out_graph, scale)
        })?;
        launch_cuda_graph(&graph, &dev)?;
        dev.synchronize()?;
        let g_err = max_abs_err(&to_f32_vec(&out_eager)?, &to_f32_vec(&out_graph)?);
        println!("  CUDA Graph VAE D=384 [1,1024,1152]: max_err={g_err:.6}");
        assert!(g_err < 1e-4, "VAE CUDA Graph mismatch: {g_err}");
        Ok(())
    })
}

#[test]
fn cutile_aot_cubin_zero_tileiras_launch() -> Result<()> {
    run_with_large_stack(|| {
        let dev = Device::new_cuda(0)?;
        let (b, s, h, d) = (2usize, 4096usize, 16usize, 128usize);
        let q = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = (d as f64).powf(-0.5) as f32;
        println!("\n=== AOT Pre-compiled .cubin Launch PoC (Zero Runtime tileiras) ===");

        // Offline build-time step: compile to raw .cubin bytes
        let t_compile = Instant::now();
        let cubin = compile_fmha_bshd_aot_cubin(64, 64, 128, false, true, Some(2), "sm_120")?;
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;
        println!(
            "  AOT offline compile: {compile_ms:.2}ms | cubin size: {} bytes",
            cubin.len()
        );

        // Runtime step: load & launch strictly via driver API, verifying zero tileiras calls
        let compiles_before = cutile::jit_cache::jit_backend_compile_count();
        let t_load = Instant::now();
        let aot = AotFmhaBshdModule::load(&dev, &cubin, 64, 64, 128, false, true)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        // SAFETY: Output buffers are overwritten before read.
        let out_aot = unsafe { Tensor::empty(q.shape(), DType::BF16, &dev) }?;
        let out_graph = Tensor::zeros(q.shape(), DType::BF16, &dev)?;
        let t_first = Instant::now();
        aot.launch_into(&q, &k, &v, &out_aot, scale, false)?;
        dev.synchronize()?;
        let first_ms = t_first.elapsed().as_secs_f64() * 1e3;
        let compiles_after = cutile::jit_cache::jit_backend_compile_count();
        assert_eq!(
            compiles_after - compiles_before,
            0,
            "AOT launch must NOT invoke tileiras"
        );

        // CUDA Graph capture & replay on AOT module
        let graph = capture_cuda_graph(&dev, || {
            aot.launch_into(&q, &k, &v, &out_graph, scale, false)
        })?;
        launch_cuda_graph(&graph, &dev)?;
        dev.synchronize()?;
        let g_err = max_abs_err(&to_f32_vec(&out_aot)?, &to_f32_vec(&out_graph)?);
        assert!(g_err < 1e-4, "AOT CUDA Graph mismatch: {g_err}");

        // Compare against JIT cutile_flash_attn_bshd_bf16_into and FA2
        let ref_fa2 = flash_attn_fa2_bshd(&q, &k, &v, scale, false)?;
        // SAFETY: Output buffer is overwritten before read.
        let out_jit = unsafe { Tensor::empty(q.shape(), DType::BF16, &dev) }?;
        cutile_flash_attn_bshd_bf16_into(&q, &k, &v, &out_jit, scale, false)?;
        dev.synchronize()?;

        let aot_v = to_f32_vec(&out_aot)?;
        let jit_v = to_f32_vec(&out_jit)?;
        let fa2_v = to_f32_vec(&ref_fa2)?;
        let err_vs_jit = max_abs_err(&aot_v, &jit_v);
        let cos_vs_fa2 = cosine_sim(&aot_v, &fa2_v);
        let err_vs_fa2 = max_abs_err(&aot_v, &fa2_v);
        assert_eq!(err_vs_jit, 0.0, "AOT vs JIT must be bit-exact");
        assert!(cos_vs_fa2 > 0.9995 && err_vs_fa2 < 0.05);

        let iters = 20usize;
        for _ in 0..5 {
            aot.launch_into(&q, &k, &v, &out_aot, scale, false)?;
            let _ = flash_attn_fa2_bshd(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let t_aot = Instant::now();
        for _ in 0..iters {
            aot.launch_into(&q, &k, &v, &out_aot, scale, false)?;
        }
        dev.synchronize()?;
        let aot_ms = t_aot.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t_fa2 = Instant::now();
        for _ in 0..iters {
            let _ = flash_attn_fa2_bshd(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let fa2_ms = t_fa2.elapsed().as_secs_f64() * 1e3 / iters as f64;

        println!(
            "  load={load_ms:.2}ms | first_launch={first_ms:.2}ms | tileiras_delta={} | graph_err={g_err:.6}",
            compiles_after - compiles_before
        );
        println!(
            "  Bench [{b},{s},{h},{d}] BSHD: fa2={fa2_ms:.3}ms | aot_cubin={aot_ms:.3}ms ({:.2}x vs fa2) | vs_jit_err={err_vs_jit:.6} | vs_fa2 cos={cos_vs_fa2:.7} err={err_vs_fa2:.5}",
            fa2_ms / aot_ms
        );
        Ok(())
    })
}
