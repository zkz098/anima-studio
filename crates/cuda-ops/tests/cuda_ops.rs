#![cfg(feature = "cuda")]

use anima_cuda_ops::*;
use candle_core::{DType, Device, Result, Tensor};
use memmap2::MmapOptions;
use safetensors::SafeTensors;
use std::fs::File;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

static NVFP4_TEST_MU: Mutex<()> = Mutex::new(());

fn lock_nvfp4_test() -> MutexGuard<'static, ()> {
    let g = NVFP4_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
    clear_nvfp4_delayed_amax_cache();
    g
}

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

fn candle_softmax_last_dim(x: &Tensor) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let max = xf.max_keepdim(xf.rank() - 1)?;
    let exp = xf.broadcast_sub(&max)?.exp()?;
    let sum = exp.sum_keepdim(xf.rank() - 1)?;
    exp.broadcast_div(&sum)?.to_dtype(x.dtype())
}

#[test]
fn wmma_flash_attn_matches_sdpa_and_bench_4096() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    for &(d, is_causal) in &[(128usize, false), (128, true), (64, false), (64, true)] {
        let (b, h, sq, sk) = (2usize, 4usize, 137usize, if is_causal { 137 } else { 193 });
        let q = Tensor::randn(0.0f32, 0.5, (b, h, sq, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h, sk, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h, sk, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = (d as f64).powf(-0.5) as f32;

        let fa = flash_attn_bf16(&q, &k, &v, scale, is_causal)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale as f64)?;
        if is_causal {
            let mut mask = vec![0.0f32; sq * sk];
            for i in 0..sq {
                for j in (i + 1)..sk {
                    mask[i * sk + j] = f32::NEG_INFINITY;
                }
            }
            let mt = Tensor::from_vec(mask, (1, 1, sq, sk), &dev)?.to_dtype(DType::BF16)?;
            scores = scores.broadcast_add(&mt)?;
        }
        let attn = candle_softmax_last_dim(&scores)?;
        let ref_out = attn
            .matmul(&v)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let cos = cosine_sim(&fa, &ref_out);
        let max_err = fa
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("WMMA FlashAttn D={d} causal={is_causal}: cos={cos:.6} max_err={max_err:.5}");
        assert!(cos > 0.9995, "D={d} causal={is_causal} cos={cos}");
        assert!(max_err < 0.05, "D={d} causal={is_causal} max_err={max_err}");
    }

    if std::env::var_os("ANIMA_SKIP_GPU_BENCH").is_some() {
        return Ok(());
    }

    // Micro-benchmark at 1024x1024 self-attention shape: [B=2, H=16, S=4096, D=128]
    let (b, h, s, d) = (2usize, 16usize, 4096usize, 128usize);
    let q = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
    let k = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
    let v = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
    let scale = (d as f64).powf(-0.5) as f32;

    // Verify official candle-flash-attn FA2 accuracy against WMMA & SDPA
    let fa2_out = flash_attn_fa2(&q, &k, &v, scale, false)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let wmma_out = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cos_fa2_wmma = cosine_sim(&fa2_out, &wmma_out);
    println!("Official FA2 vs WMMA [2, 16, 4096, 128]: cos={cos_fa2_wmma:.6}");
    assert!(
        cos_fa2_wmma > 0.9999,
        "FA2 vs WMMA mismatch: {cos_fa2_wmma}"
    );

    // Warmup Official FA2
    let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
    dev.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..10 {
        let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
    }
    dev.synchronize()?;
    let fa2_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

    // Warmup WMMA
    let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
    dev.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..5 {
        let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
    }
    dev.synchronize()?;
    let wmma_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;

    // Warmup real candle_nn-style SDPA (BF16 matmul + native softmax)
    let ref_fn = |q: &Tensor, k: &Tensor, v: &Tensor| -> Result<Tensor> {
        let scores = (q.matmul(&k.transpose(2, 3)?)? * scale as f64)?;
        let max = scores.max_keepdim(3)?;
        let exp = scores.broadcast_sub(&max)?.exp()?;
        let sum = exp.sum_keepdim(3)?;
        exp.broadcast_div(&sum)?.matmul(v)
    };
    let _ = ref_fn(&q, &k, &v)?;
    dev.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..5 {
        let _ = ref_fn(&q, &k, &v)?;
    }
    dev.synchronize()?;
    let sdpa_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
    // Verify SageAttention 2++ accuracy & speed vs Official FA2 in [B, S, H, D] layout
    let q_bshd = q.transpose(1, 2)?.contiguous()?;
    let k_bshd = k.transpose(1, 2)?.contiguous()?;
    let v_bshd = v.transpose(1, 2)?.contiguous()?;
    let sage_out = sage2pp_bshd_bf16(&q_bshd, &k_bshd, &v_bshd, scale, false)?
        .transpose(1, 2)?
        .contiguous()?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cos_sage_fa2 = cosine_sim(&sage_out, &fa2_out);
    println!("Sage2++ vs Official FA2 [2, 16, 4096, 128]: cos={cos_sage_fa2:.6}");
    assert!(
        cos_sage_fa2 > 0.99,
        "Sage2++ vs FA2 mismatch: {cos_sage_fa2}"
    );

    // Warmup SageAttention 2++
    let _ = sage2pp_bshd_bf16(&q_bshd, &k_bshd, &v_bshd, scale, false)?;
    dev.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..10 {
        let _ = sage2pp_bshd_bf16(&q_bshd, &k_bshd, &v_bshd, scale, false)?;
    }
    dev.synchronize()?;
    let sage_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

    println!(
        "Attn bench [2, 16, 4096, 128]: Sage2++ = {sage_ms:.2} ms | FA2 = {fa2_ms:.2} ms | WMMA (reg-O) = {wmma_ms:.2} ms | BF16 SDPA = {sdpa_ms:.2} ms | Sage2++ speedup = {:.2}x vs FA2, {:.2}x vs SDPA",
        fa2_ms / sage_ms,
        sdpa_ms / sage_ms
    );
    Ok(())
}

#[test]
fn cuda_graph_capture_and_replay() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let x_in = Tensor::zeros((2, 64), DType::BF16, &dev)?;
    let w = Tensor::randn(0.0f32, 0.5, (64, 64), &dev)?.to_dtype(DType::BF16)?;
    let y_out = Tensor::zeros((2, 64), DType::BF16, &dev)?;

    // Warmup
    let tmp = x_in.matmul(&w)?;
    copy_tensor_inplace(&y_out, &tmp)?;
    dev.synchronize()?;

    let graph = capture_cuda_graph(&dev, || {
        let y = x_in.matmul(&w)?;
        copy_tensor_inplace(&y_out, &y)?;
        Ok(())
    })?;

    let new_x = Tensor::randn(0.0f32, 1.0, (2, 64), &dev)?.to_dtype(DType::BF16)?;
    copy_tensor_inplace(&x_in, &new_x)?;
    launch_cuda_graph(&graph, &dev)?;
    dev.synchronize()?;

    let got = y_out
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let expected = new_x
        .matmul(&w)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cos = cosine_sim(&got, &expected);
    println!("CUDA Graph capture+replay test: cos={cos:.6}");
    assert!(cos > 0.99999);
    Ok(())
}

fn test_diffusion_model_path(filename: &str) -> std::path::PathBuf {
    let root = std::env::var("ANIMA_MODELS_DIR").unwrap_or_else(|_| "models".to_string());
    Path::new(&root).join("diffusion_models").join(filename)
}

#[test]
fn real_blackwell_mxfp8_and_nvfp4_linear_accuracy() -> Result<()> {
    let _nvfp4_guard = lock_nvfp4_test();
    let bf_path = test_diffusion_model_path("MiaoMiao RealSkin _Anima2.9b_v1_n.safetensors");
    let mx_path = test_diffusion_model_path("MiaoMiao_RealSkin_Anima_mxfp8.safetensors");
    let fp4_path = test_diffusion_model_path("MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
    if !bf_path.exists() || !mx_path.exists() || !fp4_path.exists() {
        return Ok(());
    }

    let dev = Device::new_cuda(0)?;
    let key = "net.blocks.2.self_attn.q_proj.weight";

    let bf_file = File::open(bf_path)?;
    // SAFETY: read-only memory mapping of local safetensors file for test verification.
    let bf_mmap = unsafe { MmapOptions::new().map(&bf_file)? };
    let bf_st = SafeTensors::deserialize(&bf_mmap).unwrap();
    let w_bf_v = bf_st.tensor(key).unwrap();
    let w_bf = Tensor::from_raw_buffer(w_bf_v.data(), DType::BF16, w_bf_v.shape(), &dev)?;

    let x = Tensor::randn(0.0f32, 1.0, (300, 2048), &dev)?.to_dtype(DType::BF16)?;
    let y_ref = x
        .matmul(&w_bf.t()?)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let mx_file = File::open(mx_path)?;
    // SAFETY: read-only memory mapping of local safetensors file for test verification.
    let mx_mmap = unsafe { MmapOptions::new().map(&mx_file)? };
    let mx_st = SafeTensors::deserialize(&mx_mmap).unwrap();
    let mx_wv = mx_st.tensor(key).unwrap();
    let mx_sv = mx_st.tensor(&format!("{key}_scale")).unwrap();
    let mx_w = Tensor::from_raw_buffer(mx_wv.data(), DType::U8, mx_wv.shape(), &dev)?;
    let mx_s = Tensor::from_raw_buffer(mx_sv.data(), DType::U8, mx_sv.shape(), &dev)?;
    let y_mx = mxfp8_linear(&x, &mx_w, &mx_s)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mx_cos = cosine_sim(&y_mx, &y_ref);
    println!("Blackwell MXFP8 cuBLASLt linear vs BF16: cos={mx_cos:.6}");
    assert!(mx_cos > 0.995, "MXFP8 cos too low: {mx_cos}");

    let f4_file = File::open(fp4_path)?;
    // SAFETY: read-only memory mapping of local safetensors file for test verification.
    let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
    let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
    let f4_wv = f4_st.tensor(key).unwrap();
    let f4_sv = f4_st.tensor(&format!("{key}_scale")).unwrap();
    let f4_s2v = f4_st.tensor(&format!("{key}_scale_2")).unwrap();
    let s2 = f32::from_le_bytes(f4_s2v.data().try_into().unwrap());
    let f4_w = Tensor::from_raw_buffer(f4_wv.data(), DType::U8, f4_wv.shape(), &dev)?;
    let f4_s = Tensor::from_raw_buffer(f4_sv.data(), DType::U8, f4_sv.shape(), &dev)?;
    let y_f4 = nvfp4_linear(&x, &f4_w, &f4_s, s2)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let f4_cos = cosine_sim(&y_f4, &y_ref);
    println!("Blackwell NVFP4 cuBLASLt linear vs BF16: cos={f4_cos:.6}");
    assert!(f4_cos > 0.98, "NVFP4 cos too low: {f4_cos}");
    dev.synchronize()?;
    Ok(())
}

#[test]
fn fused_bf16_ops_and_adaln_nvfp4_prequant_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let eps = 1e-6f32;

    // 1. fused_rmsnorm_bf16 (D=128 warp path & D=2048 block path)
    for &d in &[128usize, 2048usize] {
        let x = Tensor::randn(0.0f32, 1.0, (2, 17, 4, d), &dev)?.to_dtype(DType::BF16)?;
        let w = Tensor::randn(1.0f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
        let got = fused_rmsnorm_bf16(&x, &w, eps)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let xf = x.to_dtype(DType::F32)?;
        let wf = w.to_dtype(DType::F32)?;
        let rms = (xf.sqr()?.mean_keepdim(xf.rank() - 1)? + eps as f64)?.sqrt()?;
        let ref_out = xf
            .broadcast_div(&rms)?
            .broadcast_mul(&wf)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &ref_out);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("fused_rmsnorm_bf16 D={d}: cos={cos:.6} max_err={max_err:.5}");
        assert!(cos > 0.9999 && max_err < 0.05);
    }

    // 2. fused_adaln_layernorm_bf16 (D=2048 register-resident & D=1280 general)
    for &d in &[2048usize, 1280usize] {
        let (g, s) = (2usize, 64usize);
        let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
        let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
        let got = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let xf = x.to_dtype(DType::F32)?;
        let mean = xf.mean_keepdim(2)?;
        let centered = xf.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(2)?;
        let norm = centered.broadcast_div(&(var + eps as f64)?.sqrt()?)?;
        let scf = (scale.to_dtype(DType::F32)?.unsqueeze(1)? + 1.0)?;
        let shf = shift.to_dtype(DType::F32)?.unsqueeze(1)?;
        let ref_out = norm
            .broadcast_mul(&scf)?
            .broadcast_add(&shf)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &ref_out);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("fused_adaln_layernorm_bf16 D={d}: cos={cos:.6} max_err={max_err:.5}");
        assert!(cos > 0.9999 && max_err < 0.05);
    }

    // 3. fused_rope_3d_bshd_bf16 vs split-half RoPE
    {
        let (b, s, h, d) = (2usize, 64usize, 16usize, 128usize);
        let x_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
        let ang = Tensor::randn(0.0f32, 1.0, (1, 1, s, d / 2), &dev)?;
        let cos_half = ang.cos()?;
        let sin_half = ang.sin()?;
        let cos_t = Tensor::cat(&[&cos_half, &cos_half], 3)?.to_dtype(DType::BF16)?;
        let sin_t = Tensor::cat(&[&sin_half, &sin_half], 3)?.to_dtype(DType::BF16)?;

        let got = fused_rope_3d_bshd_bf16(&x_bshd, &cos_t, &sin_t)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let x_bhsd = x_bshd.transpose(1, 2)?.contiguous()?;
        let x1 = x_bhsd.narrow(3, 0, d / 2)?;
        let x2 = x_bhsd.narrow(3, d / 2, d / 2)?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
        let ref_out = x_bhsd
            .broadcast_mul(&cos_t)?
            .broadcast_add(&rot.broadcast_mul(&sin_t)?)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &ref_out);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("fused_rope_3d_bshd_bf16: cos={cos:.6} max_err={max_err:.5}");
        assert!(cos > 0.9999 && max_err < 0.03);
    }

    // 4. fused_residual_gate_bf16
    {
        let (g, s, d) = (2usize, 64usize, 2048usize);
        let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let y = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let gate = Tensor::randn(0.0f32, 0.5, (g, d), &dev)?.to_dtype(DType::BF16)?;
        let got = fused_residual_gate_bf16(&x, &y, &gate)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ref_out = (x.to_dtype(DType::F32)?
            + y.to_dtype(DType::F32)?
                .broadcast_mul(&gate.to_dtype(DType::F32)?.unsqueeze(1)?)?)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &ref_out);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("fused_residual_gate_bf16: cos={cos:.6} max_err={max_err:.5}");
        assert!(cos > 0.9999 && max_err < 0.03);
    }

    // 5. flash_attn_fa2_bshd vs flash_attn_fa2 (BHSD)
    {
        let (b, s, h, d) = (2usize, 256usize, 16usize, 128usize);
        let q_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
        let k_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
        let v_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = (d as f64).powf(-0.5) as f32;
        let got = flash_attn_fa2_bshd(&q_bshd, &k_bshd, &v_bshd, scale, false)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ref_out = flash_attn_fa2(
            &q_bshd.transpose(1, 2)?,
            &k_bshd.transpose(1, 2)?,
            &v_bshd.transpose(1, 2)?,
            scale,
            false,
        )?
        .transpose(1, 2)?
        .contiguous()?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &ref_out);
        println!("flash_attn_fa2_bshd vs BHSD: cos={cos:.6}");
        assert!(cos > 0.99999);
    }

    // 6. adaln_quantize_nvfp4_bf16 + nvfp4_linear_prequant vs fused_adaln + nvfp4_linear
    let fp4_path = test_diffusion_model_path("MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
    if fp4_path.exists() {
        let key = "net.blocks.2.self_attn.q_proj.weight";
        let f4_file = File::open(fp4_path)?;
        // SAFETY: read-only memory mapping of local safetensors file for test verification.
        let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
        let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
        let f4_wv = f4_st.tensor(key).unwrap();
        let f4_sv = f4_st.tensor(&format!("{key}_scale")).unwrap();
        let f4_s2v = f4_st.tensor(&format!("{key}_scale_2")).unwrap();
        let s2 = f32::from_le_bytes(f4_s2v.data().try_into().unwrap());
        let f4_w = Tensor::from_raw_buffer(f4_wv.data(), DType::U8, f4_wv.shape(), &dev)?;
        let f4_s = Tensor::from_raw_buffer(f4_sv.data(), DType::U8, f4_sv.shape(), &dev)?;

        let (g, s, d) = (2usize, 150usize, 2048usize);
        let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
        let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;

        let xq = adaln_quantize_nvfp4_bf16(&x, &scale, &shift, eps)?;
        let got = nvfp4_linear_prequant(&xq, &f4_w, &f4_s, s2, &[g, s])?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mod_bf16 = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?;
        let ref_out = nvfp4_linear(&mod_bf16, &f4_w, &f4_s, s2)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &ref_out);
        println!(
            "adaln_quantize_nvfp4_bf16 + prequant vs fused_adaln + nvfp4_linear: cos={cos:.6}"
        );
        assert!(cos > 0.999, "AdaLN NVFP4 prequant cos too low: {cos}");
    }
    Ok(())
}

#[test]
fn fused_rmsnorm_rope_strided_v_and_gelu_adaln_nvfp4() -> Result<()> {
    let _nvfp4_guard = lock_nvfp4_test();
    let dev = Device::new_cuda(0)?;
    let eps = 1e-6f32;

    // 1. fused_rmsnorm_rope_3d_bshd_bf16 (contiguous & packed 3*H*D QKV stride)
    {
        let (b, s, h, d) = (2usize, 64usize, 16usize, 128usize);
        let inner = h * d;
        let qkv = Tensor::randn(0.0f32, 0.5, (b, s, 3 * inner), &dev)?.to_dtype(DType::BF16)?;
        let w = Tensor::randn(1.0f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
        let ang = Tensor::randn(0.0f32, 1.0, (1, 1, s, d / 2), &dev)?;
        let ch = ang.cos()?;
        let sh = ang.sin()?;
        let cos_t = Tensor::cat(&[&ch, &ch], 3)?.to_dtype(DType::BF16)?;
        let sin_t = Tensor::cat(&[&sh, &sh], 3)?.to_dtype(DType::BF16)?;

        // Q slice (offset=0, stride=3*inner)
        let q_packed =
            fused_rmsnorm_rope_3d_bshd_bf16(&qkv, &w, &cos_t, &sin_t, h, d, 3 * inner, 0, eps)?;
        let q_slice = qkv
            .narrow(2, 0, inner)?
            .contiguous()?
            .reshape((b, s, h, d))?;
        let q_contig =
            fused_rmsnorm_rope_3d_bshd_bf16(&q_slice, &w, &cos_t, &sin_t, h, d, inner, 0, eps)?;
        let q_ref =
            fused_rope_3d_bshd_bf16(&fused_rmsnorm_bf16(&q_slice, &w, eps)?, &cos_t, &sin_t)?;

        let gp = q_packed
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let gc = q_contig
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let rf = q_ref
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_p = cosine_sim(&gp, &rf);
        let cos_c = cosine_sim(&gc, &rf);
        let max_err = gp
            .iter()
            .zip(rf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "fused_rmsnorm_rope_3d Q: packed cos={cos_p:.6} contig cos={cos_c:.6} max_err={max_err:.5}"
        );
        // Note: max_err=0.03125 is 1 BF16 ULP at |x|>=4.0 (fused skips intermediate BF16 rounding).
        assert!(cos_p > 0.99999 && cos_c > 0.99999 && max_err < 0.05);

        // K slice (offset=inner, stride=3*inner)
        let k_packed =
            fused_rmsnorm_rope_3d_bshd_bf16(&qkv, &w, &cos_t, &sin_t, h, d, 3 * inner, inner, eps)?;
        let k_slice = qkv
            .narrow(2, inner, inner)?
            .contiguous()?
            .reshape((b, s, h, d))?;
        let k_ref =
            fused_rope_3d_bshd_bf16(&fused_rmsnorm_bf16(&k_slice, &w, eps)?, &cos_t, &sin_t)?;
        let kp = k_packed
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let kr = k_ref
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_k = cosine_sim(&kp, &kr);
        println!("fused_rmsnorm_rope_3d K packed: cos={cos_k:.6}");
        assert!(cos_k > 0.99999);

        // 2. flash_attn_fa2_bshd_strided_v (offset=2*inner, stride=3*inner)
        let v_slice = qkv
            .narrow(2, 2 * inner, inner)?
            .contiguous()?
            .reshape((b, s, h, d))?;
        let scale = (d as f64).powf(-0.5) as f32;
        let out_sv = flash_attn_fa2_bshd_strided_v(
            &q_packed,
            &k_packed,
            &qkv,
            3 * inner,
            2 * inner,
            scale,
            false,
        )?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let out_ref = flash_attn_fa2_bshd(&q_packed, &k_packed, &v_slice, scale, false)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_sv = cosine_sim(&out_sv, &out_ref);
        println!("flash_attn_fa2_bshd_strided_v vs BSHD: cos={cos_sv:.6}");
        assert!(cos_sv > 0.99999);
    }

    // 3. gelu_nvfp4_linear, adaln_nvfp4_linear, adaln_nvfp4_qkv
    let fp4_path = test_diffusion_model_path("MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
    if fp4_path.exists() {
        let f4_file = File::open(fp4_path)?;
        // SAFETY: read-only memory mapping of local safetensors file for test verification.
        let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
        let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
        let load_f4 = |base: &str| -> Result<(Tensor, Tensor, f32)> {
            let wv = f4_st.tensor(&format!("{base}.weight")).unwrap();
            let sv = f4_st.tensor(&format!("{base}.weight_scale")).unwrap();
            let s2v = f4_st.tensor(&format!("{base}.weight_scale_2")).unwrap();
            let s2 = f32::from_le_bytes(s2v.data().try_into().unwrap());
            Ok((
                Tensor::from_raw_buffer(wv.data(), DType::U8, wv.shape(), &dev)?,
                Tensor::from_raw_buffer(sv.data(), DType::U8, sv.shape(), &dev)?,
                s2,
            ))
        };

        let (wq, wqs, s2q) = load_f4("net.blocks.2.self_attn.q_proj")?;
        let (wk, wks, s2k) = load_f4("net.blocks.2.self_attn.k_proj")?;
        let (wv, wvs, s2v) = load_f4("net.blocks.2.self_attn.v_proj")?;
        let (wl2, wl2s, s2l2) = load_f4("net.blocks.2.mlp.layer2")?;

        // gelu_nvfp4_linear (K=8192 -> N=2048)
        // Warm up delayed amax cache so both calls use the same single-pass scale.
        let h = Tensor::randn(0.0f32, 1.0, (2, 150, 8192), &dev)?.to_dtype(DType::BF16)?;
        let _ = gelu_nvfp4_linear(&h, &wl2, &wl2s, s2l2)?;
        let y_gelu = gelu_nvfp4_linear(&h, &wl2, &wl2s, s2l2)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_gelu_ref = nvfp4_linear(&h.gelu_erf()?, &wl2, &wl2s, s2l2)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_gelu = cosine_sim(&y_gelu, &y_gelu_ref);
        println!("gelu_nvfp4_linear vs gelu_erf + nvfp4_linear: cos={cos_gelu:.6}");
        assert!(
            cos_gelu > 0.999,
            "gelu_nvfp4_linear cos too low: {cos_gelu}"
        );

        // adaln_nvfp4_linear & adaln_nvfp4_qkv
        let (g, s, d) = (2usize, 150usize, 2048usize);
        let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
        let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
        let mod_ref = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?;

        let y_lin = adaln_nvfp4_linear(&x, &scale, &shift, &wq, &wqs, s2q, eps, &[g, s])?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let q_ref = nvfp4_linear(&mod_ref, &wq, &wqs, s2q)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let k_ref = nvfp4_linear(&mod_ref, &wk, &wks, s2k)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let v_ref = nvfp4_linear(&mod_ref, &wv, &wvs, s2v)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_lin = cosine_sim(&y_lin, &q_ref);
        println!("adaln_nvfp4_linear vs fused_adaln + nvfp4_linear: cos={cos_lin:.6}");
        assert!(cos_lin > 0.999);

        let (qo, ko, vo) = adaln_nvfp4_qkv(
            &x, &scale, &shift, &wq, &wqs, s2q, &wk, &wks, s2k, &wv, &wvs, s2v, eps, g, s,
        )?;
        let cq = cosine_sim(
            &qo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &q_ref,
        );
        let ck = cosine_sim(
            &ko.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &k_ref,
        );
        let cv = cosine_sim(
            &vo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &v_ref,
        );
        println!("adaln_nvfp4_qkv vs separate: cos_q={cq:.6} cos_k={ck:.6} cos_v={cv:.6}");
        assert!(cq > 0.999 && ck > 0.999 && cv > 0.999);

        // Verify packed modulation variants match unpacked variants exactly.
        let gate = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
        let mod_sum_3 = Tensor::cat(&[&shift, &scale, &gate], 1)?.contiguous()?;
        let mod_sum_2 = Tensor::cat(&[&shift, &scale], 1)?.contiguous()?;

        let a_unp = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let a_pk3 = fused_adaln_layernorm_packed_bf16(&x, &mod_sum_3, eps)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let a_pk2 = fused_adaln_layernorm_packed_bf16(&x, &mod_sum_2, eps)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_a3 = cosine_sim(&a_pk3, &a_unp);
        let cos_a2 = cosine_sim(&a_pk2, &a_unp);
        println!("packed adaln_layernorm: cos_3d={cos_a3:.6} cos_2d={cos_a2:.6}");
        assert!(cos_a3 > 0.99999 && cos_a2 > 0.99999);

        let y_res = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let r_unp = fused_residual_gate_bf16(&x, &y_res, &gate)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let r_pk = fused_residual_gate_packed_bf16(&x, &y_res, &mod_sum_3)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_r = cosine_sim(&r_pk, &r_unp);
        println!("packed residual_gate: cos={cos_r:.6}");
        assert!(cos_r > 0.99999);

        // Reset delayed amax cache so packed call runs exact first pass matching unpacked y_lin.
        clear_nvfp4_delayed_amax_cache();
        let l_pk = adaln_nvfp4_linear_packed(&x, &mod_sum_3, &wq, &wqs, s2q, eps, &[g, s])?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_lp = cosine_sim(&l_pk, &y_lin);
        println!("packed adaln_nvfp4_linear vs unpacked: cos={cos_lp:.6}");
        assert!(cos_lp > 0.99999);
        // Also verify the single-pass delayed path on the second call.
        let l_pk_delayed = adaln_nvfp4_linear_packed(&x, &mod_sum_3, &wq, &wqs, s2q, eps, &[g, s])?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_lp_delayed = cosine_sim(&l_pk_delayed, &y_lin);
        println!("packed adaln_nvfp4_linear (delayed) vs unpacked: cos={cos_lp_delayed:.6}");
        assert!(cos_lp_delayed > 0.99);

        let (qp, kp, vp) = adaln_nvfp4_qkv_packed(
            &x, &mod_sum_3, &wq, &wqs, s2q, &wk, &wks, s2k, &wv, &wvs, s2v, eps, g, s,
        )?;
        let cqp = cosine_sim(
            &qp.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &qo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        let ckp = cosine_sim(
            &kp.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &ko.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        let cvp = cosine_sim(
            &vp.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &vo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        println!(
            "packed adaln_nvfp4_qkv vs unpacked: cos_q={cqp:.6} cos_k={ckp:.6} cos_v={cvp:.6}"
        );
        assert!(cqp > 0.99999 && ckp > 0.99999 && cvp > 0.99999);
    }
    dev.synchronize()?;
    Ok(())
}

#[test]
fn fused_channel_rmsnorm_bf16_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    for &(c, h, w, apply_silu) in &[
        (96usize, 64usize, 64usize, false),
        (96, 64, 64, true),
        (192, 33, 31, false),
        (192, 33, 31, true),
        (384, 16, 16, true),
    ] {
        let x = Tensor::randn(0.0f32, 1.0, (1, c, h, w), &dev)?.to_dtype(DType::BF16)?;
        let gamma = Tensor::randn(1.0f32, 0.2, (1, c, 1, 1), &dev)?.to_dtype(DType::BF16)?;
        let got = fused_channel_rmsnorm_bf16(&x, &gamma, apply_silu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let xf = x.to_dtype(DType::F32)?;
        let norm = xf
            .sqr()?
            .sum_keepdim(1)?
            .sqrt()?
            .clamp(1e-12f32, f32::MAX)?;
        let mut ref_t = ((xf.broadcast_div(&norm)? * (c as f64).sqrt())?)
            .broadcast_mul(&gamma.to_dtype(DType::F32)?)?;
        if apply_silu {
            ref_t = ref_t.silu()?;
        }
        let ref_out = ref_t.flatten_all()?.to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &ref_out);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "fused_channel_rmsnorm_bf16 C={c} {h}x{w} silu={apply_silu}: cos={cos:.6} max_err={max_err:.5}"
        );
        assert!(cos > 0.9999 && max_err < 0.05);
    }
    Ok(())
}

#[test]
fn residual_gate_adaln_and_vae_u8_accuracy() -> Result<()> {
    let _nvfp4_guard = lock_nvfp4_test();
    let dev = Device::new_cuda(0)?;
    let eps = 1e-6f32;
    let (g, s, d) = (2usize, 150usize, 2048usize);
    let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
    let y = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
    let mod_prev = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;
    let mod_next = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;

    let ref_x = fused_residual_gate_packed_bf16(&x, &y, &mod_prev)?;
    let ref_norm = fused_adaln_layernorm_packed_bf16(&ref_x, &mod_next, eps)?;
    let (got_x, got_norm) =
        residual_gate_adaln_layernorm_packed_bf16(&x, &y, &mod_prev, &mod_next, eps)?;
    let cos_x = cosine_sim(
        &got_x
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        &ref_x
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
    );
    let cos_n = cosine_sim(
        &got_norm
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        &ref_norm
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
    );
    println!("residual_gate_adaln_layernorm_packed: cos_x={cos_x:.6} cos_norm={cos_n:.6}");
    assert!(cos_x > 0.99999 && cos_n > 0.99999);

    let fp4_path = test_diffusion_model_path("MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
    if fp4_path.exists() {
        let f4_file = File::open(fp4_path)?;
        // SAFETY: read-only memory mapping of local safetensors file for test verification.
        let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
        let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
        let base = "net.blocks.2.self_attn.q_proj";
        let wv = f4_st.tensor(&format!("{base}.weight")).unwrap();
        let sv = f4_st.tensor(&format!("{base}.weight_scale")).unwrap();
        let s2v = f4_st.tensor(&format!("{base}.weight_scale_2")).unwrap();
        let s2 = f32::from_le_bytes(s2v.data().try_into().unwrap());
        let w = Tensor::from_raw_buffer(wv.data(), DType::U8, wv.shape(), &dev)?;
        let ws = Tensor::from_raw_buffer(sv.data(), DType::U8, sv.shape(), &dev)?;

        // Warm up delayed amax cache so reference and fused calls share the same single-pass scale.
        let _ = adaln_nvfp4_linear_packed(&ref_x, &mod_next, &w, &ws, s2, eps, &[g, s])?;
        let ref_lin = adaln_nvfp4_linear_packed(&ref_x, &mod_next, &w, &ws, s2, eps, &[g, s])?;
        let (got_x2, got_lin) = residual_gate_adaln_nvfp4_linear_packed(
            &x,
            &y,
            &mod_prev,
            &mod_next,
            &w,
            &ws,
            s2,
            eps,
            &[g, s],
        )?;
        let cos_x2 = cosine_sim(
            &got_x2
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &ref_x
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        let cos_l = cosine_sim(
            &got_lin
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &ref_lin
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        println!("residual_gate_adaln_nvfp4_linear_packed: cos_x={cos_x2:.6} cos_lin={cos_l:.6}");
        assert!(cos_x2 > 0.99999 && cos_l > 0.99999);
    }

    // Verify vae_nchw_to_rgb_u8
    let img_nchw = Tensor::randn(0.0f32, 0.8, (1, 3, 64, 64), &dev)?.to_dtype(DType::BF16)?;
    let (rw, rh, u8_got) = vae_nchw_to_rgb_u8(&img_nchw)?;
    assert_eq!((rw, rh, u8_got.len()), (64, 64, 64 * 64 * 3));
    let ref_f = ((img_nchw
        .to_dtype(DType::F32)?
        .permute([0, 2, 3, 1])?
        .contiguous()?
        + 1.0)?
        * 0.5)?
        .clamp(0.0f32, 1.0f32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let max_px_diff = u8_got
        .iter()
        .zip(ref_f.iter())
        .map(|(&g, &r)| (g as i32 - (r * 255.0).round() as i32).abs())
        .max()
        .unwrap_or(0);
    println!("vae_nchw_to_rgb_u8: max_px_diff={max_px_diff}");
    assert!(max_px_diff <= 1);

    // Verify rescale_fp8_e4m3_u8 over all 256 byte values (ratio = 0.64)
    let all_bytes: Vec<u8> = (0..=255u8).collect();
    let t_in = Tensor::from_vec(all_bytes.clone(), (256,), &dev)?;
    let ratio = 0.64f32;
    let got = rescale_fp8_e4m3_u8(&t_in, ratio)?.to_vec1::<u8>()?;
    let fp8_to_f32 = |b: u8| -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as f32;
        if exp == 0 {
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else if exp == 15 && (b & 0x07) == 7 {
            f32::NAN
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        }
    };
    for &b in &all_bytes {
        if (b & 0x7F) == 0x7F {
            assert_eq!(got[b as usize], b);
            continue;
        }
        let expected_f = fp8_to_f32(b) * ratio;
        let got_f = fp8_to_f32(got[b as usize]);
        let err = (got_f - expected_f).abs();
        // Within half an FP8 E4M3FN ULP at expected_f magnitude
        let tol = expected_f.abs() * 0.08 + 0.001;
        assert!(
            err <= tol,
            "byte={b:#x} expected={expected_f} got={got_f} err={err}"
        );
    }
    println!("rescale_fp8_e4m3_u8: all 256 byte values verified (ratio={ratio})");
    dev.synchronize()?;
    Ok(())
}

#[test]
fn fbcache_ops_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    // 1. rel_l1_diff_bf16
    let a = Tensor::randn(0.0f32, 1.0, (2, 1024, 2048), &dev)?.to_dtype(DType::BF16)?;
    let b = (&a + &Tensor::randn(0.0f32, 0.05, (2, 1024, 2048), &dev)?.to_dtype(DType::BF16)?)?;
    let got_rel = rel_l1_diff_bf16(&a, &b)?;
    let af = a.to_dtype(DType::F32)?;
    let bf = b.to_dtype(DType::F32)?;
    let ref_rel = (&af - &bf)?.abs()?.sum_all()?.to_scalar::<f32>()?
        / bf.abs()?.sum_all()?.to_scalar::<f32>()?.max(1e-6);
    let rel_err = (got_rel - ref_rel).abs();
    println!("rel_l1_diff_bf16: got={got_rel:.6} ref={ref_rel:.6} err={rel_err:.6}");
    assert!(rel_err < 1e-4, "rel_l1_diff error too large: {rel_err}");

    // 2. sub_into_bf16 & add_into_bf16
    let out = Tensor::zeros(a.shape(), DType::BF16, &dev)?;
    sub_into_bf16(&b, &a, &out)?;
    let diff_ref = (&b - &a)?;
    let max_sub = (&out.to_dtype(DType::F32)? - &diff_ref.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(max_sub < 1e-5, "sub_into max_err={max_sub}");

    let out2 = Tensor::zeros(a.shape(), DType::BF16, &dev)?;
    add_into_bf16(&a, &out, &out2)?;
    let add_ref = (&a + &out)?;
    let max_add = (&out2.to_dtype(DType::F32)? - &add_ref.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(max_add < 1e-5, "add_into max_err={max_add}");
    Ok(())
}

#[test]
fn cudnn_nhwc_vae_ops_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    assert!(
        cudnn_available(),
        "expected cuDNN 9 to be available via dlopen"
    );

    let (b, h, w, cin, cout, kh, pad) =
        (1usize, 32usize, 32usize, 96usize, 192usize, 3usize, 1usize);
    let x_nchw = Tensor::randn(0.0f32, 0.5, (b, cin, h, w), &dev)?.to_dtype(DType::BF16)?;
    let w_nchw = Tensor::randn(0.0f32, 0.1, (cout, cin, kh, kh), &dev)?.to_dtype(DType::BF16)?;
    let bias = Tensor::randn(0.0f32, 0.1, (cout,), &dev)?.to_dtype(DType::BF16)?;
    let skip_nchw = Tensor::randn(0.0f32, 0.5, (b, cout, h, w), &dev)?.to_dtype(DType::BF16)?;

    let x_nhwc = x_nchw.permute([0, 2, 3, 1])?.contiguous()?;
    let w_nhwc = w_nchw.permute([0, 2, 3, 1])?.contiguous()?;
    let skip_nhwc = skip_nchw.permute([0, 2, 3, 1])?.contiguous()?;

    // 1. Conv2d + bias + skip
    let ref_conv = (x_nchw
        .conv2d(&w_nchw, pad, 1, 1, 1)?
        .broadcast_add(&bias.reshape((1, cout, 1, 1))?)?
        + &skip_nchw)?
        .permute([0, 2, 3, 1])?
        .contiguous()?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let got_conv = cudnn_conv2d_nhwc_bf16(&x_nhwc, &w_nhwc, &bias, Some(&skip_nhwc), pad)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cos_c = cosine_sim(&got_conv, &ref_conv);
    let err_c = got_conv
        .iter()
        .zip(ref_conv.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("cudnn_conv2d_nhwc_bf16 (with skip): cos={cos_c:.6} max_err={err_c:.5}");
    assert!(cos_c > 0.9999 && err_c < 0.05);

    // 2. Fused NHWC ChannelRmsNorm + SiLU
    let gamma = Tensor::randn(1.0f32, 0.2, (cin,), &dev)?.to_dtype(DType::BF16)?;
    let got_rmsn = fused_nhwc_rmsnorm_bf16(&x_nhwc, &gamma, true)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let xf = x_nhwc.to_dtype(DType::F32)?;
    let norm = xf
        .sqr()?
        .sum_keepdim(3)?
        .sqrt()?
        .clamp(1e-12f32, f32::MAX)?;
    let ref_rmsn = (((xf.broadcast_div(&norm)? * (cin as f64).sqrt())?)
        .broadcast_mul(&gamma.to_dtype(DType::F32)?.reshape((1, 1, 1, cin))?)?)
    .silu()?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let cos_r = cosine_sim(&got_rmsn, &ref_rmsn);
    let err_r = got_rmsn
        .iter()
        .zip(ref_rmsn.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("fused_nhwc_rmsnorm_bf16 silu=true: cos={cos_r:.6} max_err={err_r:.5}");
    assert!(cos_r > 0.9999 && err_r < 0.05);

    // 3. NHWC nearest 2x upsample
    let got_up = upsample_nearest2d_nhwc_bf16(&x_nhwc)?
        .permute([0, 3, 1, 2])?
        .contiguous()?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let ref_up = x_nchw
        .upsample_nearest2d(h * 2, w * 2)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let err_u = got_up
        .iter()
        .zip(ref_up.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("upsample_nearest2d_nhwc_bf16: max_err={err_u:.6}");
    assert!(err_u == 0.0);

    // 4. NHWC -> RGB U8
    let rgb_nchw = Tensor::randn(0.0f32, 0.8, (1, 3, 32, 32), &dev)?.to_dtype(DType::BF16)?;
    let rgb_nhwc = rgb_nchw.permute([0, 2, 3, 1])?.contiguous()?;
    let (rw1, rh1, b1) = vae_nchw_to_rgb_u8(&rgb_nchw)?;
    let (rw2, rh2, b2) = vae_nhwc_to_rgb_u8(&rgb_nhwc)?;
    assert_eq!((rw1, rh1), (rw2, rh2));
    assert_eq!(b1, b2);
    println!("vae_nhwc_to_rgb_u8: exact match with NCHW variant");
    Ok(())
}

#[test]
fn fused_mxfp8_ops_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mx_path = test_diffusion_model_path("MiaoMiao_RealSkin_Anima_mxfp8.safetensors");
    if !mx_path.exists() {
        println!("skipping fused_mxfp8_ops_accuracy: model not found");
        return Ok(());
    }
    let file = File::open(mx_path)?;
    // SAFETY: read-only memory mapping of local safetensors file for test verification.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let st = SafeTensors::deserialize(&mmap).unwrap();
    let eps = 1e-6f32;
    let (g, s, d) = (2usize, 150usize, 2048usize);

    let load_mx = |base: &str| -> Result<(Tensor, Tensor)> {
        let wv = st.tensor(&format!("{base}.weight")).unwrap();
        let sv = st.tensor(&format!("{base}.weight_scale")).unwrap();
        Ok((
            Tensor::from_raw_buffer(wv.data(), DType::U8, wv.shape(), &dev)?,
            Tensor::from_raw_buffer(sv.data(), DType::U8, sv.shape(), &dev)?,
        ))
    };

    let (wq, wqs) = load_mx("net.blocks.2.self_attn.q_proj")?;
    let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
    let y = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
    let mod_prev = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;
    let mod_next = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;

    // 1. adaln_mxfp8_linear_packed (fused keeps F32 before E4M3 quant, so minor BF16-round diff vs unfused)
    let norm_ref = fused_adaln_layernorm_packed_bf16(&x, &mod_next, eps)?;
    let y_ref = mxfp8_linear(&norm_ref, &wq, &wqs)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let y_got = adaln_mxfp8_linear_packed(&x, &mod_next, &wq, &wqs, eps, &[g, s])?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cos_a = cosine_sim(&y_got, &y_ref);
    println!("adaln_mxfp8_linear_packed: cos={cos_a:.6}");
    assert!(cos_a > 0.9998, "adaln_mxfp8 cos={cos_a}");

    // 2. residual_gate_adaln_mxfp8_linear_packed
    let ref_x = fused_residual_gate_packed_bf16(&x, &y, &mod_prev)?;
    let ref_n2 = fused_adaln_layernorm_packed_bf16(&ref_x, &mod_next, eps)?;
    let ref_lin2 = mxfp8_linear(&ref_n2, &wq, &wqs)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let (got_x, got_lin2) = residual_gate_adaln_mxfp8_linear_packed(
        &x,
        &y,
        &mod_prev,
        &mod_next,
        &wq,
        &wqs,
        eps,
        &[g, s],
    )?;
    let cos_rx = cosine_sim(
        &got_x
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        &ref_x
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
    );
    let cos_rl = cosine_sim(
        &got_lin2
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        &ref_lin2,
    );
    println!("residual_gate_adaln_mxfp8_linear_packed: cos_x={cos_rx:.6} cos_lin={cos_rl:.6}");
    assert!(cos_rx > 0.99999 && cos_rl > 0.9998);

    // 3. gelu_mxfp8_linear (using real MLP layer2 weight [2048, 8192])
    let (w2, w2s) = load_mx("net.blocks.2.mlp.layer2")?;
    let h = Tensor::randn(0.0f32, 1.0, (g * s, 8192), &dev)?.to_dtype(DType::BF16)?;
    let g_ref = mxfp8_linear(&h.gelu_erf()?, &w2, &w2s)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let g_got = gelu_mxfp8_linear(&h, &w2, &w2s)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cos_g = cosine_sim(&g_got, &g_ref);
    println!("gelu_mxfp8_linear: cos={cos_g:.6}");
    assert!(cos_g > 0.9998, "gelu_mxfp8 cos={cos_g}");
    Ok(())
}

#[test]
fn beta1_inplace_add_and_pinned_async_h2d() -> Result<()> {
    let _nvfp4_guard = lock_nvfp4_test();
    let dev = Device::new_cuda(0)?;
    // 1. Pinned host register + async non-blocking copy stream exact byte check
    let data: Vec<u8> = (0..(128 * 1024)).map(|i| (i * 37 + 13) as u8).collect();
    let t_cpu = Tensor::from_vec(data.clone(), (128 * 1024,), &Device::Cpu)?;
    let _pin = pin_cpu_tensor(&t_cpu).expect("pin_cpu_tensor should succeed on 128KiB host tensor");
    let t_gpu = copy_h2d_async_tensor(&t_cpu, &dev)?;
    copy_stream_commit()?;
    copy_stream_wait(&dev)?;
    let got = t_gpu.to_vec1::<u8>()?;
    assert_eq!(got, data, "pinned async H2D bytes mismatch");

    // 2. beta=1.0 in-place add on MXFP8 (real checkpoint weights, cache-miss + cache-hit)
    let mx_path = test_diffusion_model_path("MiaoMiao_RealSkin_Anima_mxfp8.safetensors");
    if mx_path.exists() {
        let file = File::open(mx_path)?;
        // SAFETY: read-only memory mapping of local safetensors file for test verification.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let load_mx = |base: &str| -> Result<(Tensor, Tensor)> {
            let wt = st.tensor(&format!("{base}.weight"))?;
            let sc = st.tensor(&format!("{base}.weight_scale"))?;
            let w = Tensor::from_raw_buffer(wt.data(), DType::U8, wt.shape(), &dev)?;
            let s = Tensor::from_raw_buffer(sc.data(), DType::U8, sc.shape(), &dev)?;
            Ok((w, s))
        };
        let (wq, wqs) = load_mx("net.blocks.2.self_attn.q_proj")?;
        let x = Tensor::randn(0.0f32, 1.0, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
        let acc = Tensor::randn(0.0f32, 0.5, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
        let ref_out = (mxfp8_linear(&x, &wq, &wqs)? + &acc)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for iter in 0..2 {
            let acc_mut = acc.copy()?;
            mxfp8_linear_add_inplace(&x, &wq, &wqs, &acc_mut)?;
            let got_out = acc_mut
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got_out, &ref_out);
            println!("mxfp8_linear_add_inplace iter={iter}: cos={cos:.6}");
            assert!(cos > 0.9999, "mxfp8 beta=1.0 iter={iter} cos={cos}");
        }
    }

    // 3. beta=1.0 in-place add on NVFP4 (real checkpoint weights, cache-miss + cache-hit)
    let nv_path = test_diffusion_model_path("MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
    if nv_path.exists() {
        let file = File::open(nv_path)?;
        // SAFETY: read-only memory mapping of local safetensors file for test verification.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;
        let wt = st.tensor("net.blocks.2.self_attn.q_proj.weight")?;
        let sc = st.tensor("net.blocks.2.self_attn.q_proj.weight_scale")?;
        let s2t = st.tensor("net.blocks.2.self_attn.q_proj.weight_scale_2")?;
        let w = Tensor::from_raw_buffer(wt.data(), DType::U8, wt.shape(), &dev)?;
        let s = Tensor::from_raw_buffer(sc.data(), DType::U8, sc.shape(), &dev)?;
        let s2 = f32::from_le_bytes(s2t.data()[0..4].try_into().unwrap());
        let x = Tensor::randn(0.0f32, 1.0, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
        let acc = Tensor::randn(0.0f32, 0.5, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
        // Warm up delayed amax cache so reference and in-place beta=1.0 calls share the same scale.
        let _ = nvfp4_linear(&x, &w, &s, s2)?;
        let ref_out = (nvfp4_linear(&x, &w, &s, s2)? + &acc)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for iter in 0..2 {
            let acc_mut = acc.copy()?;
            nvfp4_linear_add_inplace(&x, &w, &s, s2, &acc_mut)?;
            let got_out = acc_mut
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got_out, &ref_out);
            println!("nvfp4_linear_add_inplace iter={iter}: cos={cos:.6}");
            assert!(cos > 0.9999, "nvfp4 beta=1.0 iter={iter} cos={cos}");
        }
    }
    dev.synchronize()?;
    Ok(())
}

#[test]
fn parallel_upload_and_mempool() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    cuda_mempool_set_threshold(u64::MAX)?;

    // Verify ParallelUploadPool uploads multi-chunk tensors byte-exactly across workers.
    let pool = ParallelUploadPool::new(4, 1024 * 1024)?;
    let n = 3 * 1024 * 1024 + 17;
    let data0: Vec<u8> = (0..n).map(|i| (i * 13 + 7) as u8).collect();
    let data1: Vec<u8> = (0..n).map(|i| (i * 29 + 3) as u8).collect();
    let (t0, p0) = ParallelUploadPool::alloc_uninit_tensor(DType::U8, &[n], &dev)?;
    let (t1, p1) = ParallelUploadPool::alloc_uninit_tensor(DType::U8, &[n], &dev)?;
    pool.mark_allocs(&dev)?;
    std::thread::scope(|s| -> Result<()> {
        let h0 = s.spawn(|| pool.upload_raw(0, p0, &data0));
        let h1 = s.spawn(|| pool.upload_raw(1, p1, &data1));
        h0.join().unwrap()?;
        h1.join().unwrap()?;
        Ok(())
    })?;
    pool.finish()?;
    drop(pool);

    assert_eq!(t0.to_vec1::<u8>()?, data0, "worker 0 upload mismatch");
    assert_eq!(t1.to_vec1::<u8>()?, data1, "worker 1 upload mismatch");
    drop(t0);
    drop(t1);
    cuda_mempool_trim(0)?;
    let (free, total) = cuda_mem_info()?;
    println!(
        "parallel_upload_and_mempool ok: free={}/{} MiB",
        free / (1024 * 1024),
        total / (1024 * 1024)
    );
    assert!(total > 0 && free > 0);
    Ok(())
}

#[test]
fn release_cuda_scratch_is_idempotent_and_preserves_outputs() -> Result<()> {
    let dev = Device::new_cuda(0)?;

    // Exercise SageAttention2++ BSHD, cuDNN conv2d NHWC, and NVFP4/cuBLASLt scratch paths.
    let q = Tensor::randn(0.0f32, 0.5, (1, 2048, 4, 128), &dev)?.to_dtype(DType::BF16)?;
    let k = Tensor::randn(0.0f32, 0.5, (1, 2048, 4, 128), &dev)?.to_dtype(DType::BF16)?;
    let v = Tensor::randn(0.0f32, 0.5, (1, 2048, 4, 128), &dev)?.to_dtype(DType::BF16)?;
    let scale = (128.0f64).powf(-0.5) as f32;
    let sage_ref = sage2pp_bshd_bf16(&q, &k, &v, scale, false)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let has_cudnn = cudnn_available();
    let conv_inputs = if has_cudnn {
        let x_nhwc = Tensor::randn(0.0f32, 0.5, (1, 32, 32, 64), &dev)?.to_dtype(DType::BF16)?;
        let w_nhwc = Tensor::randn(0.0f32, 0.2, (64, 3, 3, 64), &dev)?.to_dtype(DType::BF16)?;
        let bias = Tensor::zeros((64,), DType::BF16, &dev)?;
        let conv_ref = cudnn_conv2d_nhwc_bf16(&x_nhwc, &w_nhwc, &bias, None, 1)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Some((x_nhwc, w_nhwc, bias, conv_ref))
    } else {
        None
    };

    // Call release twice to verify idempotency.
    release_cuda_scratch();
    release_cuda_scratch();
    cuda_mempool_trim(0)?;

    let sage_after = sage2pp_bshd_bf16(&q, &k, &v, scale, false)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(
        sage_ref, sage_after,
        "Sage output changed after release_cuda_scratch"
    );

    if let Some((x_nhwc, w_nhwc, bias, conv_ref)) = conv_inputs {
        let conv_after = cudnn_conv2d_nhwc_bf16(&x_nhwc, &w_nhwc, &bias, None, 1)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(
            conv_ref, conv_after,
            "cuDNN output changed after release_cuda_scratch"
        );
    }
    release_cuda_scratch();
    Ok(())
}

#[test]
fn vae_attn_d384_qkv_bf16_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let scale = (384.0f64).powf(-0.5) as f32;
    for &hw in &[64usize, 100usize, 1024usize] {
        let qkv_f32 = Tensor::randn(0.0f32, 0.5, (1, hw, 1152), &dev)?;
        let qkv_bf16 = qkv_f32.to_dtype(DType::BF16)?;

        let got = vae_attn_d384_qkv_bf16(&qkv_bf16, scale)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let q = qkv_bf16
            .to_dtype(DType::F32)?
            .narrow(2, 0, 384)?
            .contiguous()?;
        let k = qkv_bf16
            .to_dtype(DType::F32)?
            .narrow(2, 384, 384)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv_bf16
            .to_dtype(DType::F32)?
            .narrow(2, 768, 384)?
            .contiguous()?;
        let scores = (q.matmul(&k)? * (scale as f64))?;
        let max_s = scores.max_keepdim(2)?;
        let exps = scores.broadcast_sub(&max_s)?.exp()?;
        let attn = exps.broadcast_div(&exps.sum_keepdim(2)?)?;
        let ref_out = attn.matmul(&v)?.flatten_all()?.to_vec1::<f32>()?;

        let cos = cosine_sim(&got, &ref_out);
        let max_err = got
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("vae_attn_d384_qkv_bf16 hw={hw}: cos={cos:.6} max_err={max_err:.5}");
        assert!(cos > 0.9999, "hw={hw} cos={cos}");
        assert!(max_err < 2e-2, "hw={hw} max_err={max_err}");
    }
    Ok(())
}

#[test]
fn vae_tile_scatter_add_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let (out_h, out_w, th, tw, feather) = (24usize, 24usize, 16usize, 16usize, 4usize);
    let accum = Tensor::zeros((1, out_h, out_w, 3), DType::F32, &dev)?;
    let wsum = Tensor::zeros((out_h, out_w), DType::F32, &dev)?;

    let mut ref_acc = vec![0.0f32; out_h * out_w * 3];
    let mut ref_w = vec![0.0f32; out_h * out_w];

    let coords = [(0usize, 0usize), (0, 8), (8, 0), (8, 8)];
    for (idx, &(gy, gx)) in coords.iter().enumerate() {
        let vals: Vec<f32> = (0..(th * tw * 3))
            .map(|i| (((i + idx * 17) % 101) as f32 / 50.0) - 1.0)
            .collect();
        let tile = Tensor::from_vec(vals.clone(), (1, th, tw, 3), &dev)?.to_dtype(DType::BF16)?;
        let tile_f = tile.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (ht, hb, hl, hr) = (gy > 0, gy + th < out_h, gx > 0, gx + tw < out_w);
        vae_tile_scatter_add_nhwc_bf16(&tile, &accum, &wsum, gy, gx, feather, ht, hb, hl, hr)?;
        for dy in 0..th {
            let wy = if ht && dy < feather {
                (dy as f32 + 0.5) / feather as f32
            } else if hb && dy >= th - feather {
                ((th - 1 - dy) as f32 + 0.5) / feather as f32
            } else {
                1.0
            };
            for dx in 0..tw {
                let wx = if hl && dx < feather {
                    (dx as f32 + 0.5) / feather as f32
                } else if hr && dx >= tw - feather {
                    ((tw - 1 - dx) as f32 + 0.5) / feather as f32
                } else {
                    1.0
                };
                let w = wy * wx;
                let src = (dy * tw + dx) * 3;
                let px = (gy + dy) * out_w + (gx + dx);
                ref_w[px] += w;
                for c in 0..3 {
                    ref_acc[px * 3 + c] += tile_f[src + c] * w;
                }
            }
        }
    }

    let (_, _, got_u8) = vae_accum_nhwc_f32_to_rgb_u8(&accum, &wsum)?;
    for px in 0..(out_h * out_w) {
        let iw = 1.0 / ref_w[px].max(1e-6);
        for c in 0..3 {
            let v = ((ref_acc[px * 3 + c] * iw + 1.0) * 0.5).clamp(0.0, 1.0);
            let exp = (v * 255.0).round() as i32;
            let diff = (got_u8[px * 3 + c] as i32 - exp).abs();
            assert!(
                diff <= 1,
                "px={px} c={c} got={} exp={exp}",
                got_u8[px * 3 + c]
            );
        }
    }
    Ok(())
}

#[test]
fn vae_tile_scatter_add_nchw_and_normalize_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let (c, out_h, out_w, th, tw, feather) = (16usize, 24usize, 24usize, 16usize, 16usize, 4usize);
    let accum = Tensor::zeros((1, c, out_h, out_w), DType::F32, &dev)?;
    let wsum = Tensor::zeros((out_h, out_w), DType::F32, &dev)?;

    let mut ref_acc = vec![0.0f32; c * out_h * out_w];
    let mut ref_w = vec![0.0f32; out_h * out_w];

    let coords = [(0usize, 0usize), (0, 8), (8, 0), (8, 8)];
    for (idx, &(gy, gx)) in coords.iter().enumerate() {
        let vals: Vec<f32> = (0..(c * th * tw))
            .map(|i| (((i + idx * 31) % 97) as f32 / 48.0) - 1.0)
            .collect();
        let tile = Tensor::from_vec(vals, (1, c, th, tw), &dev)?.to_dtype(DType::BF16)?;
        let tile_f = tile.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (ht, hb, hl, hr) = (gy > 0, gy + th < out_h, gx > 0, gx + tw < out_w);
        vae_tile_scatter_add_nchw_bf16(&tile, &accum, &wsum, gy, gx, feather, ht, hb, hl, hr)?;
        for dy in 0..th {
            let wy = if ht && dy < feather {
                (dy as f32 + 0.5) / feather as f32
            } else if hb && dy >= th - feather {
                ((th - 1 - dy) as f32 + 0.5) / feather as f32
            } else {
                1.0
            };
            for dx in 0..tw {
                let wx = if hl && dx < feather {
                    (dx as f32 + 0.5) / feather as f32
                } else if hr && dx >= tw - feather {
                    ((tw - 1 - dx) as f32 + 0.5) / feather as f32
                } else {
                    1.0
                };
                let w = wy * wx;
                let px = (gy + dy) * out_w + (gx + dx);
                ref_w[px] += w;
                for ch in 0..c {
                    let src = (ch * th + dy) * tw + dx;
                    let dst = ch * (out_h * out_w) + px;
                    ref_acc[dst] += tile_f[src] * w;
                }
            }
        }
    }

    vae_accum_nchw_f32_normalize_inplace(&accum, &wsum)?;
    let got = accum.flatten_all()?.to_vec1::<f32>()?;
    let mut max_err = 0.0f32;
    for ch in 0..c {
        for (px, &w) in ref_w.iter().enumerate() {
            let idx = ch * (out_h * out_w) + px;
            let exp = ref_acc[idx] / w.max(1e-6);
            max_err = max_err.max((got[idx] - exp).abs());
        }
    }
    println!("vae_tile_scatter_add_nchw_bf16 + normalize: max_err={max_err:.6}");
    assert!(max_err < 1e-4, "max_err={max_err}");
    Ok(())
}

#[test]
fn fused_sampler_step_and_philox_accuracy() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let n = 65536usize;

    // 1. Philox determinism & distribution sanity check
    let z1 = philox_randn_f32(&[1, 16, 1, 64, 64], 42, 0, &dev)?;
    let z2 = philox_randn_f32(&[1, 16, 1, 64, 64], 42, 0, &dev)?;
    let z3 = philox_randn_f32(&[1, 16, 1, 64, 64], 42, 1, &dev)?;
    let v1 = z1.flatten_all()?.to_vec1::<f32>()?;
    let v2 = z2.flatten_all()?.to_vec1::<f32>()?;
    let v3 = z3.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(v1, v2, "philox must be deterministic for same seed+offset");
    assert_ne!(v1, v3, "philox must differ for distinct offsets");
    let mean = v1.iter().copied().sum::<f32>() / n as f32;
    let var = v1.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / n as f32;
    assert!(mean.abs() < 0.03, "mean={mean}");
    assert!((var - 1.0).abs() < 0.05, "var={var}");

    // 2. Euler step: x += dt * v
    let x0 = Tensor::randn(0.0f32, 1.0, (1, 16, 1, 32, 32), &dev)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, 16, 1, 32, 32), &dev)?;
    let x_euler = x0.copy()?;
    let dt = -0.125f32;
    euler_step_f32_v(&x_euler, &v, dt)?;
    let ref_euler = (&x0 + (&v * (dt as f64))?)?;
    let err_euler = (&x_euler - &ref_euler)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(err_euler < 1e-5, "err_euler={err_euler}");

    // 3. DPM++ 2M step
    let x_dpm = x0.copy()?;
    let prev_x0 = Tensor::randn(0.0f32, 1.0, (1, 16, 1, 32, 32), &dev)?;
    let prev_x0_mut = prev_x0.copy()?;
    let (sigma, ratio, corr_coeff) = (0.6f32, 0.75f32, 0.25f32);
    dpmpp2m_step_f32_v(&x_dpm, &v, &prev_x0_mut, true, sigma, ratio, corr_coeff)?;
    let ref_x0 = (&x0 - (&v * (sigma as f64))?)?;
    let ref_d_eff = (&ref_x0 + ((&ref_x0 - &prev_x0)? * (corr_coeff as f64))?)?;
    let ref_x_dpm = ((&x0 * (ratio as f64))? + (&ref_d_eff * (1.0 - ratio as f64))?)?;
    let err_dpm = (&x_dpm - &ref_x_dpm)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let err_px0 = (&prev_x0_mut - &ref_x0)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        err_dpm < 1e-5 && err_px0 < 1e-5,
        "err_dpm={err_dpm} err_px0={err_px0}"
    );

    // 4. Euler Ancestral step (fused Philox noise)
    let x_ea = x0.copy()?;
    let (sigma_next, s_down, s_up, seed, offset) = (0.45f32, 0.35f32, 0.28f32, 12345u64, 7u64);
    euler_ancestral_step_f32(&x_ea, &v, sigma, sigma_next, s_down, s_up, seed, offset)?;
    let noise = philox_randn_f32(x0.dims(), seed, offset, &dev)?;
    let eps_hat = (&ref_x0 + &v)?;
    let ref_ea = (((&ref_x0 * (1.0 - sigma_next as f64))? + (&eps_hat * (s_down as f64))?)?
        + (&noise * (s_up as f64))?)?;
    let err_ea = (&x_ea - &ref_ea)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(err_ea < 1e-5, "err_ea={err_ea}");

    // 5. DPM++ 2M SDE step (fused Philox noise)
    let x_sde = x0.copy()?;
    let prev_x0_sde = prev_x0.copy()?;
    dpmpp2m_sde_step_f32(
        &x_sde,
        &v,
        &prev_x0_sde,
        true,
        sigma,
        sigma_next,
        corr_coeff,
        s_down,
        s_up,
        seed,
        offset,
    )?;
    let ref_sde = (((&ref_d_eff * (1.0 - sigma_next as f64))? + (&eps_hat * (s_down as f64))?)?
        + (&noise * (s_up as f64))?)?;
    let err_sde = (&x_sde - &ref_sde)?.abs()?.max_all()?.to_scalar::<f32>()?;
    let err_sde_d = (&prev_x0_sde - &ref_x0)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        err_sde < 1e-5 && err_sde_d < 1e-5,
        "err_sde={err_sde} err_sde_d={err_sde_d}"
    );

    // 6. UniPC step
    let x_u = x0.copy()?;
    let prev_x = Tensor::randn(0.0f32, 1.0, (1, 16, 1, 32, 32), &dev)?;
    let prev_x_u = prev_x.copy()?;
    let prev_x0_u = prev_x0.copy()?;
    let (prev_ratio, pred_corr_coeff) = (0.8f32, 0.2f32);
    unipc_step_f32(
        &x_u,
        &v,
        &prev_x_u,
        &prev_x0_u,
        true,
        true,
        sigma,
        ratio,
        prev_ratio,
        pred_corr_coeff,
    )?;
    let d_corr = (&ref_x0 - &prev_x0)?;
    let x_pred_corr = ((&prev_x * (prev_ratio as f64))? + (&prev_x0 * (1.0 - prev_ratio as f64))?)?;
    let x_corr = (&x_pred_corr + (&d_corr * (0.5 * (1.0 - prev_ratio as f64)))?)?;
    let d_pred = (&ref_x0 + (&d_corr * (pred_corr_coeff as f64))?)?;
    let ref_u = ((&x_corr * (ratio as f64))? + (&d_pred * (1.0 - ratio as f64))?)?;
    let err_u = (&x_u - &ref_u)?.abs()?.max_all()?.to_scalar::<f32>()?;
    let err_ux = (&prev_x_u - &x_corr)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let err_ud = (&prev_x0_u - &ref_x0)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        err_u < 1e-5 && err_ux < 1e-5 && err_ud < 1e-5,
        "err_u={err_u} err_ux={err_ux} err_ud={err_ud}"
    );

    println!("fused_sampler_step_and_philox_accuracy: all 6 kernels verified (max_err < 1e-5)");
    Ok(())
}

#[test]
fn bf16_pingpong_slot_sync_with_empty_u8_slab() -> Result<()> {
    let _nvfp4_guard = lock_nvfp4_test();
    let dev = Device::new_cuda(0)?;
    let dim = 2048usize;
    let rows = 1024usize;
    let n_blocks = 8usize;

    let empty_u8_cpu = Tensor::zeros((0,), DType::U8, &Device::Cpu)?;
    let empty_u8_slots = [
        Tensor::zeros((0,), DType::U8, &dev)?,
        Tensor::zeros((0,), DType::U8, &dev)?,
    ];
    let bf16_slots = [
        Tensor::zeros((dim * dim,), DType::BF16, &dev)?,
        Tensor::zeros((dim * dim,), DType::BF16, &dev)?,
    ];

    let mut cpu_slabs = Vec::with_capacity(n_blocks);
    let mut pins = Vec::with_capacity(n_blocks);
    for idx in 0..n_blocks {
        let val = (idx + 1) as f32;
        let t = Tensor::full(val, (dim * dim,), &Device::Cpu)?.to_dtype(DType::BF16)?;
        if let Some(g) = pin_cpu_tensor(&t) {
            pins.push(g);
        }
        cpu_slabs.push(t);
    }

    let x = Tensor::ones((rows, dim), DType::BF16, &dev)?;

    // Test both wait-only empty u8_slab + bf16_slab(wait=false) and direct bf16_slab(wait=true).
    for wait_via_empty_u8 in [true, false] {
        slot_mark_done(0, &dev)?;
        slot_mark_done(1, &dev)?;

        let prefetch = |block_idx: usize, slot: usize| -> Result<()> {
            if wait_via_empty_u8 {
                copy_h2d_slot_async_into(slot, true, &empty_u8_slots[slot], &empty_u8_cpu)?;
                copy_h2d_slot_async_into(slot, false, &bf16_slots[slot], &cpu_slabs[block_idx])?;
            } else {
                copy_h2d_slot_async_into(slot, true, &bf16_slots[slot], &cpu_slabs[block_idx])?;
            }
            copy_stream_commit()?;
            Ok(())
        };

        prefetch(0, 0)?;
        copy_stream_wait(&dev)?;

        let mut outputs = Vec::with_capacity(n_blocks);
        for idx in 0..n_blocks {
            let slot = idx & 1;
            if idx + 1 < n_blocks {
                prefetch(idx + 1, slot ^ 1)?;
            }
            let w = bf16_slots[slot].reshape((dim, dim))?;
            // Issue several matmuls so compute_stream stays busy on `slot` while copy_stream
            // tries to prefetch `idx + 1` and subsequent blocks into the ping-pong slots.
            let mut y = x.matmul(&w)?;
            for _ in 0..3 {
                y = x.matmul(&w)?;
            }
            outputs.push(y);
            slot_mark_done(slot, &dev)?;
            if idx + 1 < n_blocks {
                copy_stream_wait(&dev)?;
            }
        }
        dev.synchronize()?;

        for (idx, y) in outputs.iter().enumerate() {
            let expected = (dim as f32) * ((idx + 1) as f32);
            let vals = y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let min_v = vals.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (min_v - expected).abs() < 1e-2 && (max_v - expected).abs() < 1e-2,
                "slot race detected (wait_via_empty_u8={wait_via_empty_u8}, idx={idx}): expected={expected}, got range=[{min_v}, {max_v}]"
            );
        }
    }
    drop(pins);
    Ok(())
}

#[test]
fn dit_fused_rmsnorm_rope_interleaved_and_gates_match_ref() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let (b, s, h, d) = (1usize, 37usize, 6usize, 128usize);
    let q_dim = h * d;
    let qkv = Tensor::randn(0.0f32, 0.5, (b, s, 3 * q_dim), &dev)?.to_dtype(DType::BF16)?;
    let w = Tensor::randn(1.0f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
    let cos = Tensor::randn(0.0f32, 0.5, (s, d / 2), &dev)?.to_dtype(DType::F32)?;
    let sin = Tensor::randn(0.0f32, 0.5, (s, d / 2), &dev)?.to_dtype(DType::F32)?;
    let eps = 1e-5f32;

    // Test Q offset 0 and K offset q_dim.
    for col_off in [0usize, q_dim] {
        let got = fused_rmsnorm_rope_interleaved_bshd_bf16(
            &qkv,
            &w,
            &cos,
            &sin,
            h,
            d,
            3 * q_dim,
            col_off,
            eps,
        )?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

        let x = qkv
            .narrow(2, col_off, q_dim)?
            .reshape((b, s, h, d))?
            .to_dtype(DType::F32)?;
        let mean_sq = x.sqr()?.mean_keepdim(3)?;
        let inv_rms = (mean_sq + eps as f64)?.sqrt()?.recip()?;
        let xn = x
            .broadcast_mul(&inv_rms)?
            .broadcast_mul(&w.to_dtype(DType::F32)?)?;
        let xp = xn.reshape((b, s, h, d / 2, 2))?;
        let x0 = xp.narrow(4, 0, 1)?.squeeze(4)?;
        let x1 = xp.narrow(4, 1, 1)?.squeeze(4)?;
        let c = cos.reshape((1, s, 1, d / 2))?;
        let sn = sin.reshape((1, s, 1, d / 2))?;
        let o0 = (x0.broadcast_mul(&c)? - x1.broadcast_mul(&sn)?)?;
        let o1 = (x0.broadcast_mul(&sn)? + x1.broadcast_mul(&c)?)?;
        let expected = Tensor::stack(&[&o0, &o1], 4)?
            .reshape((b, s, h, d))?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 2e-2,
            "rmsnorm_rope_interleaved off={col_off} max_err={max_err}"
        );
    }

    // Scale-only modulated RMSNorm.
    let dim = 256usize;
    let x = Tensor::randn(0.0f32, 0.5, (1, 19, dim), &dev)?.to_dtype(DType::BF16)?;
    let nw = Tensor::randn(1.0f32, 0.2, (dim,), &dev)?.to_dtype(DType::BF16)?;
    let sc = Tensor::randn(0.0f32, 0.3, (1, 1, dim), &dev)?.to_dtype(DType::BF16)?;
    let got_m = fused_modulated_rmsnorm_bf16(&x, &nw, Some(&sc), None, eps)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let xf = x.to_dtype(DType::F32)?;
    let inv_rms = (xf.sqr()?.mean_keepdim(2)? + eps as f64)?.sqrt()?.recip()?;
    let ref_m = xf
        .broadcast_mul(&inv_rms)?
        .broadcast_mul(&nw.to_dtype(DType::F32)?)?
        .broadcast_mul(&(sc.to_dtype(DType::F32)? + 1.0)?)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let err_m = got_m
        .iter()
        .zip(ref_m.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_m < 2e-2, "scale-only modulated rmsnorm err={err_m}");

    // RMSNorm + tanh(gate) residual.
    let y = Tensor::randn(0.0f32, 0.5, (1, 19, dim), &dev)?.to_dtype(DType::BF16)?;
    let gate = Tensor::randn(0.0f32, 0.8, (1, 1, dim), &dev)?.to_dtype(DType::BF16)?;
    let got_g = fused_rmsnorm_tanh_gate_res_bf16(&x, &y, &nw, &gate, eps)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let yf = y.to_dtype(DType::F32)?;
    let inv_y = (yf.sqr()?.mean_keepdim(2)? + eps as f64)?.sqrt()?.recip()?;
    let yn = yf
        .broadcast_mul(&inv_y)?
        .broadcast_mul(&nw.to_dtype(DType::F32)?)?;
    let ref_g = (xf + yn.broadcast_mul(&gate.to_dtype(DType::F32)?.tanh()?)?)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let err_g = got_g
        .iter()
        .zip(ref_g.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_g < 2e-2, "rmsnorm_tanh_gate_res err={err_g}");
    Ok(())
}

#[test]
fn dit_fused_swiglu_and_nvfp4_linear_match_ref() -> Result<()> {
    let _guard = lock_nvfp4_test();
    let dev = Device::new_cuda(0)?;
    let (m, k, n) = (33usize, 128usize, 64usize);
    let x1 = Tensor::randn(0.0f32, 0.5, (1, m, k), &dev)?.to_dtype(DType::BF16)?;
    let x3 = Tensor::randn(0.0f32, 0.5, (1, m, k), &dev)?.to_dtype(DType::BF16)?;
    let packed = Tensor::cat(&[&x1, &x3], 2)?;

    let ref_h =
        (x1.to_dtype(DType::F32)?.silu()? * x3.to_dtype(DType::F32)?)?.to_dtype(DType::BF16)?;
    let ref_h_v = ref_h
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let got_p = fused_swiglu_bf16(&packed)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let got_s = fused_swiglu_split_bf16(&x1, &x3)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let err_p = got_p
        .iter()
        .zip(ref_h_v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let err_s = got_s
        .iter()
        .zip(ref_h_v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_p < 2e-2, "fused_swiglu err={err_p}");
    assert!(err_s < 2e-2, "fused_swiglu_split err={err_s}");

    // Fused SwiGLU + NVFP4 linear (packed & split).
    let w_fp4 = Tensor::full(0x11u8, (n, k / 2), &dev)?;
    let w_scale_rows = n.div_ceil(128) * 128;
    let w_scale_cols = (k / 16).div_ceil(4) * 4;
    let w_scale = Tensor::full(0x38u8, (w_scale_rows, w_scale_cols), &dev)?;
    let s2 = 0.05f32;

    let ref_y = nvfp4_linear(&ref_h, &w_fp4, &w_scale, s2)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    clear_nvfp4_delayed_amax_cache();
    let got_np = swiglu_nvfp4_linear(&packed, &w_fp4, &w_scale, s2)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    clear_nvfp4_delayed_amax_cache();
    let got_ns = swiglu_split_nvfp4_linear(&x1, &x3, &w_fp4, &w_scale, s2)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let err_np = got_np
        .iter()
        .zip(ref_y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let err_ns = got_ns
        .iter()
        .zip(ref_y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_np < 2e-2, "swiglu_nvfp4_linear err={err_np}");
    assert!(err_ns < 2e-2, "swiglu_split_nvfp4_linear err={err_ns}");
    Ok(())
}

#[test]
fn vae_nhwc_conv2d_and_groupnorm_match_ref() -> Result<()> {
    let dev = Device::new_cuda(0)?;

    // Test Conv2d NHWC: (kh, pad, c_in, c_out, h, w, with_bias, with_skip)
    let cases = [
        (
            1usize, 0usize, 32usize, 32usize, 16usize, 16usize, true, false,
        ),
        (3, 1, 32, 64, 17, 19, true, false),
        (3, 1, 64, 64, 17, 19, true, true),
        (3, 1, 64, 3, 16, 16, true, false),
        (3, 1, 16, 32, 24, 24, false, false),
    ];
    for (kh, pad, c_in, c_out, h, w, with_bias, with_skip) in cases {
        let x_nchw = Tensor::randn(0.0f32, 0.4, (1, c_in, h, w), &dev)?.to_dtype(DType::BF16)?;
        let w_nchw =
            Tensor::randn(0.0f32, 0.2, (c_out, c_in, kh, kh), &dev)?.to_dtype(DType::BF16)?;
        let bias = with_bias
            .then(|| Tensor::randn(0.0f32, 0.1, (c_out,), &dev)?.to_dtype(DType::BF16))
            .transpose()?;
        let skip_nchw = with_skip
            .then(|| Tensor::randn(0.0f32, 0.3, (1, c_out, h, w), &dev)?.to_dtype(DType::BF16))
            .transpose()?;

        let mut ref_nchw =
            x_nchw
                .to_dtype(DType::F32)?
                .conv2d(&w_nchw.to_dtype(DType::F32)?, pad, 1, 1, 1)?;
        if let Some(bt) = &bias {
            ref_nchw =
                ref_nchw.broadcast_add(&bt.to_dtype(DType::F32)?.reshape((1, c_out, 1, 1))?)?;
        }
        if let Some(s) = &skip_nchw {
            ref_nchw = (ref_nchw + s.to_dtype(DType::F32)?)?;
        }
        let ref_v = ref_nchw
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .permute([0, 2, 3, 1])?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let x_nhwc = x_nchw.permute([0, 2, 3, 1])?.contiguous()?;
        let w_nhwc = w_nchw.permute([0, 2, 3, 1])?.contiguous()?;
        let skip_nhwc = skip_nchw
            .as_ref()
            .map(|s| s.permute([0, 2, 3, 1])?.contiguous())
            .transpose()?;
        let got_v = conv2d_nhwc_bf16(&x_nhwc, &w_nhwc, bias.as_ref(), skip_nhwc.as_ref(), kh, pad)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got_v, &ref_v);
        let max_err = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_abs = ref_v.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let max_rel = max_err / max_abs;
        println!(
            "conv2d_nhwc kh={kh} c_in={c_in} c_out={c_out} bias={with_bias} skip={with_skip}: cos={cos:.6} max_err={max_err:.5} max_rel={max_rel:.5}"
        );
        assert!(
            cos > 0.9999 && max_rel < 2e-2,
            "conv2d_nhwc kh={kh} c_in={c_in} c_out={c_out} bias={with_bias} skip={with_skip} cos={cos} max_err={max_err} max_rel={max_rel}"
        );
    }

    // Test fused NHWC GroupNorm (both vec c=256/512 and scalar c=128) with/without SiLU.
    for &(c, apply_silu) in &[(128usize, false), (128, true), (256, true), (512, false)] {
        let (b, h, w, groups) = (1usize, 17usize, 19usize, 32usize);
        let eps = 1e-6f32;
        let x_nchw = Tensor::randn(0.0f32, 0.5, (b, c, h, w), &dev)?.to_dtype(DType::BF16)?;
        let weight = Tensor::randn(1.0f32, 0.2, (c,), &dev)?.to_dtype(DType::BF16)?;
        let bias = Tensor::randn(0.0f32, 0.1, (c,), &dev)?.to_dtype(DType::BF16)?;

        let xg = x_nchw
            .to_dtype(DType::F32)?
            .reshape((b, groups, c / groups, h, w))?
            .reshape((b, groups, (c / groups) * h * w))?;
        let mean = xg.mean_keepdim(2)?;
        let var = xg.broadcast_sub(&mean)?.sqr()?.mean_keepdim(2)?;
        let norm = xg
            .broadcast_sub(&mean)?
            .broadcast_div(&(var + eps as f64)?.sqrt()?)?
            .reshape((b, c, h, w))?;
        let mut ref_t = norm
            .broadcast_mul(&weight.to_dtype(DType::F32)?.reshape((1, c, 1, 1))?)?
            .broadcast_add(&bias.to_dtype(DType::F32)?.reshape((1, c, 1, 1))?)?;
        if apply_silu {
            ref_t = ref_t.silu()?;
        }
        let ref_v = ref_t
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .permute([0, 2, 3, 1])?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let x_nhwc = x_nchw.permute([0, 2, 3, 1])?.contiguous()?;
        let got_v = fused_nhwc_groupnorm_bf16(&x_nhwc, &weight, &bias, groups, eps, apply_silu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got_v, &ref_v);
        let max_err = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("fused_nhwc_groupnorm c={c} silu={apply_silu}: cos={cos:.6} max_err={max_err:.5}");
        assert!(
            cos > 0.9999 && max_err < 2e-2,
            "fused_nhwc_groupnorm c={c} silu={apply_silu} cos={cos} max_err={max_err}"
        );
    }
    Ok(())
}
