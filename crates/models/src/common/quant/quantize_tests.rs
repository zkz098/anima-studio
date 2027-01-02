use super::*;
use crate::common::dequantize_mxfp8_f32;
use crate::common::quant::calibrate::{CalibrationDataset, LayerCalibration};
use crate::common::quant::dequant::dequantize_nvfp4_f32;
use crate::common::quant::gptq::quantize_nvfp4_f32_calibrated;
use crate::common::quant::quantize_ops::{
    ScaleCalibration, compute_weight_quant_metrics, eval_mxfp8_metrics, eval_nvfp4_metrics,
    quantize_mxfp8_f32, quantize_nvfp4_f32, quantize_nvfp4_f32_with_calibration,
};
use crate::common::quant::svdquant::decompose_svd_alternating_nvfp4;
use anima_tensor::{Device, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn make_normal_like(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..rows * cols)
        .map(|_| {
            let u1: f32 = rng.random_range(1e-6f32..1.0f32);
            let u2: f32 = rng.random_range(0.0f32..std::f32::consts::TAU);
            (-2.0 * u1.ln()).sqrt() * u2.cos() * 0.05
        })
        .collect()
}

fn matmul_cpu(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += av * b[p * n + j];
            }
        }
    }
    out
}

fn transpose_cpu(a: &[f32], m: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let rounding = 0x7FFFu32 + ((bits >> 16) & 1);
        bytes.extend_from_slice(&(((bits.wrapping_add(rounding)) >> 16) as u16).to_le_bytes());
    }
    bytes
}

#[test]
fn mxfp8_quantize_dequantize_roundtrip() -> Result<()> {
    let (rows, cols) = (130usize, 128usize);
    let orig = make_normal_like(rows, cols, 42);
    let q = quantize_mxfp8_f32(&orig, rows, cols)?;
    let deq = dequantize_mxfp8_f32(&q.weight, &q.scale_blocked, rows, cols, true)?;
    let (sqnr_a, rmse_a, max_a) = compute_weight_quant_metrics(&orig, &deq);
    let (sqnr_b, rmse_b, max_b) = eval_mxfp8_metrics(&orig, &q);
    assert!(sqnr_a > 25.0, "expected MXFP8 SQNR > 25 dB, got {sqnr_a}");
    assert!((sqnr_a - sqnr_b).abs() < 1e-4);
    assert!((rmse_a - rmse_b).abs() < 1e-6);
    assert!((max_a - max_b).abs() < 1e-6);
    Ok(())
}

#[test]
fn nvfp4_quantize_dequantize_roundtrip() -> Result<()> {
    let (rows, cols) = (130usize, 128usize);
    let orig = make_normal_like(rows, cols, 7);
    let q = quantize_nvfp4_f32(&orig, rows, cols)?;
    let deq = dequantize_nvfp4_f32(&q.weight, &q.scale_blocked, q.scale_2, rows, cols, true)?;
    let (sqnr_a, rmse_a, max_a) = compute_weight_quant_metrics(&orig, &deq);
    let (sqnr_b, rmse_b, max_b) = eval_nvfp4_metrics(&orig, &q);
    assert!(sqnr_a > 10.0, "expected NVFP4 SQNR > 10 dB, got {sqnr_a}");
    assert!((sqnr_a - sqnr_b).abs() < 1e-4);
    assert!((rmse_a - rmse_b).abs() < 1e-6);
    assert!((max_a - max_b).abs() < 1e-6);
    Ok(())
}

#[test]
fn mse_search_improves_nvfp4_sqnr_with_outliers() -> Result<()> {
    let (rows, cols) = (64usize, 128usize);
    let mut orig = make_normal_like(rows, cols, 99);
    for group in orig.as_chunks_mut::<16>().0 {
        group[0] = 0.22;
    }
    let q_amax = quantize_nvfp4_f32_with_calibration(&orig, rows, cols, ScaleCalibration::Amax)?;
    let q_mse =
        quantize_nvfp4_f32_with_calibration(&orig, rows, cols, ScaleCalibration::MseSearch)?;
    let (sqnr_amax, rmse_amax, _) = eval_nvfp4_metrics(&orig, &q_amax);
    let (sqnr_mse, rmse_mse, _) = eval_nvfp4_metrics(&orig, &q_mse);
    assert!(
        sqnr_mse > sqnr_amax && rmse_mse < rmse_amax,
        "expected MSE search to beat amax (amax={sqnr_amax:.2} dB / rmse={rmse_amax:.6}, mse={sqnr_mse:.2} dB / rmse={rmse_mse:.6})"
    );
    Ok(())
}

#[test]
fn quantize_safetensors_e2e_mxfp8_and_nvfp4() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("anima_quant_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let (src, out_mxfp8, out_nvfp4) = (
        tmp.join("mini_bf16.safetensors"),
        tmp.join("mini_mxfp8.safetensors"),
        tmp.join("mini_nvfp4.safetensors"),
    );
    let (out_skip, out_fb) = (
        tmp.join("mini_skip.safetensors"),
        tmp.join("mini_fb.safetensors"),
    );
    let mut tensors: BTreeMap<String, OutputTensor<'_>> = BTreeMap::new();
    for (k, r, c, seed) in [
        ("net.x_embedder.proj.1.weight", 32, 64, 1),
        ("net.blocks.0.mlp.layer1.weight", 128, 64, 2),
        ("net.blocks.0.adaln_modulation_mlp.1.weight", 64, 64, 3),
        ("net.final_layer.linear.weight", 32, 64, 4),
    ] {
        tensors.insert(
            k.to_string(),
            OutputTensor::owned(
                StDtype::BF16,
                vec![r, c],
                f32_to_bf16_bytes(&make_normal_like(r, c, seed)),
            ),
        );
    }
    let mut meta = HashMap::new();
    meta.insert("origin".to_string(), "unit-test".to_string());
    safetensors::tensor::serialize_to_file(tensors, Some(meta), &src)?;

    let rep_mxfp8 =
        quantize_safetensors_file(&src, &out_mxfp8, &QuantizeConfig::new(QuantFormat::Mxfp8))?;
    assert_eq!(rep_mxfp8.quantized_layers, 2);
    assert_eq!(rep_mxfp8.mxfp8_layers, 2);
    assert_eq!(rep_mxfp8.nvfp4_layers, 0);
    assert_eq!(rep_mxfp8.kept_dense_layers, 2);
    let info = anima_weights::inspect_safetensors(&out_mxfp8, "diffusion_models")?;
    assert!(info.anima_meta.as_ref().is_some_and(|a| a.is_quantized));

    let rep_nvfp4 =
        quantize_safetensors_file(&src, &out_nvfp4, &QuantizeConfig::new(QuantFormat::Nvfp4))?;
    assert_eq!(rep_nvfp4.quantized_layers, 2);
    assert_eq!(rep_nvfp4.nvfp4_layers, 2);
    assert!(rep_nvfp4.to_json_string().contains("\"format\": \"nvfp4\""));

    let mut cfg_skip = QuantizeConfig::new(QuantFormat::Nvfp4);
    cfg_skip.skip_adaln = true;
    assert_eq!(
        quantize_safetensors_file(&src, &out_skip, &cfg_skip)?.quantized_layers,
        1
    );

    let mut cfg_fb = QuantizeConfig::new(QuantFormat::Nvfp4);
    cfg_fb.min_sqnr_db = Some(99.0);
    let rep_fb = quantize_safetensors_file(&src, &out_fb, &cfg_fb)?;
    assert_eq!(rep_fb.quantized_layers, 0);
    assert!(rep_fb.layers.iter().any(|l| {
        matches!(
            l.status,
            LayerQuantStatus::KeptDense(KeepReason::BelowSqnrThreshold)
        )
    }));

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn nvfp4_three_tier_mixed_precision_routing() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("anima_mixed_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let src = tmp.join("mixed_src.safetensors");
    let out = tmp.join("mixed_out.safetensors");
    let mut tensors: BTreeMap<String, OutputTensor<'_>> = BTreeMap::new();
    for (k, r, c, seed) in [
        ("net.blocks.0.mlp.layer1.weight", 64, 64, 1),
        ("net.blocks.1.mlp.layer1.weight", 64, 64, 2),
        ("net.blocks.1.self_attn.output_proj.weight", 64, 64, 3),
        ("net.blocks.1.adaln_modulation_mlp.1.weight", 64, 64, 4),
        ("net.blocks.2.mlp.layer1.weight", 64, 64, 5),
        ("net.final_layer.linear.weight", 32, 64, 6),
    ] {
        tensors.insert(
            k.to_string(),
            OutputTensor::owned(
                StDtype::BF16,
                vec![r, c],
                f32_to_bf16_bytes(&make_normal_like(r, c, seed)),
            ),
        );
    }
    safetensors::tensor::serialize_to_file(tensors, None, &src)?;

    let mut cfg = QuantizeConfig::new(QuantFormat::Nvfp4);
    cfg.scale_calibration = ScaleCalibration::MseSearch;
    cfg.fallback_to_mxfp8 = true;
    cfg.mxfp8_patterns = vec!["adaln_modulation".to_string()];
    cfg.edge_blocks_mxfp8 = 1;
    cfg.min_sqnr_db = Some(20.0);

    let rep = quantize_safetensors_file(&src, &out, &cfg)?;
    assert!(
        rep.mxfp8_layers >= 3,
        "expected edge + pattern + fallback MXFP8 layers"
    );

    cfg.min_sqnr_db = None;
    let rep2 = quantize_safetensors_file(&src, &out, &cfg)?;
    assert_eq!(rep2.nvfp4_layers, 2);
    assert_eq!(rep2.mxfp8_layers, 3);
    assert_eq!(rep2.kept_dense_layers, 1);

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn calibration_dataset_safetensors_roundtrip() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("anima_calib_rt_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let path = tmp.join("calib.safetensors");
    let data = make_normal_like(24, 128, 17);
    let x = Tensor::from_slice(&data, (24, 128), &Device::Cpu)?;
    let mut ds = CalibrationDataset::new();
    ds.record_shared(
        &["blocks.0.self_attn.q_proj", "blocks.0.self_attn.k_proj"],
        &x,
    )?;
    ds.save_safetensors(&path)?;

    let loaded = CalibrationDataset::load_safetensors(&path)?;
    let orig = ds.lookup("net.blocks.0.self_attn.q_proj").expect("orig");
    let got = loaded.lookup("net.blocks.0.self_attn.k_proj").expect("got");
    assert_eq!(orig.in_features, got.in_features);
    assert_eq!(orig.tile_size, got.tile_size);
    assert_eq!(orig.n_samples, got.n_samples);
    for (a, b) in orig.diag_sum_sq.iter().zip(got.diag_sum_sq.iter()) {
        assert!((a - b).abs() < 1e-3);
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn gptq_and_awq_reduce_output_error_on_anisotropic_inputs() -> Result<()> {
    let (n_tok, rows, cols) = (512usize, 64usize, 128usize);
    let mut rng = StdRng::seed_from_u64(314);
    let mut x_data = vec![0.0f32; n_tok * cols];
    for t in 0..n_tok {
        let common: f32 = rng.random_range(-1.0f32..1.0f32);
        for c in 0..cols {
            let noise: f32 = rng.random_range(-0.3f32..0.3f32);
            let scale = if (c % 16) < 2 { 10.0 } else { 0.4 };
            x_data[t * cols + c] = if c < 32 {
                scale * (0.85 * common + 0.15 * noise)
            } else {
                scale * noise
            };
        }
    }
    let mut cal = LayerCalibration::new(cols);
    cal.accumulate_f32_slice(&x_data, n_tok, cols)?;

    let w_data = make_normal_like(rows, cols, 271);
    let wt = transpose_cpu(&w_data, rows, cols);
    let y_ref = matmul_cpu(&x_data, &wt, n_tok, cols, rows);

    let out_mse = |mode: ScaleCalibration, c_opt: Option<&LayerCalibration>| -> Result<f32> {
        let q = quantize_nvfp4_f32_calibrated(&w_data, rows, cols, mode, c_opt)?;
        let deq = dequantize_nvfp4_f32(&q.weight, &q.scale_blocked, q.scale_2, rows, cols, true)?;
        let dt = transpose_cpu(&deq, rows, cols);
        let y_hat = matmul_cpu(&x_data, &dt, n_tok, cols, rows);
        let mse: f64 = y_ref
            .iter()
            .zip(&y_hat)
            .map(|(a, b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum::<f64>()
            / y_ref.len() as f64;
        Ok(mse as f32)
    };

    let mse_amax = out_mse(ScaleCalibration::Amax, None)?;
    let mse_mse = out_mse(ScaleCalibration::MseSearch, None)?;
    let mse_awq = out_mse(ScaleCalibration::AwqMse, Some(&cal))?;
    let mse_gptq = out_mse(ScaleCalibration::Gptq, Some(&cal))?;
    assert!(
        mse_awq <= mse_mse && mse_awq < mse_amax,
        "expected AWQ <= MSE and < AMAX (amax={mse_amax:.5}, mse={mse_mse:.5}, awq={mse_awq:.5}, gptq={mse_gptq:.5})"
    );
    assert!(
        mse_gptq < mse_awq,
        "expected GPTQ < AWQ (awq={mse_awq:.5}, gptq={mse_gptq:.5})"
    );
    Ok(())
}

#[test]
fn svdquant_nvfp4_improves_sqnr_and_alternating_beats_single_shot() -> Result<()> {
    let (rows, cols) = (128usize, 128usize);
    let mut w_data = make_normal_like(rows, cols, 123);
    for group in w_data.as_chunks_mut::<16>().0 {
        group[0] *= 3.5;
    }
    let u = make_normal_like(rows, 16, 31);
    let v = make_normal_like(16, cols, 47);
    let lr = matmul_cpu(&u, &v, rows, 16, cols);
    for (dst, s) in w_data.iter_mut().zip(lr.iter()) {
        *dst += *s * 18.0;
    }

    let q_plain =
        quantize_nvfp4_f32_with_calibration(&w_data, rows, cols, ScaleCalibration::MseSearch)?;
    let m_plain = eval_nvfp4_metrics(&w_data, &q_plain);
    let (_, _, m1) = decompose_svd_alternating_nvfp4(
        &w_data,
        rows,
        cols,
        16,
        1,
        ScaleCalibration::MseSearch,
        None,
        &Device::Cpu,
    )?;
    let (_, _, m3) = decompose_svd_alternating_nvfp4(
        &w_data,
        rows,
        cols,
        16,
        3,
        ScaleCalibration::MseSearch,
        None,
        &Device::Cpu,
    )?;
    assert!(
        m1.0 >= m_plain.0 + 2.0,
        "expected SVDQuant r16 to beat plain NVFP4 by >=2.0 dB (plain={:.2}, svd={:.2})",
        m_plain.0,
        m1.0
    );
    assert!(
        m3.0 >= m1.0,
        "expected alternating SVDQuant (iters=3) >= single-shot (iters=1): i1={:.3} dB, i3={:.3} dB",
        m1.0,
        m3.0
    );
    Ok(())
}

#[test]
fn quantize_with_progress_reports_and_cancels() -> Result<()> {
    let tmp = std::env::temp_dir().join("anima_quant_progress_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let src = tmp.join("model.safetensors");
    let out_ok = tmp.join("out_ok.safetensors");
    let out_cancel = tmp.join("out_cancel.safetensors");

    let mut tensors: BTreeMap<String, OutputTensor<'_>> = BTreeMap::new();
    tensors.insert(
        "net.blocks.0.mlp.layer1.weight".to_string(),
        OutputTensor::owned(
            StDtype::BF16,
            vec![32, 64],
            f32_to_bf16_bytes(&make_normal_like(32, 64, 7)),
        ),
    );
    tensors.insert(
        "net.x_embedder.weight".to_string(),
        OutputTensor::owned(
            StDtype::BF16,
            vec![32, 64],
            f32_to_bf16_bytes(&make_normal_like(32, 64, 8)),
        ),
    );
    safetensors::tensor::serialize_to_file(tensors, None, &src)?;

    let cfg = QuantizeConfig::new(QuantFormat::Mxfp8);
    let mut updates = Vec::new();
    quantize_safetensors_file_with_progress(&src, &out_ok, &cfg, None, |p| {
        assert!(p.processed <= p.total);
        updates.push(p);
        true
    })?;
    assert!(!updates.is_empty());
    let last = updates.last().expect("expected progress updates");
    assert_eq!(last.processed, last.total);
    assert!(out_ok.exists());

    let err = quantize_safetensors_file_with_progress(&src, &out_cancel, &cfg, None, |_| false)
        .expect_err("expected cancellation error");
    assert!(
        err.to_string().contains("cancelled"),
        "unexpected error: {err}"
    );
    assert!(!out_cancel.exists());

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
