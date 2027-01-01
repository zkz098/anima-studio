use super::*;
use crate::common::quant::calibrate::{CalibrationDataset, LayerCalibration};
use crate::common::quant::gptq::quantize_nvfp4_f32_calibrated;
use crate::common::quant::quantize_ops::{
    ScaleCalibration, compute_weight_quant_metrics, eval_mxfp8_metrics, eval_nvfp4_metrics,
    quantize_mxfp8_f32, quantize_nvfp4_f32, quantize_nvfp4_f32_with_calibration,
};
use crate::common::quant::svdquant::decompose_svd_alternating_nvfp4;
use crate::common::quant::{
    LinearLayer, dequantize_mxfp8, dequantize_nvfp4, load_native_blackwell_weights_ex,
    load_safetensors_with_quant_and_lora,
};
use candle_core::{DType, Device, Tensor};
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
    let deq = dequantize_mxfp8(
        &q.weight,
        &q.scale_blocked,
        rows,
        cols,
        true,
        &Device::Cpu,
        DType::F32,
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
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
    let deq = dequantize_nvfp4(
        &q.weight,
        &q.scale_blocked,
        q.scale_2,
        rows,
        cols,
        true,
        &Device::Cpu,
        DType::F32,
    )?
    .flatten_all()?
    .to_vec1::<f32>()?;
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
    let (_dense_gpu, dense_cpu, qstore) =
        load_native_blackwell_weights_ex(&out_mxfp8, &Device::Cpu, DType::BF16, None)?;
    assert!(dense_cpu.contains_key("net.x_embedder.proj.1.weight"));
    assert!(dense_cpu.contains_key("net.final_layer.linear.weight"));
    assert!(matches!(
        qstore.layers.get("net.blocks.0.mlp.layer1"),
        Some(LinearLayer::Mxfp8 { .. })
    ));
    let info = anima_weights::inspect_safetensors(&out_mxfp8, "diffusion_models")?;
    assert!(info.anima_meta.as_ref().is_some_and(|a| a.is_quantized));
    let deq_map =
        load_safetensors_with_quant_and_lora(&out_mxfp8, "net.", &[], &Device::Cpu, DType::F32)?;
    assert!(deq_map.contains_key("net.blocks.0.mlp.layer1.weight"));

    let rep_nvfp4 =
        quantize_safetensors_file(&src, &out_nvfp4, &QuantizeConfig::new(QuantFormat::Nvfp4))?;
    assert_eq!(rep_nvfp4.quantized_layers, 2);
    assert_eq!(rep_nvfp4.nvfp4_layers, 2);
    let (_dg4, _dc4, qstore4) =
        load_native_blackwell_weights_ex(&out_nvfp4, &Device::Cpu, DType::BF16, None)?;
    assert!(matches!(
        qstore4.layers.get("net.blocks.0.mlp.layer1"),
        Some(LinearLayer::Nvfp4 { .. })
    ));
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
    // Triggers fallback from NVFP4 -> MXFP8 on block 1's output_proj / mlp.layer1 if below threshold.
    cfg.min_sqnr_db = Some(20.0);

    let rep = quantize_safetensors_file(&src, &out, &cfg)?;
    assert!(
        rep.mxfp8_layers >= 3,
        "expected edge + pattern + fallback MXFP8 layers"
    );
    let (_dg, dc, qs) = load_native_blackwell_weights_ex(&out, &Device::Cpu, DType::BF16, None)?;
    assert!(dc.contains_key("net.final_layer.linear.weight"));
    assert!(matches!(
        qs.layers.get("net.blocks.0.mlp.layer1"),
        Some(LinearLayer::Mxfp8 { .. })
    ));
    assert!(matches!(
        qs.layers.get("net.blocks.1.adaln_modulation_mlp.1"),
        Some(LinearLayer::Mxfp8 { .. })
    ));
    assert!(matches!(
        qs.layers.get("net.blocks.2.mlp.layer1"),
        Some(LinearLayer::Mxfp8 { .. })
    ));

    // With threshold disabled, block 1 mlp.layer1 stays NVFP4 while edge & adaln stay MXFP8.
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
    let x = Tensor::randn(0.0f32, 1.0, (24, 128), &Device::Cpu)?;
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
    // Anisotropic, correlated activation matrix: channels 0..8 have 10x larger amplitude
    // and strong correlation with channels 8..16 inside each 128-wide tile.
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
    let x_t = Tensor::from_vec(x_data, (n_tok, cols), &Device::Cpu)?;
    let cal = LayerCalibration::from_tensor(&x_t)?;

    let w_data = make_normal_like(rows, cols, 271);
    let w_t = Tensor::from_vec(w_data.clone(), (rows, cols), &Device::Cpu)?;
    let y_ref = x_t.matmul(&w_t.transpose(0, 1)?)?;

    let out_mse = |mode: ScaleCalibration, c_opt: Option<&LayerCalibration>| -> Result<f32> {
        let q = quantize_nvfp4_f32_calibrated(&w_data, rows, cols, mode, c_opt)?;
        let deq = dequantize_nvfp4(
            &q.weight,
            &q.scale_blocked,
            q.scale_2,
            rows,
            cols,
            true,
            &Device::Cpu,
            DType::F32,
        )?;
        let y_hat = x_t.matmul(&deq.transpose(0, 1)?)?;
        let mse = (&y_ref - &y_hat)?.sqr()?.mean_all()?.to_scalar::<f32>()?;
        Ok(mse)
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
fn svdquant_nvfp4_improves_sqnr_and_loads_as_bypass() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("anima_svd_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let src = tmp.join("svd_src.safetensors");
    let out_plain = tmp.join("svd_plain.safetensors");
    let out_svd = tmp.join("svd_r16.safetensors");

    let (rows, cols, true_rank) = (128usize, 128usize, 8usize);
    let mut w_data = make_normal_like(rows, cols, 55);
    // Add strong rank-8 outlier structure that NVFP4 alone struggles with.
    let u = Tensor::from_vec(
        make_normal_like(rows, true_rank, 11),
        (rows, true_rank),
        &Device::Cpu,
    )?;
    let v = Tensor::from_vec(
        make_normal_like(true_rank, cols, 22),
        (true_rank, cols),
        &Device::Cpu,
    )?;
    let lr = (u.matmul(&v)? * 40.0)?.flatten_all()?.to_vec1::<f32>()?;
    for (dst, s) in w_data.iter_mut().zip(lr.iter()) {
        *dst += *s;
    }

    let mut tensors: BTreeMap<String, OutputTensor<'_>> = BTreeMap::new();
    tensors.insert(
        "net.blocks.0.mlp.layer1.weight".to_string(),
        OutputTensor::owned(StDtype::BF16, vec![rows, cols], f32_to_bf16_bytes(&w_data)),
    );
    safetensors::tensor::serialize_to_file(tensors, None, &src)?;

    let mut cfg_plain = QuantizeConfig::new(QuantFormat::Nvfp4);
    cfg_plain.scale_calibration = ScaleCalibration::MseSearch;
    let rep_plain = quantize_safetensors_file(&src, &out_plain, &cfg_plain)?;

    let mut cfg_svd = cfg_plain.clone();
    cfg_svd.svd_rank = 16;
    let rep_svd = quantize_safetensors_file(&src, &out_svd, &cfg_svd)?;
    assert!(
        rep_svd.mean_sqnr_db >= rep_plain.mean_sqnr_db + 2.0,
        "expected SVDQuant r16 to beat plain NVFP4 by >=2.0 dB (plain={:.2}, svd={:.2})",
        rep_plain.mean_sqnr_db,
        rep_svd.mean_sqnr_db
    );

    let (_dg, _dc, qs) =
        load_native_blackwell_weights_ex(&out_svd, &Device::Cpu, DType::BF16, None)?;
    let layer = qs
        .layers
        .get("net.blocks.0.mlp.layer1")
        .expect("missing quantized layer");
    assert!(
        matches!(
            layer,
            LinearLayer::Bypass { base, .. } if matches!(base.as_ref(), LinearLayer::Nvfp4 { .. })
        ),
        "expected LinearLayer::Bypass wrapping LinearLayer::Nvfp4"
    );

    let deq_map =
        load_safetensors_with_quant_and_lora(&out_svd, "net.", &[], &Device::Cpu, DType::F32)?;
    let w_hat = deq_map["net.blocks.0.mlp.layer1.weight"]
        .flatten_all()?
        .to_vec1::<f32>()?;
    let (sqnr_deq, _, _) = compute_weight_quant_metrics(&w_data, &w_hat);
    assert!(
        (sqnr_deq - rep_svd.mean_sqnr_db).abs() < 0.25,
        "dequantized SQNR {sqnr_deq:.2} dB should match report {:.2} dB",
        rep_svd.mean_sqnr_db
    );

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn alternating_svdquant_improves_over_single_shot() -> Result<()> {
    let (rows, cols) = (128usize, 128usize);
    let mut w_data = make_normal_like(rows, cols, 123);
    for group in w_data.as_chunks_mut::<16>().0 {
        group[0] *= 3.5;
    }
    let u = Tensor::from_vec(make_normal_like(rows, 16, 31), (rows, 16), &Device::Cpu)?;
    let v = Tensor::from_vec(make_normal_like(16, cols, 47), (16, cols), &Device::Cpu)?;
    let lr = (u.matmul(&v)? * 18.0)?.flatten_all()?.to_vec1::<f32>()?;
    for (dst, s) in w_data.iter_mut().zip(lr.iter()) {
        *dst += *s;
    }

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
        m3.0 > m1.0,
        "expected alternating SVDQuant (iters=3) to beat single-shot (iters=1): i1={:.3} dB, i3={:.3} dB",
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

#[cfg(feature = "cuda")]
#[test]
fn gpu_quantize_matches_cpu_across_all_modes() -> Result<()> {
    use crate::common::quant::gptq::quantize_mxfp8_f32_calibrated;
    use crate::common::quant::quantize_gpu::{quantize_mxfp8_f32_gpu, quantize_nvfp4_f32_gpu};

    if !anima_cuda_ops::cuda_available() {
        return Ok(());
    }
    let dev = Device::new_cuda(0)?;
    let (rows, cols) = (130usize, 256usize);
    let weights = make_normal_like(rows, cols, 2027);

    // Build realistic anisotropic calibration stats with >= 4 * 128 samples so GPTQ activates.
    let n_samples = 640usize;
    let x_data = make_normal_like(n_samples, cols, 9001);
    let x_t = Tensor::from_vec(x_data, (n_samples, cols), &Device::Cpu)?;
    let calib = LayerCalibration::from_tensor(&x_t)?;

    for cal in [
        ScaleCalibration::Amax,
        ScaleCalibration::MseSearch,
        ScaleCalibration::AwqMse,
        ScaleCalibration::Gptq,
    ] {
        let cal_ref = if matches!(cal, ScaleCalibration::AwqMse | ScaleCalibration::Gptq) {
            Some(&calib)
        } else {
            None
        };

        // MXFP8 parity
        let q_cpu = quantize_mxfp8_f32_calibrated(&weights, rows, cols, cal, cal_ref)?;
        let m_cpu = eval_mxfp8_metrics(&weights, &q_cpu);
        let (q_gpu, m_gpu) = quantize_mxfp8_f32_gpu(&weights, rows, cols, cal, cal_ref, &dev)?;
        let m_gpu_check = eval_mxfp8_metrics(&weights, &q_gpu);
        assert!(
            (m_cpu.0 - m_gpu.0).abs() < 0.05 && (m_gpu.0 - m_gpu_check.0).abs() < 1e-3,
            "MXFP8 {cal:?} parity mismatch: cpu={m_cpu:?}, gpu={m_gpu:?}, gpu_check={m_gpu_check:?}"
        );

        // NVFP4 parity
        let q_cpu = quantize_nvfp4_f32_calibrated(&weights, rows, cols, cal, cal_ref)?;
        let m_cpu = eval_nvfp4_metrics(&weights, &q_cpu);
        let (q_gpu, m_gpu) = quantize_nvfp4_f32_gpu(&weights, rows, cols, cal, cal_ref, &dev)?;
        let m_gpu_check = eval_nvfp4_metrics(&weights, &q_gpu);
        assert!(
            (m_cpu.0 - m_gpu.0).abs() < 0.05 && (m_gpu.0 - m_gpu_check.0).abs() < 1e-3,
            "NVFP4 {cal:?} parity mismatch: cpu={m_cpu:?}, gpu={m_gpu:?}, gpu_check={m_gpu_check:?}"
        );
    }

    // SVDQuant alternating NVFP4 GPU vs CPU parity (MseSearch + Gptq)
    for (cal, cal_ref) in [
        (ScaleCalibration::MseSearch, None),
        (ScaleCalibration::Gptq, Some(&calib)),
    ] {
        let (_, _, m_cpu) = decompose_svd_alternating_nvfp4(
            &weights,
            rows,
            cols,
            16,
            3,
            cal,
            cal_ref,
            &Device::Cpu,
        )?;
        let (_, _, m_gpu) =
            decompose_svd_alternating_nvfp4(&weights, rows, cols, 16, 3, cal, cal_ref, &dev)?;
        assert!(
            (m_cpu.0 - m_gpu.0).abs() < 0.15,
            "SVDQuant {cal:?} parity mismatch: cpu={m_cpu:?}, gpu={m_gpu:?}"
        );
    }

    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "manual CPU vs GPU quantization benchmark"]
fn bench_quantize_cpu_vs_gpu() -> Result<()> {
    use std::time::Instant;

    use crate::common::quant::gptq::quantize_mxfp8_f32_calibrated;
    use crate::common::quant::quantize_gpu::{quantize_mxfp8_f32_gpu, quantize_nvfp4_f32_gpu};

    let dev = Device::new_cuda(0)?;
    let (rows, cols) = (8192usize, 2048usize);
    let weights = make_normal_like(rows, cols, 2027);
    let x_data = make_normal_like(512, cols, 9001);
    let x_t = Tensor::from_vec(x_data, (512, cols), &dev)?;
    let calib = LayerCalibration::from_tensor(&x_t)?;

    // Warmup GPU
    let _ = quantize_nvfp4_f32_gpu(
        &weights,
        rows,
        cols,
        ScaleCalibration::MseSearch,
        None,
        &dev,
    )?;

    let cases: &[(&str, bool, ScaleCalibration, bool)] = &[
        (
            "MXFP8 MseSearch (8192x2048)",
            true,
            ScaleCalibration::MseSearch,
            false,
        ),
        (
            "NVFP4 MseSearch (8192x2048)",
            false,
            ScaleCalibration::MseSearch,
            false,
        ),
        (
            "MXFP8 AwqMse    (8192x2048)",
            true,
            ScaleCalibration::AwqMse,
            true,
        ),
        (
            "NVFP4 AwqMse    (8192x2048)",
            false,
            ScaleCalibration::AwqMse,
            true,
        ),
        (
            "MXFP8 GPTQ      (8192x2048)",
            true,
            ScaleCalibration::Gptq,
            true,
        ),
        (
            "NVFP4 GPTQ      (8192x2048)",
            false,
            ScaleCalibration::Gptq,
            true,
        ),
    ];

    println!(
        "\n{:<30} | {:>10} | {:>10} | {:>8} | {:>10} | {:>10}",
        "Case", "CPU (ms)", "GPU (ms)", "Speedup", "CPU SQNR", "GPU SQNR"
    );
    println!("{}", "-".repeat(92));
    for &(label, is_mxfp8, cal, use_calib) in cases {
        let cal_ref = use_calib.then_some(&calib);
        let t0 = Instant::now();
        let cpu_sqnr = if is_mxfp8 {
            let q = quantize_mxfp8_f32_calibrated(&weights, rows, cols, cal, cal_ref)?;
            eval_mxfp8_metrics(&weights, &q).0
        } else {
            let q = quantize_nvfp4_f32_calibrated(&weights, rows, cols, cal, cal_ref)?;
            eval_nvfp4_metrics(&weights, &q).0
        };
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let gpu_sqnr = if is_mxfp8 {
            quantize_mxfp8_f32_gpu(&weights, rows, cols, cal, cal_ref, &dev)?
                .1
                .0
        } else {
            quantize_nvfp4_f32_gpu(&weights, rows, cols, cal, cal_ref, &dev)?
                .1
                .0
        };
        let gpu_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "{:<30} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>10.2} | {:>10.2}",
            label,
            cpu_ms,
            gpu_ms,
            cpu_ms / gpu_ms,
            cpu_sqnr,
            gpu_sqnr
        );
    }

    // SVDQuant + GPTQ (2048x2048, rank=64, iters=3)
    let (sr, sc) = (2048usize, 2048usize);
    let sw = make_normal_like(sr, sc, 777);
    let t0 = Instant::now();
    let (_, _, m_cpu) = decompose_svd_alternating_nvfp4(
        &sw,
        sr,
        sc,
        64,
        3,
        ScaleCalibration::Gptq,
        Some(&calib),
        &Device::Cpu,
    )?;
    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let (_, _, m_gpu) = decompose_svd_alternating_nvfp4(
        &sw,
        sr,
        sc,
        64,
        3,
        ScaleCalibration::Gptq,
        Some(&calib),
        &dev,
    )?;
    let gpu_ms = t1.elapsed().as_secs_f64() * 1e3;
    println!(
        "{:<30} | {:>10.2} | {:>10.2} | {:>7.2}x | {:>10.2} | {:>10.2}",
        "SVD64+GPTQ      (2048x2048)",
        cpu_ms,
        gpu_ms,
        cpu_ms / gpu_ms,
        m_cpu.0,
        m_gpu.0
    );
    Ok(())
}
