use anyhow::Result;

#[cfg(feature = "cuda")]
fn run() -> Result<()> {
    use std::path::PathBuf;
    use std::time::Instant;

    use anima_core::NoiseSchedule;
    use anima_models::anima::dit::native_dit::NativeAnimaDiT;
    use anima_models::anima::{AnimaTokenizer, encode_anima_prompt};
    use anima_models::common::native::{
        NativeQwen3TextEncoder, default_cuda_device, native_seeded_latent,
    };
    use anima_models::common::{
        CalibrationDataset, FlowMatchingSchedule, Qwen3OutputMode, Qwen3PromptProfile,
    };
    use anima_tensor::DType;

    let parse_arg = |args: &[String], flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let args: Vec<String> = std::env::args().collect();
    let models_dir = parse_arg(&args, "--models-dir")
        .map(PathBuf::from)
        .unwrap_or_else(anima_weights::default_models_dir);
    let dit_name = parse_arg(&args, "--dit")
        .unwrap_or_else(|| "miaomiaoRealskin_anima13.safetensors".to_string());
    let te_name =
        parse_arg(&args, "--te").unwrap_or_else(|| "qwen_3_06b_base.safetensors".to_string());
    let output = PathBuf::from(
        parse_arg(&args, "--output").unwrap_or_else(|| "anima_calib.safetensors".to_string()),
    );
    let width: usize = parse_arg(&args, "--width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let height: usize = parse_arg(&args, "--height")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let steps: usize = parse_arg(&args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let seed: u64 = parse_arg(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1234);
    let shift: f32 = parse_arg(&args, "--shift")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);

    let t0 = Instant::now();
    let device = default_cuda_device()?;
    let tok_dir = AnimaTokenizer::resolve_dir(Some(&models_dir));
    let te_path = models_dir.join("text_encoders").join(&te_name);
    let dit_path = models_dir.join("diffusion_models").join(&dit_name);

    let tokenizer = AnimaTokenizer::from_dir(&tok_dir)?;
    let te = NativeQwen3TextEncoder::load(
        &te_path,
        &tok_dir,
        Qwen3OutputMode::LastHiddenNormed,
        Qwen3PromptProfile::Qwen3VLInstruct,
        &device,
        DType::BF16,
    )?;
    let cond = encode_anima_prompt(
        &te,
        &tokenizer,
        "photograph of a sunlit forest trail in autumn, golden leaves, volumetric light",
        &device,
    )?;
    drop(te);
    anima_models::release_gpu_scratch();

    let dit = NativeAnimaDiT::load(&dit_path, &device, DType::BF16, None)?;
    let ctx = dit.prepare_conditioning(&cond, &device)?;
    let sigmas = FlowMatchingSchedule::new(1.0, shift).timesteps(steps);
    let mut ds = CalibrationDataset::new();
    let x = native_seeded_latent(
        16,
        (height / 8).max(1),
        (width / 8).max(1),
        seed,
        &device,
        DType::BF16,
    )?
    .unsqueeze(2)?;
    for &sigma in sigmas.iter().take(steps) {
        let out = dit.forward_video(&x, &[sigma], &ctx, None)?;
        ds.record("net.final_layer.linear", &out.to_dtype(DType::F32)?)?;
    }
    ds.save_safetensors(&output)?;
    println!(
        "saved calibration dataset {} ({} layers) in {:.2}s",
        output.display(),
        ds.layers.len(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn main() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        run()
    }
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::bail!("calibrate_quant requires --features cuda")
    }
}
