use anyhow::Result;

#[cfg(feature = "cuda")]
fn run() -> Result<()> {
    use std::path::PathBuf;
    use std::time::Instant;

    use anima_core::native::NativeAutoEncoder;
    use anima_models::anima::AnimaTokenizer;
    use anima_models::anima::dit::native_dit::NativeAnimaDiT;
    use anima_models::anima::vae::NativeWan21VaeDecoder;
    use anima_models::common::native::{
        NativeQwen3TextEncoder, NativeSamplerKind, NativeSamplerOptions, default_cuda_device,
        native_cfg_blend, native_integrate_flow_matching, prepare_native_flow_init,
    };
    use anima_models::common::{
        Qwen3OutputMode, Qwen3PromptProfile, SchedulerKind, Wan21LatentFormat,
    };
    use anima_tensor::DType;
    use image::RgbImage;

    let parse_arg = |args: &[String], flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let args: Vec<String> = std::env::args().collect();
    let models_dir = parse_arg(&args, "--models-dir")
        .map(PathBuf::from)
        .unwrap_or_else(anima_weights::default_models_dir);
    let dit_arg = parse_arg(&args, "--dit")
        .unwrap_or_else(|| "miaomiaoRealskin_anima13.safetensors".to_string());
    let te_arg =
        parse_arg(&args, "--te").unwrap_or_else(|| "qwen_3_06b_base.safetensors".to_string());
    let vae_arg =
        parse_arg(&args, "--vae").unwrap_or_else(|| "qwen_image_vae.safetensors".to_string());
    let prompt = parse_arg(&args, "--prompt").unwrap_or_else(|| {
        "masterpiece, best quality, 1girl, (silver hair:1.2), blue eyes, soft lighting, anime illustration".to_string()
    });
    let neg = parse_arg(&args, "--neg")
        .unwrap_or_else(|| "lowres, bad anatomy, blurry, text, watermark".to_string());
    let width: usize = parse_arg(&args, "--width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let height: usize = parse_arg(&args, "--height")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let steps: usize = parse_arg(&args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(14);
    let cfg: f32 = parse_arg(&args, "--cfg")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4.5);
    let shift: f32 = parse_arg(&args, "--shift")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);
    let seed: u64 = parse_arg(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let sampler_str = parse_arg(&args, "--sampler").unwrap_or_else(|| "dpmpp_2m".to_string());
    let sampler = match sampler_str.to_ascii_lowercase().as_str() {
        "euler" | "euler_a" | "euler_ancestral" => NativeSamplerKind::Euler,
        "heun" => NativeSamplerKind::Heun,
        _ => NativeSamplerKind::DpmPlusPlus2M,
    };
    let out_path = PathBuf::from(
        parse_arg(&args, "--out")
            .or_else(|| parse_arg(&args, "--output"))
            .unwrap_or_else(|| "output_anima.png".to_string()),
    );

    let resolve = |subdir: &str, name: &str| {
        let p = PathBuf::from(name);
        if p.exists() {
            p
        } else {
            models_dir.join(subdir).join(name)
        }
    };
    let dit_path = resolve("diffusion_models", &dit_arg);
    let te_path = resolve("text_encoders", &te_arg);
    let vae_path = resolve("vae", &vae_arg);
    let tok_dir = AnimaTokenizer::resolve_dir(Some(&models_dir));

    let device = default_cuda_device()?;
    let t0 = Instant::now();
    let te = NativeQwen3TextEncoder::load(
        &te_path,
        &tok_dir,
        Qwen3OutputMode::LastHiddenNormed,
        Qwen3PromptProfile::Qwen3VLInstruct,
        &device,
        DType::BF16,
    )?;
    let pos_ctx = te.encode_text(&prompt, &device)?;
    let neg_ctx = te.encode_text(&neg, &device)?;
    drop(te);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let dit = NativeAnimaDiT::load(&dit_path, &device, DType::BF16, None)?;
    let opts = NativeSamplerOptions {
        width,
        height,
        steps,
        cfg,
        shift,
        seed,
        sampler,
        scheduler: SchedulerKind::Simple,
        ..Default::default()
    };
    let (sigmas, x_init, blend, _done) =
        prepare_native_flow_init(16, (height / 8).max(1), (width / 8).max(1), &opts, &device)?;
    let use_cfg = (cfg - 1.0).abs() > 1e-4;
    let latent = native_integrate_flow_matching(
        x_init,
        &sigmas,
        sampler,
        blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x5 = x_cur.to_dtype(DType::BF16)?.unsqueeze(2)?;
            let v_pos = dit
                .forward_video(&x5, &[sigma_val], &pos_ctx, None)?
                .squeeze(2)?;
            if use_cfg {
                let v_neg = dit
                    .forward_video(&x5, &[sigma_val], &neg_ctx, None)?
                    .squeeze(2)?;
                return native_cfg_blend(&v_pos, &v_neg, cfg);
            }
            Ok(v_pos.to_dtype(DType::F32)?)
        },
        |step, total, ips, _| {
            println!("step {step}/{total} ({ips:.2} it/s)");
            true
        },
    )?;
    drop(dit);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let latent_out = Wan21LatentFormat::default().process_out(&latent)?;
    let vae = NativeWan21VaeDecoder::load(&vae_path, &device, DType::BF16)?;
    let (w, h, rgb) = vae.decode_rgb_u8(&latent_out, None)?;
    let img = RgbImage::from_raw(w as u32, h as u32, rgb)
        .ok_or_else(|| anyhow::anyhow!("invalid RGB buffer size"))?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    img.save(&out_path)?;
    println!(
        "saved {} ({w}x{h}) in {:.2}s",
        out_path.display(),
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
        anyhow::bail!("generate_anima requires --features cuda")
    }
}
