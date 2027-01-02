use anyhow::Result;

#[cfg(feature = "cuda")]
fn run() -> Result<()> {
    use std::path::PathBuf;
    use std::time::Instant;

    use anima_core::native::NativeAutoEncoder;
    use anima_models::common::SchedulerKind;
    use anima_models::common::native::{
        NativeSamplerKind, NativeSamplerOptions, default_cuda_device, native_cfg_blend,
        native_integrate_flow_matching, prepare_native_flow_init,
    };
    use anima_models::moss::native_dit::NativeMossImageDiT;
    use anima_models::moss::{NativeFlux2VaeDecoder, NativeQwen35TextEncoder};
    use anima_tensor::{DType, Tensor};
    use image::RgbImage;

    let parse_arg = |args: &[String], flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let args: Vec<String> = std::env::args().collect();
    let dit_path = PathBuf::from(
        parse_arg(&args, "--dit").unwrap_or_else(|| "moss_image_dit.safetensors".to_string()),
    );
    let vae_path = PathBuf::from(
        parse_arg(&args, "--vae").unwrap_or_else(|| "flux2_vae.safetensors".to_string()),
    );
    let te_path = parse_arg(&args, "--te").map(PathBuf::from);
    let tok_dir = parse_arg(&args, "--tok-dir").map(PathBuf::from);
    let prompt = parse_arg(&args, "--prompt")
        .unwrap_or_else(|| "a cinematic photo of a cat in soft evening light".to_string());
    let neg = parse_arg(&args, "--neg").unwrap_or_default();
    let width: usize = parse_arg(&args, "--width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let height: usize = parse_arg(&args, "--height")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let steps: usize = parse_arg(&args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let cfg: f32 = parse_arg(&args, "--cfg")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.5);
    let shift: f32 = parse_arg(&args, "--shift")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);
    let seed: u64 = parse_arg(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let out_path = PathBuf::from(
        parse_arg(&args, "--output")
            .or_else(|| parse_arg(&args, "--out"))
            .unwrap_or_else(|| "output_moss.png".to_string()),
    );

    let device = default_cuda_device()?;
    let t0 = Instant::now();
    let dit = NativeMossImageDiT::load(&dit_path, &device, DType::BF16, None)?;
    let (pos_ctx, neg_ctx) = if let Some(ref tp) = te_path {
        let te = NativeQwen35TextEncoder::load(tp, tok_dir.as_deref(), &device, DType::BF16)?;
        let (_pids, p) = te.encode_prompt_with_ids(&prompt, &device)?;
        let (_nids, n) = te.encode_prompt_with_ids(&neg, &device)?;
        drop(te);
        anima_models::release_gpu_scratch();
        let _ = anima_models::cuda_mempool_trim(0);
        (p, n)
    } else {
        let z = Tensor::zeros((1, 8, dit.config.text_dim), DType::BF16, &device)?;
        (z.clone(), z)
    };

    let channels = dit.config.latent_channels;
    let opts = NativeSamplerOptions {
        width,
        height,
        steps,
        cfg,
        shift,
        seed,
        sampler: NativeSamplerKind::Euler,
        scheduler: SchedulerKind::Simple,
        ..Default::default()
    };
    let (sigmas, x_init, blend, _done) = prepare_native_flow_init(
        channels,
        (height / 16).max(1),
        (width / 16).max(1),
        &opts,
        &device,
    )?;
    let use_cfg = (cfg - 1.0).abs() > 1e-4;
    let latent = native_integrate_flow_matching(
        x_init,
        &sigmas,
        opts.sampler,
        blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x_bf = x_cur.to_dtype(DType::BF16)?;
            let v_pos = dit.forward_image(&x_bf, &[sigma_val], &pos_ctx, &[])?;
            if use_cfg {
                let v_neg = dit.forward_image(&x_bf, &[sigma_val], &neg_ctx, &[])?;
                return native_cfg_blend(&v_pos, &v_neg, cfg);
            }
            Ok(v_pos.to_dtype(DType::F32)?)
        },
        |s, t, ips, _| {
            println!("step {s}/{t} ({ips:.2} it/s)");
            true
        },
    )?;
    drop(dit);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let vae = NativeFlux2VaeDecoder::load(&vae_path, &device, DType::BF16)?;
    let (w, h, rgb) = vae.decode_rgb_u8(&latent, None)?;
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
        anyhow::bail!("generate_moss requires --features cuda")
    }
}
