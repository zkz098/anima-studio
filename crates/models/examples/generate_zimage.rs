use anyhow::Result;

#[cfg(feature = "cuda")]
fn run() -> Result<()> {
    use std::path::PathBuf;
    use std::time::Instant;

    use anima_core::native::NativeAutoEncoder;
    use anima_models::common::native::{
        NativeFlux1VaeDecoder, NativeQwen3TextEncoder, NativeSamplerKind, NativeSamplerOptions,
        default_cuda_device, native_integrate_flow_matching, prepare_native_flow_init,
    };
    use anima_models::common::{Qwen3OutputMode, Qwen3PromptProfile, SchedulerKind};
    use anima_models::zimage::native_dit::NativeZImageDiT;
    use anima_tensor::DType;
    use image::RgbImage;

    let args: Vec<String> = std::env::args().collect();
    let dit_path = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("z_image_turbo_nvfp4.safetensors"),
    );
    let te_path = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("qwen3_4b.safetensors"),
    );
    let vae_path = PathBuf::from(args.get(3).map(String::as_str).unwrap_or("ae.safetensors"));
    let tok_dir = PathBuf::from(args.get(4).map(String::as_str).unwrap_or("tokenizers"));
    let prompt = args
        .get(5)
        .map(String::as_str)
        .unwrap_or("a cinematic photo of a cat");
    let out_path = PathBuf::from(
        args.get(6)
            .map(String::as_str)
            .unwrap_or("output_zimage.png"),
    );

    let device = default_cuda_device()?;
    let t0 = Instant::now();
    let te = NativeQwen3TextEncoder::load(
        &te_path,
        &tok_dir,
        Qwen3OutputMode::HiddenLayer(-2),
        Qwen3PromptProfile::ZImage { thinking: true },
        &device,
        DType::BF16,
    )?;
    let pos_ctx = te.encode_text(prompt, &device)?;
    drop(te);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let dit = NativeZImageDiT::load(&dit_path, &device, DType::BF16, None)?;
    let opts = NativeSamplerOptions {
        width: 1024,
        height: 1024,
        steps: 8,
        cfg: 1.0,
        shift: 3.0,
        seed: 42,
        sampler: NativeSamplerKind::Euler,
        scheduler: SchedulerKind::Simple,
        ..Default::default()
    };
    let (sigmas, x_init, blend, _done) = prepare_native_flow_init(16, 128, 128, &opts, &device)?;
    let pos_prep = dit.prepare_cap(&pos_ctx)?;
    let latent = native_integrate_flow_matching(
        x_init,
        &sigmas,
        opts.sampler,
        blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x_bf = x_cur.to_dtype(DType::BF16)?;
            Ok(dit
                .forward_zimage_prepared(&x_bf, &[sigma_val], &pos_prep)?
                .to_dtype(DType::F32)?)
        },
        |s, t, ips, _| {
            println!("step {s}/{t} ({ips:.2} it/s)");
            true
        },
    )?;
    drop(dit);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let vae = NativeFlux1VaeDecoder::load(&vae_path, &device, DType::BF16)?;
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
        anyhow::bail!("generate_zimage requires --features cuda")
    }
}
