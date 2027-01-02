use anyhow::Result;

#[cfg(feature = "cuda")]
fn run() -> Result<()> {
    use std::path::PathBuf;
    use std::time::Instant;

    use anima_core::native::NativeAutoEncoder;
    use anima_models::common::native::{
        NativeQwen3TextEncoder, NativeSamplerKind, NativeSamplerOptions, default_cuda_device,
        native_cfg_blend, native_integrate_flow_matching, prepare_native_flow_init,
    };
    use anima_models::common::{Qwen3OutputMode, Qwen3PromptProfile, SchedulerKind};
    use anima_models::flux3::native_dit::NativeFlux3DiT;
    use anima_models::moss::NativeFlux2VaeDecoder;
    use anima_tensor::DType;
    use image::RgbImage;

    let args: Vec<String> = std::env::args().collect();
    let dit_path = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("flux3.safetensors"),
    );
    let te_path = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("qwen3_vl_4b.safetensors"),
    );
    let vae_path = PathBuf::from(
        args.get(3)
            .map(String::as_str)
            .unwrap_or("flux2-vae_small.safetensors"),
    );
    let tok_dir = PathBuf::from(args.get(4).map(String::as_str).unwrap_or("tokenizers"));
    let prompt = args
        .get(5)
        .map(String::as_str)
        .unwrap_or("a cinematic photo of a cat");
    let out_path = PathBuf::from(
        args.get(6)
            .map(String::as_str)
            .unwrap_or("output_flux3.png"),
    );

    let device = default_cuda_device()?;
    let t0 = Instant::now();
    let te = NativeQwen3TextEncoder::load(
        &te_path,
        &tok_dir,
        Qwen3OutputMode::MultiLayerConcat(vec![4, 8, 12, 16, 20, 24, 28, 32]),
        Qwen3PromptProfile::Flux3,
        &device,
        DType::BF16,
    )?;
    let pos_ctx = te.encode_text(prompt, &device)?;
    let neg_ctx = te.encode_text("", &device)?;
    drop(te);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let dit = NativeFlux3DiT::load(&dit_path, &device, DType::BF16, None)?;
    let channels = dit.config.in_channels;
    let is_flow_map = dit.config.flow_map;
    let width = 1024usize;
    let height = 1024usize;
    let opts = NativeSamplerOptions {
        width,
        height,
        steps: if is_flow_map { 8 } else { 28 },
        cfg: if is_flow_map { 1.0 } else { 4.0 },
        shift: 1.93586,
        seed: 42,
        sampler: NativeSamplerKind::Euler,
        scheduler: SchedulerKind::Simple,
        ..Default::default()
    };
    let find_next_sigma = |sigmas: &[f32], cur: f32| -> f32 {
        let mut best_i = 0usize;
        let mut best_d = f32::INFINITY;
        for (i, &s) in sigmas.iter().enumerate() {
            let d = (s - cur).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        sigmas[(best_i + 1).min(sigmas.len() - 1)]
    };
    let (sigmas, x_init, blend, _done) = prepare_native_flow_init(
        channels,
        (height / 16).max(1),
        (width / 16).max(1),
        &opts,
        &device,
    )?;
    let prep_pos = (!is_flow_map)
        .then(|| dit.preprocess_conds(&pos_ctx, &[], None))
        .transpose()?;
    let prep_neg = (!is_flow_map && (opts.cfg - 1.0).abs() > 1e-4)
        .then(|| dit.preprocess_conds(&neg_ctx, &[], None))
        .transpose()?;
    let sigmas_ref = sigmas.clone();
    let latent = native_integrate_flow_matching(
        x_init,
        &sigmas,
        opts.sampler,
        blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x_bf = x_cur.to_dtype(DType::BF16)?;
            let target_t = is_flow_map.then(|| [find_next_sigma(&sigmas_ref, sigma_val)]);
            let v_pos = dit.forward_flux3(
                &x_bf,
                &[sigma_val],
                target_t.as_ref().map(|a| a.as_slice()),
                &pos_ctx,
                &[],
                prep_pos.as_ref(),
            )?;
            if (opts.cfg - 1.0).abs() > 1e-4 {
                let v_neg = dit.forward_flux3(
                    &x_bf,
                    &[sigma_val],
                    target_t.as_ref().map(|a| a.as_slice()),
                    &neg_ctx,
                    &[],
                    prep_neg.as_ref(),
                )?;
                return native_cfg_blend(&v_pos, &v_neg, opts.cfg);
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
        anyhow::bail!("generate_flux3 requires --features cuda")
    }
}
