use anyhow::Result;

#[cfg(feature = "cuda")]
mod cli {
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
    use anima_tensor::{DType, Device, Tensor};
    use anyhow::Result;
    use image::RgbImage;

    struct CliArgs {
        dit_path: PathBuf,
        te_path: PathBuf,
        vae_path: PathBuf,
        tok_dir: PathBuf,
        prompt: String,
        neg: String,
        width: usize,
        height: usize,
        steps: usize,
        cfg: f32,
        shift: f32,
        seed: u64,
        sampler: NativeSamplerKind,
        batched_cfg: bool,
        use_cuda_graph: bool,
        out_path: PathBuf,
    }

    fn parse_arg(args: &[String], flag: &str) -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    }

    fn resolve(models_dir: &std::path::Path, subdir: &str, name: &str) -> PathBuf {
        let p = PathBuf::from(name);
        if p.exists() {
            p
        } else {
            models_dir.join(subdir).join(name)
        }
    }

    fn parse_cli() -> CliArgs {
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
        let sampler_str = parse_arg(&args, "--sampler").unwrap_or_else(|| "dpmpp_2m".to_string());
        let sampler = match sampler_str.to_ascii_lowercase().as_str() {
            "euler" | "euler_a" | "euler_ancestral" => NativeSamplerKind::Euler,
            "heun" => NativeSamplerKind::Heun,
            _ => NativeSamplerKind::DpmPlusPlus2M,
        };
        CliArgs {
            dit_path: resolve(&models_dir, "diffusion_models", &dit_arg),
            te_path: resolve(&models_dir, "text_encoders", &te_arg),
            vae_path: resolve(&models_dir, "vae", &vae_arg),
            tok_dir: AnimaTokenizer::resolve_dir(Some(&models_dir)),
            prompt: parse_arg(&args, "--prompt").unwrap_or_else(|| {
                "masterpiece, best quality, 1girl, (silver hair:1.2), blue eyes, soft lighting, anime illustration"
                    .to_string()
            }),
            neg: parse_arg(&args, "--neg")
                .unwrap_or_else(|| "lowres, bad anatomy, blurry, text, watermark".to_string()),
            width: parse_arg(&args, "--width")
                .and_then(|s| s.parse().ok())
                .unwrap_or(512),
            height: parse_arg(&args, "--height")
                .and_then(|s| s.parse().ok())
                .unwrap_or(512),
            steps: parse_arg(&args, "--steps")
                .and_then(|s| s.parse().ok())
                .unwrap_or(14),
            cfg: parse_arg(&args, "--cfg")
                .and_then(|s| s.parse().ok())
                .unwrap_or(4.5),
            shift: parse_arg(&args, "--shift")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3.0),
            seed: parse_arg(&args, "--seed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(42),
            sampler,
            batched_cfg: !args.iter().any(|a| a == "--no-batch-cfg"),
            use_cuda_graph: !args.iter().any(|a| a == "--no-cuda-graph"),
            out_path: PathBuf::from(
                parse_arg(&args, "--out")
                    .or_else(|| parse_arg(&args, "--output"))
                    .unwrap_or_else(|| "output_anima.png".to_string()),
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_cfg_step(
        sampler: NativeSamplerKind,
        x: &Tensor,
        s_v: &Tensor,
        prev_x0: &mut Option<Tensor>,
        prev_h: &mut f64,
        cfg: f32,
        sigma: f32,
        sigma_next: f32,
        device: &Device,
    ) -> Result<()> {
        match sampler {
            NativeSamplerKind::Euler => {
                anima_cuda_ops::native::cfg_euler_step_f32(x, s_v, 2, cfg, sigma_next - sigma)?;
            }
            NativeSamplerKind::DpmPlusPlus2M => {
                let h = if sigma > 1e-6 && sigma_next > 1e-6 {
                    ((sigma as f64) / (sigma_next as f64)).ln()
                } else {
                    0.0
                };
                let ratio = if sigma > 1e-6 {
                    sigma_next / sigma
                } else {
                    0.0
                };
                let has_prev = prev_x0.is_some() && prev_h.abs() > 1e-9 && sigma_next > 1e-6;
                let corr_coeff = if has_prev {
                    (0.5 * (h / *prev_h)) as f32
                } else {
                    0.0
                };
                let prev_buf = match prev_x0 {
                    Some(buf) => buf,
                    None => prev_x0.insert(Tensor::zeros(x.shape().clone(), DType::F32, device)?),
                };
                anima_cuda_ops::native::cfg_dpmpp2m_step_f32(
                    x, s_v, prev_buf, has_prev, 2, cfg, sigma, ratio, corr_coeff,
                )?;
                *prev_h = h;
            }
            NativeSamplerKind::Heun => unreachable!(),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batched_cfg(
        dit: &NativeAnimaDiT,
        x_init: Tensor,
        sigmas: &[f32],
        pos_ctx: &Tensor,
        neg_ctx: &Tensor,
        lh: usize,
        lw: usize,
        cli: &CliArgs,
        device: &Device,
    ) -> Result<Tensor> {
        let ctx_b2 = Tensor::cat(&[pos_ctx, neg_ctx], 0)?;
        let cache = dit.prepare_run_cache(2, 1, lh, lw, None, Some(&ctx_b2), device)?;
        let cuda_ctx = device
            .cuda_context()
            .ok_or_else(|| anyhow::anyhow!("CUDA device required"))?;
        let x = x_init.contiguous()?.to_dtype(DType::F32)?;
        let mut prev_x0: Option<Tensor> = None;
        let mut prev_h = 0.0f64;

        let s_x5 = Tensor::zeros((2, 16, 1, lh, lw), DType::BF16, device)?;
        let s_t = Tensor::zeros((2, 1, dit.cfg.model_channels), DType::BF16, device)?;
        let s_v = Tensor::zeros((2, 16, 1, lh, lw), DType::BF16, device)?;

        let graph = if cli.use_cuda_graph {
            let warm = dit.forward_video_cached_t(&s_x5, &s_t, &ctx_b2, &cache)?;
            anima_cuda_ops::native::copy_tensor_inplace(&s_v, &warm)?;
            match anima_cuda_ops::native::capture_cuda_graph(cuda_ctx, || {
                let v_out = dit
                    .forward_video_cached_t(&s_x5, &s_t, &ctx_b2, &cache)
                    .map_err(|e| anima_tensor::Error::InvalidArg(e.to_string()))?;
                anima_cuda_ops::native::copy_tensor_inplace(&s_v, &v_out)?;
                Ok(())
            }) {
                Ok(g) => Some(g),
                Err(e) => {
                    eprintln!("warning: CUDA Graph capture failed, falling back to eager: {e}");
                    None
                }
            }
        } else {
            None
        };

        let total = sigmas.len().saturating_sub(1);
        for step_idx in 0..total {
            let st0 = Instant::now();
            let sigma = sigmas[step_idx];
            let sigma_next = sigmas[step_idx + 1];

            let x_bf = x.to_dtype(DType::BF16)?.unsqueeze(2)?;
            let x_b2 = Tensor::cat(&[&x_bf, &x_bf], 0)?;
            anima_cuda_ops::native::copy_tensor_inplace(&s_x5, &x_b2)?;
            let t_b2 = dit.encode_timesteps(&[sigma, sigma], device)?;
            anima_cuda_ops::native::copy_tensor_inplace(&s_t, &t_b2)?;

            if let Some(ref g) = graph {
                anima_cuda_ops::native::launch_cuda_graph(cuda_ctx, g)?;
            } else {
                let v_out = dit.forward_video_cached_t(&s_x5, &s_t, &ctx_b2, &cache)?;
                anima_cuda_ops::native::copy_tensor_inplace(&s_v, &v_out)?;
            }

            apply_cfg_step(
                cli.sampler,
                &x,
                &s_v,
                &mut prev_x0,
                &mut prev_h,
                cli.cfg,
                sigma,
                sigma_next,
                device,
            )?;
            let elapsed = st0.elapsed().as_secs_f32().max(1e-6);
            println!("step {}/{total} ({:.2} it/s)", step_idx + 1, 1.0 / elapsed);
        }
        cuda_ctx.sync_compute()?;
        Ok(x)
    }

    pub fn run() -> Result<()> {
        let cli = parse_cli();
        let device = default_cuda_device()?;
        let t0 = Instant::now();

        let tokenizer = AnimaTokenizer::from_dir(&cli.tok_dir)?;
        let (pos_qwen_ids, pos_t5_ids, pos_t5_w) = tokenizer.encode(&cli.prompt)?;
        let (neg_qwen_ids, neg_t5_ids, neg_t5_w) = tokenizer.encode(&cli.neg)?;

        let te = NativeQwen3TextEncoder::load(
            &cli.te_path,
            &cli.tok_dir,
            Qwen3OutputMode::LastHiddenNormed,
            Qwen3PromptProfile::Qwen3VLInstruct,
            &device,
            DType::BF16,
        )?;
        let pos_qwen = te.encode_token_ids(&pos_qwen_ids, &device)?;
        let neg_qwen = te.encode_token_ids(&neg_qwen_ids, &device)?;
        drop(te);
        anima_models::release_gpu_scratch();
        let _ = anima_models::cuda_mempool_trim(0);

        let dit = NativeAnimaDiT::load(&cli.dit_path, &device, DType::BF16, None)?;
        let pos_ctx = dit.preprocess_text_embeds(&pos_qwen, &pos_t5_ids, Some(&pos_t5_w))?;
        let neg_ctx = dit.preprocess_text_embeds(&neg_qwen, &neg_t5_ids, Some(&neg_t5_w))?;
        drop(pos_qwen);
        drop(neg_qwen);

        let lh = (cli.height / 8).max(1);
        let lw = (cli.width / 8).max(1);
        let opts = NativeSamplerOptions {
            width: cli.width,
            height: cli.height,
            steps: cli.steps,
            cfg: cli.cfg,
            shift: cli.shift,
            seed: cli.seed,
            sampler: cli.sampler,
            scheduler: SchedulerKind::Simple,
            ..Default::default()
        };
        let (sigmas, x_init, blend, _done) = prepare_native_flow_init(16, lh, lw, &opts, &device)?;
        let use_cfg = (cli.cfg - 1.0).abs() > 1e-4;
        let use_batched = use_cfg
            && cli.batched_cfg
            && blend.is_none()
            && matches!(
                cli.sampler,
                NativeSamplerKind::Euler | NativeSamplerKind::DpmPlusPlus2M
            );
        let t_samp = Instant::now();
        let latent = if use_batched {
            run_batched_cfg(
                &dit, x_init, &sigmas, &pos_ctx, &neg_ctx, lh, lw, &cli, &device,
            )?
        } else {
            let pos_cache = dit.prepare_run_cache(1, 1, lh, lw, None, Some(&pos_ctx), &device)?;
            let neg_cache = use_cfg
                .then(|| dit.prepare_run_cache(1, 1, lh, lw, None, Some(&neg_ctx), &device))
                .transpose()?;
            let out = native_integrate_flow_matching(
                x_init,
                &sigmas,
                cli.sampler,
                blend.as_ref(),
                |x_cur, sigma_val, _| {
                    let x5 = x_cur.to_dtype(DType::BF16)?.unsqueeze(2)?;
                    let v_pos = dit
                        .forward_video_cached(&x5, &[sigma_val], &pos_ctx, &pos_cache)?
                        .squeeze(2)?;
                    if use_cfg && let Some(ref nc) = neg_cache {
                        let v_neg = dit
                            .forward_video_cached(&x5, &[sigma_val], &neg_ctx, nc)?
                            .squeeze(2)?;
                        return native_cfg_blend(&v_pos, &v_neg, cli.cfg);
                    }
                    Ok(v_pos.to_dtype(DType::F32)?)
                },
                |step, total, ips, _| {
                    println!("step {step}/{total} ({ips:.2} it/s)");
                    true
                },
            )?;
            if let Some(cuda_ctx) = device.cuda_context() {
                cuda_ctx.sync_compute()?;
            }
            out
        };
        println!(
            "sampling done in {:.2}s (adapter={}, batched_cfg={}, cuda_graph={})",
            t_samp.elapsed().as_secs_f32(),
            dit.has_llm_adapter(),
            use_batched,
            use_batched && cli.use_cuda_graph,
        );
        drop(dit);
        anima_models::release_gpu_scratch();
        let _ = anima_models::cuda_mempool_trim(0);

        let latent_out = Wan21LatentFormat::default().process_out(&latent)?;
        let vae = NativeWan21VaeDecoder::load(&cli.vae_path, &device, DType::BF16)?;
        let (w, h, rgb) = vae.decode_rgb_u8(&latent_out, None)?;
        let img = RgbImage::from_raw(w as u32, h as u32, rgb)
            .ok_or_else(|| anyhow::anyhow!("invalid RGB buffer size"))?;
        if let Some(parent) = cli.out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        img.save(&cli.out_path)?;
        println!(
            "saved {} ({w}x{h}) in {:.2}s",
            cli.out_path.display(),
            t0.elapsed().as_secs_f32()
        );
        Ok(())
    }
}

fn main() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cli::run()
    }
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::bail!("generate_anima requires --features cuda")
    }
}
