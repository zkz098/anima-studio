use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

use anima_models::anima::{
    AnimaDiT, AnimaTokenizer, FBCacheConfig, Qwen3TextEncoder, SamplerKind, SamplerOptions,
    TeaCacheConfig, Wan21VaeDecoder, sample_flow_matching,
};
use anima_models::common::{SchedulerKind, Wan21LatentFormat};
use anima_weights::LoraPatch;
use anyhow::Result;
use candle_core::{DType, Device};
use image::{Rgb, RgbImage};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_loras(args: &[String]) -> Vec<LoraPatch> {
    let mut out = Vec::new();
    for w in args.windows(2) {
        if w[0] == "--lora" {
            let mut parts = w[1].rsplitn(2, ':');
            let (strength, path) = match (parts.next(), parts.next()) {
                (Some(s), Some(p)) => match s.parse::<f32>() {
                    Ok(v) => (v, p),
                    Err(_) => (1.0, w[1].as_str()),
                },
                _ => (1.0, w[1].as_str()),
            };
            out.push(LoraPatch {
                path: PathBuf::from(path),
                strength_model: strength,
                strength_clip: strength,
                timestep_range: None,
            });
        }
    }
    out
}

fn save_image_tensor(img: &candle_core::Tensor, out_path: &PathBuf) -> Result<()> {
    let (_b, h, w, c) = img.dims4()?;
    anyhow::ensure!(c == 3, "expected 3 RGB channels, got {c}");
    let data = img.flatten_all()?.to_vec1::<f32>()?;
    let mut rgb = RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let r = (data[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (data[idx + 1].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (data[idx + 2].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
        }
    }
    rgb.save(out_path)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let models_dir = PathBuf::from(
        parse_arg(&args, "--models-dir")
            .unwrap_or_else(|| "/home/zkz098/ComfyUI/models".to_string()),
    );
    let dit_name = parse_arg(&args, "--dit")
        .unwrap_or_else(|| "miaomiaoRealskin_anima13.safetensors".to_string());
    let te_name =
        parse_arg(&args, "--te").unwrap_or_else(|| "qwen_3_06b_base.safetensors".to_string());
    let vae_name =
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
    let sampler = SamplerKind::from_str(&sampler_str)?;
    let scheduler_str = parse_arg(&args, "--scheduler").unwrap_or_else(|| "simple".to_string());
    let scheduler = SchedulerKind::from_str(&scheduler_str)?;
    let batched_cfg = !args.iter().any(|a| a == "--no-batch-cfg");
    let use_cuda_graph = !args.iter().any(|a| a == "--no-cuda-graph");
    let cfg_start_percent: f32 = parse_arg(&args, "--cfg-start")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let cfg_end_percent: f32 = parse_arg(&args, "--cfg-end")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let fbcache_threshold: f32 = parse_arg(&args, "--fbcache")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let fbcache_max_skip: usize = parse_arg(&args, "--fbcache-max-skip")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let vram_strategy = parse_arg(&args, "--vram-strategy")
        .unwrap_or_else(|| "normal".to_string())
        .to_ascii_lowercase();
    let lowvram_blocks: Option<usize> =
        parse_arg(&args, "--lowvram-blocks").and_then(|s| s.parse().ok());
    let fbcache = if fbcache_threshold > 0.0 {
        let mut c = FBCacheConfig::new(fbcache_threshold);
        c.max_consecutive_skips = fbcache_max_skip;
        Some(c)
    } else {
        None
    };
    let teacache_threshold: f32 = parse_arg(&args, "--teacache")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let teacache_max_skip: usize = parse_arg(&args, "--teacache-max-skip")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let teacache_linear = args.iter().any(|a| a == "--teacache-linear");
    let loras = parse_loras(&args);
    let out_path =
        PathBuf::from(parse_arg(&args, "--out").unwrap_or_else(|| "output_test.png".to_string()));

    #[cfg(feature = "cuda")]
    let (device, dtype) = (Device::new_cuda(0)?, DType::BF16);
    #[cfg(not(feature = "cuda"))]
    let (device, dtype) = (Device::Cpu, DType::F32);

    println!(
        "device={device:?} dtype={dtype:?} size={width}x{height} steps={steps} cfg={cfg} cfg_range=[{cfg_start_percent:.2},{cfg_end_percent:.2}) fbcache={fbcache_threshold:.3}(max_skip={fbcache_max_skip}) teacache={teacache_threshold:.3}(max_skip={teacache_max_skip},linear={teacache_linear}) vram={vram_strategy} lowvram_blocks={lowvram_blocks:?} seed={seed} sampler={sampler:?} batched_cfg={batched_cfg} cuda_graph={use_cuda_graph} loras={}",
        loras.len()
    );

    let total_t0 = Instant::now();
    #[cfg(feature = "cuda")]
    let _ = anima_cuda_ops::cuda_mempool_set_threshold(u64::MAX);

    // 1. Encode prompts with Qwen3-0.6B, then drop TE to free VRAM.
    let te_path = models_dir.join("text_encoders").join(&te_name);
    let tok_dir = AnimaTokenizer::default_comfy_dir();
    let t0 = Instant::now();
    println!("loading text encoder: {}", te_path.display());
    let te = Qwen3TextEncoder::from_safetensors(&te_path, &tok_dir, &device, dtype)?;
    let pos_cond = te.encode_prompt(&prompt)?;
    let neg_cond = te.encode_prompt(&neg)?;
    drop(te);
    #[cfg(feature = "cuda")]
    let _ = anima_cuda_ops::cuda_mempool_trim(0);
    println!(
        "text encoded in {:.2}s (pos={:?}, neg={:?})",
        t0.elapsed().as_secs_f32(),
        pos_cond.embeds.dims(),
        neg_cond.embeds.dims()
    );

    // 2. Sample latent with Anima DiT (Direct-to-CPU + parallel pinned upload when LowVram), then drop DiT.
    let dit_path = models_dir.join("diffusion_models").join(&dit_name);
    let t0 = Instant::now();
    println!("loading Anima DiT: {}", dit_path.display());
    let requested_keep: Option<usize> = if let Some(keep) = lowvram_blocks {
        Some(keep)
    } else if vram_strategy == "low" && device.is_cuda() {
        let (free, _total) = anima_cuda_ops::cuda_mem_info()?;
        let budget = free.saturating_sub(1536 * 1024 * 1024);
        let keep = AnimaDiT::estimate_lowvram_blocks(&dit_path, budget)?;
        println!(
            "LowVram auto budget (pre-load): free={} MiB, targeting {keep} GPU-resident blocks",
            free / (1024 * 1024)
        );
        Some(keep)
    } else {
        None
    };
    let dit =
        AnimaDiT::from_safetensors_with_options(&dit_path, &loras, &device, dtype, requested_keep)?;
    if dit.is_streaming_offload() {
        println!(
            "LowVram streaming enabled (Direct-to-CPU): {}/{} blocks GPU-resident",
            dit.resident_block_count(),
            dit.total_block_count()
        );
    }
    if let Ok((free, total)) = anima_cuda_ops::cuda_mem_info()
        && total > 0
    {
        println!(
            "VRAM after DiT load: used={} MiB / total={} MiB (free={} MiB)",
            (total - free) / (1024 * 1024),
            total / (1024 * 1024),
            free / (1024 * 1024)
        );
    }
    println!("Anima DiT loaded in {:.2}s", t0.elapsed().as_secs_f32());

    let teacache = if teacache_threshold > 0.0 {
        let mut c = if teacache_linear {
            TeaCacheConfig::identity(teacache_threshold)
        } else {
            TeaCacheConfig::for_num_blocks(teacache_threshold, dit.total_block_count())
        };
        c.max_consecutive_skips = teacache_max_skip;
        Some(c)
    } else {
        None
    };
    let opts = SamplerOptions {
        width,
        height,
        steps,
        cfg,
        shift,
        seed,
        sampler,
        scheduler,
        batched_cfg,
        use_cuda_graph,
        cfg_start_percent,
        cfg_end_percent,
        fbcache,
        teacache,
        ..Default::default()
    };
    let t0 = Instant::now();
    let latent = sample_flow_matching(
        &dit,
        &pos_cond,
        Some(&neg_cond),
        &opts,
        &device,
        dtype,
        |step, total, ips, _x| {
            println!("  step {step}/{total} ({ips:.2} it/s)");
            true
        },
    )?;
    #[cfg(feature = "cuda")]
    device.synchronize()?;
    drop(dit);
    #[cfg(feature = "cuda")]
    let _ = anima_cuda_ops::cuda_mempool_trim(0);
    println!("sampling completed in {:.2}s", t0.elapsed().as_secs_f32());

    // 3. Decode latent with Wan2.1 16ch VAE (GPU NCHW->U8 postprocess + separate timing).
    let vae_path = models_dir.join("vae").join(&vae_name);
    let t_vae_load = Instant::now();
    println!("loading Wan2.1 VAE: {}", vae_path.display());
    let vae = Wan21VaeDecoder::from_safetensors(&vae_path, &device, dtype)?;
    let vae_load_s = t_vae_load.elapsed().as_secs_f32();
    let t_vae_dec = Instant::now();
    let latent_fmt = Wan21LatentFormat::default();
    let latent_unscaled = latent_fmt.process_out(&latent)?;
    let vae_tiled = args.iter().any(|a| a == "--vae-tiled") || width > 1536 || height > 1536;
    let tiling = if vae_tiled {
        Some(anima_core::TilingConfig::default())
    } else {
        None
    };
    let (img_w, img_h, rgb_bytes) = vae.decode_to_rgb_u8(&latent_unscaled, tiling)?;
    #[cfg(feature = "cuda")]
    device.synchronize()?;
    let vae_dec_s = t_vae_dec.elapsed().as_secs_f32();
    let t_save = Instant::now();
    let rgb = RgbImage::from_raw(img_w as u32, img_h as u32, rgb_bytes)
        .ok_or_else(|| anyhow::anyhow!("invalid RGB u8 buffer size for {img_w}x{img_h}"))?;
    rgb.save(&out_path)?;
    let save_s = t_save.elapsed().as_secs_f32();
    let _ = save_image_tensor;
    println!(
        "VAE load={vae_load_s:.2}s decode={vae_dec_s:.2}s save={save_s:.2}s | saved {} (total {:.2}s)",
        out_path.display(),
        total_t0.elapsed().as_secs_f32()
    );
    Ok(())
}
