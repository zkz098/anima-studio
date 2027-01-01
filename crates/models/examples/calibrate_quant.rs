use std::path::PathBuf;
use std::time::Instant;

use anima_models::anima::{AnimaDiT, AnimaTokenizer, Qwen3TextEncoder, seeded_gaussian_latent};
use anima_models::common::{CalibrationDataset, FlowMatchingSchedule, SchedulerKind};
use anyhow::Result;
use candle_core::{DType, Device, Tensor};

const DEFAULT_PROMPTS: &[&str] = &[
    "photograph of a sunlit forest trail in autumn, golden leaves, volumetric light, shallow depth of field, 35mm lens",
    "cyberpunk neon alley at night after rain, wet asphalt reflections, moody cyan and magenta lighting, highly detailed",
    "portrait of a young woman wearing a linen shirt by a window, natural soft morning light, realistic skin texture",
    "minimalist architectural interior, concrete and warm oak, large glass skylight casting crisp geometric shadows",
    "epic snow-capped mountain range at sunrise, alpenglow clouds, alpine lake mirror reflection, wide landscape",
    "anime style illustration of a knight standing on a cliff overlooking a floating castle, dynamic clouds, vibrant colors",
    "macro studio shot of a mechanical wristwatch dial, brushed steel, sapphire crystal reflections, crisp dark background",
    "cozy wooden cafe table with espresso cup, croissant, open sketchbook, warm tungsten bokeh lights, evening atmosphere",
];

const DEFAULT_NEG: &str = "lowres, bad anatomy, blurry, text, watermark, deformed";

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

struct CalibCli {
    models_dir: PathBuf,
    dit_name: String,
    te_name: String,
    output: PathBuf,
    width: usize,
    height: usize,
    steps: usize,
    sample_steps: usize,
    n_prompts: usize,
    seed: u64,
    cfg: f32,
    shift: f32,
}

fn parse_cli(args: &[String]) -> CalibCli {
    CalibCli {
        models_dir: PathBuf::from(
            parse_arg(args, "--models-dir")
                .unwrap_or_else(|| "/home/zkz098/ComfyUI/models".to_string()),
        ),
        dit_name: parse_arg(args, "--dit")
            .unwrap_or_else(|| "miaomiaoRealskin_anima13.safetensors".to_string()),
        te_name: parse_arg(args, "--te")
            .unwrap_or_else(|| "qwen_3_06b_base.safetensors".to_string()),
        output: PathBuf::from(
            parse_arg(args, "--output").unwrap_or_else(|| "anima_calib.safetensors".to_string()),
        ),
        width: parse_arg(args, "--width")
            .and_then(|s| s.parse().ok())
            .unwrap_or(512),
        height: parse_arg(args, "--height")
            .and_then(|s| s.parse().ok())
            .unwrap_or(512),
        steps: parse_arg(args, "--steps")
            .and_then(|s| s.parse().ok())
            .unwrap_or(14),
        sample_steps: parse_arg(args, "--sample-steps")
            .and_then(|s| s.parse().ok())
            .unwrap_or(6),
        n_prompts: parse_arg(args, "--prompts")
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_PROMPTS.len())
            .min(DEFAULT_PROMPTS.len())
            .max(1),
        seed: parse_arg(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1234),
        cfg: parse_arg(args, "--cfg")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4.5),
        shift: parse_arg(args, "--shift")
            .and_then(|s| s.parse().ok())
            .unwrap_or(3.0),
    }
}

fn stratified_indices(total_steps: usize, pick: usize) -> Vec<bool> {
    let mut mask = vec![false; total_steps];
    if pick == 0 || total_steps == 0 {
        return mask;
    }
    let count = pick.min(total_steps);
    for i in 0..count {
        let idx = if count == 1 {
            total_steps / 2
        } else {
            (i * (total_steps - 1)) / (count - 1)
        };
        mask[idx] = true;
    }
    mask
}

fn encode_prompts(cli: &CalibCli, device: &Device, dtype: DType) -> Result<(Vec<Tensor>, Tensor)> {
    let te_path = cli.models_dir.join("text_encoders").join(&cli.te_name);
    let tok_dir = AnimaTokenizer::default_comfy_dir();
    let te = Qwen3TextEncoder::from_safetensors(&te_path, &tok_dir, device, dtype)?;
    let neg_cond = te.encode_prompt(DEFAULT_NEG)?;
    let mut pos_conds = Vec::with_capacity(cli.n_prompts);
    for &prompt in DEFAULT_PROMPTS.iter().take(cli.n_prompts) {
        pos_conds.push(te.encode_prompt(prompt)?.embeds);
    }
    let neg_emb = neg_cond.embeds;
    drop(te);
    Ok((pos_conds, neg_emb))
}

#[allow(clippy::too_many_arguments)]
fn run_calibration_trajectory(
    dit: &AnimaDiT,
    pos_emb: &Tensor,
    neg_emb: &Tensor,
    cli: &CalibCli,
    prompt_idx: usize,
    sample_mask: &[bool],
    stats: &mut CalibrationDataset,
    device: &Device,
    dtype: DType,
) -> Result<()> {
    let (lat_h, lat_w) = (cli.height / 8, cli.width / 8);
    let mut x = seeded_gaussian_latent(
        cli.width,
        cli.height,
        cli.seed + prompt_idx as u64,
        device,
        DType::F32,
    )?;
    let sigmas = FlowMatchingSchedule::new(1000.0, cli.shift)
        .timesteps_with_scheduler(cli.steps, SchedulerKind::Simple);
    let cache = dit.prepare_run_cache(1, 1, lat_h, lat_w, None, None, device, dtype)?;
    let neg_cache = cache.clone();
    let mut prev_x0: Option<Tensor> = None;
    let mut prev_h = 0.0f64;

    for step in 0..cli.steps {
        let sigma = sigmas[step];
        let sigma_next = sigmas[step + 1];
        let ts = Tensor::full(sigma, (1, 1), device)?.to_dtype(dtype)?;
        let x_bf = x.to_dtype(dtype)?;

        let eps_pos = if sample_mask[step] {
            dit.forward_collect_calibration(&x_bf, &ts, pos_emb, &cache, stats)?
        } else {
            dit.forward_video_cached(&x_bf, &ts, pos_emb, &cache)?
        }
        .to_dtype(DType::F32)?;
        let eps_neg = dit
            .forward_video_cached(&x_bf, &ts, neg_emb, &neg_cache)?
            .to_dtype(DType::F32)?;
        let eps = (&eps_neg + ((&eps_pos - &eps_neg)? * (cli.cfg as f64))?)?;
        let x0 = (&x - (&eps * (sigma as f64))?)?;
        if sigma_next <= 1e-6 {
            x = x0;
            prev_x0 = None;
            continue;
        }
        let s = sigma.max(1e-6) as f64;
        let sn = sigma_next.max(1e-6) as f64;
        let h = ((1.0 - sn).max(1e-6) / sn).ln() - ((1.0 - s).max(1e-6) / s).ln();
        let d_eff = if let Some(ref last_x0) = prev_x0
            && prev_h.abs() > 1e-9
        {
            let r = h / prev_h;
            (&x0 + ((&x0 - last_x0)? * (0.5 * r))?)?
        } else {
            x0.clone()
        };
        let ratio = sn / s;
        x = ((&x * ratio)? + (&d_eff * (1.0 - ratio))?)?;
        prev_x0 = Some(x0);
        prev_h = h;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cli = parse_cli(&args);
    #[cfg(feature = "cuda")]
    let (device, dtype) = (Device::new_cuda(0)?, DType::BF16);
    #[cfg(not(feature = "cuda"))]
    let (device, dtype) = (Device::Cpu, DType::F32);

    let t0 = Instant::now();
    println!(
        "encoding {} calibration prompts on {device:?}...",
        cli.n_prompts
    );
    let (pos_conds, neg_emb) = encode_prompts(&cli, &device, dtype)?;
    #[cfg(feature = "cuda")]
    let _ = anima_cuda_ops::cuda_mempool_trim(0);

    let dit_path = cli.models_dir.join("diffusion_models").join(&cli.dit_name);
    println!("loading Anima DiT: {}", dit_path.display());
    let dit = AnimaDiT::from_safetensors_with_options(&dit_path, &[], &device, dtype, None)?;
    let sample_mask = stratified_indices(cli.steps, cli.sample_steps);
    let picked: Vec<usize> = sample_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect();
    println!(
        "collecting activations across {} prompts x {} stratified steps (indices={picked:?})...",
        cli.n_prompts,
        picked.len()
    );

    let mut stats = CalibrationDataset::new();
    for (idx, pos_emb) in pos_conds.iter().enumerate() {
        let pt0 = Instant::now();
        run_calibration_trajectory(
            &dit,
            pos_emb,
            &neg_emb,
            &cli,
            idx,
            &sample_mask,
            &mut stats,
            &device,
            dtype,
        )?;
        println!(
            "  prompt {}/{} done in {:.2}s (tracked layers={})",
            idx + 1,
            cli.n_prompts,
            pt0.elapsed().as_secs_f32(),
            stats.layers.len()
        );
    }

    stats.save_safetensors(&cli.output)?;
    let size_mib = std::fs::metadata(&cli.output)?.len() as f64 / (1024.0 * 1024.0);
    println!(
        "saved calibration dataset to {} ({size_mib:.2} MiB, {} layers, total {:.2}s)",
        cli.output.display(),
        stats.layers.len(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}
