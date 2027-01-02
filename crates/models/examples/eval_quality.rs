use std::path::{Path, PathBuf};
use std::time::Instant;

use anima_models::common::{LpipsAlexNet, evaluate_image_pair, rgb_u8_to_nchw_f32};
use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_multi_arg(args: &[String], flag: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .collect()
}

fn load_image_tensor(path: &Path, device: &Device) -> Result<(Tensor, usize, usize)> {
    let img = image::open(path)
        .with_context(|| format!("failed to open image: {}", path.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let t = rgb_u8_to_nchw_f32(img.as_raw(), h as usize, w as usize, device)?;
    Ok((t, w as usize, h as usize))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(ref_str) = parse_arg(&args, "--ref") else {
        bail!(
            "usage: eval_quality --ref <ref.png> --cand <cand.png> [--cand <cand2.png> ...] [--lpips-weights <lpips_alex.safetensors>] [--min-psnr <dB>] [--max-mae <val>] [--cpu]"
        );
    };
    let cands = parse_multi_arg(&args, "--cand");
    if cands.is_empty() {
        bail!("at least one --cand <path.png> is required");
    }
    let min_psnr = match parse_arg(&args, "--min-psnr") {
        Some(s) => Some(
            s.parse::<f32>()
                .with_context(|| format!("invalid --min-psnr value: {s}"))?,
        ),
        None => None,
    };
    let max_mae = match parse_arg(&args, "--max-mae") {
        Some(s) => Some(
            s.parse::<f32>()
                .with_context(|| format!("invalid --max-mae value: {s}"))?,
        ),
        None => None,
    };
    let force_cpu = args.iter().any(|a| a == "--cpu");

    #[cfg(feature = "cuda")]
    let device = if force_cpu {
        Device::Cpu
    } else {
        Device::new_cuda(0)?
    };
    #[cfg(not(feature = "cuda"))]
    let device = {
        let _ = force_cpu;
        Device::Cpu
    };

    let lpips_path = parse_arg(&args, "--lpips-weights").map(PathBuf::from);
    let lpips = match lpips_path {
        Some(ref p) if p.exists() => {
            println!("loading LPIPS (AlexNet): {}", p.display());
            Some(LpipsAlexNet::from_safetensors(p, &device)?)
        }
        Some(ref p) => {
            eprintln!(
                "warning: --lpips-weights not found ({}), skipping LPIPS",
                p.display()
            );
            None
        }
        None => None,
    };

    let ref_path = Path::new(&ref_str);
    let (ref_t, ref_w, ref_h) = load_image_tensor(ref_path, &device)?;
    println!(
        "device={device:?} ref={} ({ref_w}x{ref_h})\n",
        ref_path.display()
    );
    println!(
        "{:<36} | {:>9} | {:>7} | {:>9} | {:>8} | {:>8}",
        "Candidate", "PSNR (dB)", "SSIM", "MAE (/255)", "LPIPS", "Time (ms)"
    );
    println!("{}", "-".repeat(92));

    let mut failures: Vec<String> = Vec::new();
    for cand_str in &cands {
        let cand_path = Path::new(cand_str);
        let (cand_t, _cw, _ch) = load_image_tensor(cand_path, &device)?;
        let t0 = Instant::now();
        let report = evaluate_image_pair(&ref_t, &cand_t, lpips.as_ref())?;
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            device.synchronize()?;
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let psnr_s = if report.psnr_db.is_infinite() {
            "inf".to_string()
        } else {
            format!("{:.2}", report.psnr_db)
        };
        let lpips_s = match report.lpips {
            Some(v) => format!("{v:.5}"),
            None => "-".to_string(),
        };
        let name = cand_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(cand_str);
        println!(
            "{:<36} | {:>9} | {:>7.5} | {:>10.2} | {:>8} | {:>9.2}",
            name, psnr_s, report.ssim, report.mae_255, lpips_s, ms
        );
        if let Some(limit) = min_psnr
            && report.psnr_db < limit
        {
            failures.push(format!("{name}: PSNR {psnr_s} dB < min {limit:.2} dB"));
        }
        if let Some(limit) = max_mae
            && report.mae_255 > limit
        {
            failures.push(format!(
                "{name}: MAE {:.4} > max {limit:.4}",
                report.mae_255
            ));
        }
    }
    if !failures.is_empty() {
        eprintln!("\nFAIL: quality threshold check failed:");
        for msg in &failures {
            eprintln!("  - {msg}");
        }
        bail!("{} candidate(s) failed quality gate", failures.len());
    }
    Ok(())
}
