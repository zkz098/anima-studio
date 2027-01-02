use std::path::{Path, PathBuf};
use std::time::Instant;

use anima_models::common::QualityEvaluator;
use anyhow::{Context, Result, bail};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_multi_arg(args: &[String], flag: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .collect()
}

fn load_rgb_u8(path: &Path) -> Result<(Vec<u8>, usize, usize)> {
    let img = image::open(path)
        .with_context(|| format!("failed to open image: {}", path.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    Ok((img.into_raw(), w as usize, h as usize))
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
    let min_psnr = parse_arg(&args, "--min-psnr")
        .map(|s| {
            s.parse::<f32>()
                .with_context(|| format!("invalid --min-psnr value: {s}"))
        })
        .transpose()?;
    let max_mae = parse_arg(&args, "--max-mae")
        .map(|s| {
            s.parse::<f32>()
                .with_context(|| format!("invalid --max-mae value: {s}"))
        })
        .transpose()?;
    let force_cpu = args.iter().any(|a| a == "--cpu");

    let lpips_path = parse_arg(&args, "--lpips-weights").map(PathBuf::from);
    if let Some(ref p) = lpips_path {
        if p.exists() {
            println!("loading LPIPS (AlexNet): {}", p.display());
        } else {
            eprintln!(
                "warning: --lpips-weights not found ({}), skipping LPIPS",
                p.display()
            );
        }
    }
    let evaluator = QualityEvaluator::new(lpips_path.as_deref(), force_cpu)?;

    let ref_path = Path::new(&ref_str);
    let (ref_rgb, ref_w, ref_h) = load_rgb_u8(ref_path)?;
    println!(
        "device={} ref={} ({ref_w}x{ref_h})\n",
        evaluator.device_label(),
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
        let (cand_rgb, cw, ch) = load_rgb_u8(cand_path)?;
        let t0 = Instant::now();
        let report = evaluator.evaluate_rgb_u8(&ref_rgb, &cand_rgb, ref_h, ref_w, ch, cw)?;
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
