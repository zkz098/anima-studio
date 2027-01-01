use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use anima_models::anima::{
    DEFAULT_CALIB_NEG, TeaCacheCalibConfig, calibrate_teacache_with_progress,
    default_calib_prompts, save_teacache_profile,
};
use anyhow::Result;

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let models_dir = parse_arg(&args, "--models-dir")
        .map(PathBuf::from)
        .unwrap_or_else(anima_weights::default_models_dir);
    let dit_name = parse_arg(&args, "--dit")
        .unwrap_or_else(|| "miaomiaoRealskin_anima13.safetensors".to_string());
    let te_name =
        parse_arg(&args, "--te").unwrap_or_else(|| "qwen_3_06b_base.safetensors".to_string());
    let save = args.iter().any(|a| a == "--save");

    let cfg = TeaCacheCalibConfig {
        dit_path: models_dir.join("diffusion_models").join(&dit_name),
        te_path: models_dir.join("text_encoders").join(&te_name),
        models_dir,
        width: parse_arg(&args, "--width")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024),
        height: parse_arg(&args, "--height")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024),
        steps: parse_arg(&args, "--steps")
            .and_then(|s| s.parse().ok())
            .unwrap_or(24),
        cfg: parse_arg(&args, "--cfg")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4.5),
        shift: parse_arg(&args, "--shift")
            .and_then(|s| s.parse().ok())
            .unwrap_or(3.0),
        seed: parse_arg(&args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42),
        prompts: default_calib_prompts(),
        negative_prompt: DEFAULT_CALIB_NEG.to_string(),
    };

    let cancel = AtomicBool::new(false);
    let profile = calibrate_teacache_with_progress(&cfg, &cancel, |p| {
        if p.total_prompts > 0 && p.step > 0 {
            println!(
                "  [{}] prompt {}/{} step {}/{} (samples={})",
                p.stage, p.prompt_idx, p.total_prompts, p.step, p.total_steps, p.samples_collected
            );
        } else {
            println!("  [{}]", p.stage);
        }
    })?;

    println!(
        "\n=== Fit Comparison ({} samples) ===",
        profile.sample_count
    );
    for s in &profile.samples {
        println!(
            "  step {:2} sigma={:.4} x={:.6} actual={:.6} pred={:.6} err={:+.6}",
            s.step,
            s.sigma,
            s.rel_l1_mod,
            s.rel_l1_res,
            s.predicted,
            s.predicted - s.rel_l1_res
        );
    }
    println!(
        "\nCalibration finished in {:.2}s | R^2 = {:.6} | RMSE = {:.6}",
        profile.elapsed_secs, profile.r2, profile.rmse
    );
    println!("{}", profile.format_rust_const());

    if save {
        let saved_path = save_teacache_profile(&cfg.models_dir, &profile)?;
        println!("Saved profile to {}", saved_path.display());
    }
    Ok(())
}
