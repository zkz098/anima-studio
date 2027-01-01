use std::path::PathBuf;

use anima_models::common::{
    CalibrationDataset, LayerQuantStatus, QuantFormat, QuantizeConfig, QuantizeReport,
    ScaleCalibration, quantize_safetensors_file_with_calibration,
};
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

fn format_mib(bytes: usize) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

struct CliArgs {
    input: PathBuf,
    output: PathBuf,
    cfg: QuantizeConfig,
    calib_path: Option<PathBuf>,
    top_worst: usize,
    report_json: Option<PathBuf>,
}

fn parse_base_config(args: &[String]) -> Result<QuantizeConfig> {
    if let Some(preset) = parse_arg(args, "--mixed-preset") {
        return match preset.as_str() {
            "anima" => Ok(QuantizeConfig::anima_nvfp4_mixed()),
            other => bail!("unknown --mixed-preset '{other}' (expected 'anima')"),
        };
    }
    let format = match parse_arg(args, "--format") {
        Some(f) => QuantFormat::from_str_name(&f)?,
        None => QuantFormat::Mxfp8,
    };
    Ok(QuantizeConfig::new(format))
}

fn parse_cli(args: &[String]) -> Result<CliArgs> {
    let Some(input_str) = parse_arg(args, "--input") else {
        bail!(
            "usage: quantize_model --input <in.safetensors> --output <out.safetensors> \
             [--format mxfp8|nvfp4] [--mixed-preset anima] [--cal amax|mse|awq|gptq] [--mse-search] \
             [--calib <calib.safetensors>] [--svd-rank <R>] [--svd-iters <N>] [--min-sqnr <dB>] [--fallback-mxfp8] [--skip-adaln] \
             [--mxfp8-layer <pattern> ...] [--edge-blocks-mxfp8 <N>] \
             [--keep <pattern> ...] [--all-linear] [--top-worst <N>] [--report-json <report.json>]"
        );
    };
    let Some(output_str) = parse_arg(args, "--output") else {
        bail!("--output <out.safetensors> is required");
    };
    let mut cfg = parse_base_config(args)?;
    if args.iter().any(|a| a == "--mse-search") {
        cfg.scale_calibration = ScaleCalibration::MseSearch;
    }
    if let Some(cal_s) = parse_arg(args, "--cal") {
        cfg.scale_calibration = ScaleCalibration::from_str_name(&cal_s)?;
    }
    cfg.fallback_to_mxfp8 |= args.iter().any(|a| a == "--fallback-mxfp8");
    cfg.only_blocks &= !args.iter().any(|a| a == "--all-linear");
    cfg.skip_adaln |= args.iter().any(|a| a == "--skip-adaln");
    cfg.mxfp8_patterns
        .extend(parse_multi_arg(args, "--mxfp8-layer"));
    cfg.keep_patterns.extend(parse_multi_arg(args, "--keep"));
    if let Some(s) = parse_arg(args, "--edge-blocks-mxfp8") {
        cfg.edge_blocks_mxfp8 = s
            .parse::<usize>()
            .with_context(|| format!("invalid --edge-blocks-mxfp8 value: {s}"))?;
    }
    if let Some(s) = parse_arg(args, "--svd-rank") {
        cfg.svd_rank = s
            .parse::<usize>()
            .with_context(|| format!("invalid --svd-rank value: {s}"))?;
    }
    if let Some(s) = parse_arg(args, "--svd-iters") {
        cfg.svd_iters = s
            .parse::<usize>()
            .with_context(|| format!("invalid --svd-iters value: {s}"))?;
    }
    if let Some(s) = parse_arg(args, "--min-sqnr") {
        cfg.min_sqnr_db = Some(
            s.parse::<f32>()
                .with_context(|| format!("invalid --min-sqnr value: {s}"))?,
        );
    }
    let top_worst = match parse_arg(args, "--top-worst") {
        Some(s) => s
            .parse::<usize>()
            .with_context(|| format!("invalid --top-worst value: {s}"))?,
        None => 10,
    };
    Ok(CliArgs {
        input: PathBuf::from(input_str),
        output: PathBuf::from(output_str),
        cfg,
        calib_path: parse_arg(args, "--calib").map(PathBuf::from),
        top_worst,
        report_json: parse_arg(args, "--report-json").map(PathBuf::from),
    })
}

fn print_report(report: &QuantizeReport, top_worst: usize) {
    let saved_pct = if report.total_orig_bytes > 0 {
        (1.0 - (report.total_out_bytes as f64 / report.total_orig_bytes as f64)) * 100.0
    } else {
        0.0
    };
    let ratio = if report.total_out_bytes > 0 {
        report.total_orig_bytes as f64 / report.total_out_bytes as f64
    } else {
        1.0
    };
    println!(
        "\nSummary: format={} | quantized={} (nvfp4={}, mxfp8={}) | kept_dense={} | {} -> {} ({saved_pct:.1}% saved, {ratio:.2}x) | mean_sqnr={:.2} dB | min_sqnr={:.2} dB | time={:.2}s",
        report.format.as_str(),
        report.quantized_layers,
        report.nvfp4_layers,
        report.mxfp8_layers,
        report.kept_dense_layers,
        format_mib(report.total_orig_bytes),
        format_mib(report.total_out_bytes),
        report.mean_sqnr_db,
        report.min_sqnr_db,
        report.elapsed_secs
    );
    if let Some(ref w) = report.worst_layer {
        println!("Worst quantized layer: {w}");
    }
    let mut q_layers: Vec<_> = report
        .layers
        .iter()
        .filter(|l| matches!(l.status, LayerQuantStatus::Quantized(_)))
        .collect();
    q_layers.sort_by(|a, b| {
        a.sqnr_db
            .unwrap_or(f32::INFINITY)
            .total_cmp(&b.sqnr_db.unwrap_or(f32::INFINITY))
    });
    if top_worst == 0 || q_layers.is_empty() {
        return;
    }
    println!(
        "\n{:<52} | {:>6} | {:>11} | {:>9} | {:>10} | {:>10}",
        "Lowest-SQNR Layer", "Format", "Shape", "SQNR (dB)", "RMSE", "MaxAbs"
    );
    println!("{}", "-".repeat(113));
    for l in q_layers.into_iter().take(top_worst) {
        let fmt = match l.status {
            LayerQuantStatus::Quantized(f) => f.as_str(),
            LayerQuantStatus::KeptDense(_) => "dense",
        };
        let sqnr = l
            .sqnr_db
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        let rmse = l
            .rmse
            .map_or_else(|| "-".to_string(), |v| format!("{v:.5}"));
        let max_e = l
            .max_abs_err
            .map_or_else(|| "-".to_string(), |v| format!("{v:.5}"));
        let shape = format!("{}x{}", l.shape[0], l.shape[1]);
        println!(
            "{:<52} | {:>6} | {:>11} | {:>9} | {:>10} | {:>10}",
            l.name, fmt, shape, sqnr, rmse, max_e
        );
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cli = parse_cli(&args)?;
    println!(
        "quantizing {} -> {} (format={}, cal={}, svd_rank={}, svd_iters={}, fallback_mxfp8={}, edge_mxfp8={}, min_sqnr={:?})",
        cli.input.display(),
        cli.output.display(),
        cli.cfg.format.as_str(),
        cli.cfg.scale_calibration.as_str(),
        cli.cfg.svd_rank,
        cli.cfg.svd_iters,
        cli.cfg.fallback_to_mxfp8,
        cli.cfg.edge_blocks_mxfp8,
        cli.cfg.min_sqnr_db
    );
    let calib = match cli.calib_path {
        Some(ref p) => {
            println!("loading calibration stats: {}", p.display());
            Some(CalibrationDataset::load_safetensors(p)?)
        }
        None => None,
    };
    let report = quantize_safetensors_file_with_calibration(
        &cli.input,
        &cli.output,
        &cli.cfg,
        calib.as_ref(),
    )?;
    print_report(&report, cli.top_worst);
    if let Some(path) = cli.report_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, report.to_json_string())
            .with_context(|| format!("failed to write report JSON {}", path.display()))?;
        println!("\nWrote JSON report to {}", path.display());
    }
    println!(
        "\nTip: compare generated images against BF16 reference with:\n  \
         cargo run --release -p anima-models --example eval_quality -- --ref bf16.png --cand quant.png"
    );
    Ok(())
}
