use std::path::PathBuf;
use std::time::Instant;

use anima_core::NoiseSchedule;
use anima_models::anima::{AnimaDiT, AnimaTokenizer, Qwen3TextEncoder, seeded_gaussian_latent};
use anima_models::common::FlowMatchingSchedule;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn rel_l1_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
    let v = if a.device().is_cuda() && a.dtype() == DType::BF16 && b.dtype() == DType::BF16 {
        anima_cuda_ops::rel_l1_diff_bf16(a, b)? as f64
    } else {
        let diff = (a - b)?
            .abs()?
            .to_dtype(DType::F32)?
            .sum_all()?
            .to_scalar::<f32>()? as f64;
        let denom = b
            .abs()?
            .to_dtype(DType::F32)?
            .sum_all()?
            .to_scalar::<f32>()? as f64;
        if denom > 1e-6 {
            diff / denom
        } else if diff > 0.0 {
            1e30
        } else {
            0.0
        }
    };
    Ok(v)
}

/// Solve `A * x = b` for a small `N x N` linear system via partial-pivoting Gaussian elimination.
fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Result<[f64; N]> {
    for col in 0..N {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_val {
                max_val = row[col].abs();
                pivot_row = r;
            }
        }
        if max_val < 1e-18 {
            bail!("singular normal matrix at column {col}");
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..N {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..N {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; N];
    for r in (0..N).rev() {
        let mut sum = b[r];
        for c in (r + 1)..N {
            sum -= a[r][c] * x[c];
        }
        x[r] = sum / a[r][r];
    }
    Ok(x)
}

/// Fit 4th-order polynomial `c4*x^4 + c3*x^3 + c2*x^2 + c1*x + c0` by ordinary least squares.
fn polyfit_deg4(xs: &[f64], ys: &[f64]) -> Result<[f64; 5]> {
    let mut ata = [[0.0f64; 5]; 5];
    let mut aty = [0.0f64; 5];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        // Powers in descending order: [x^4, x^3, x^2, x, 1]
        let p = [x.powi(4), x.powi(3), x.powi(2), x, 1.0];
        for i in 0..5 {
            aty[i] += p[i] * y;
            for j in 0..5 {
                ata[i][j] += p[i] * p[j];
            }
        }
    }
    // Tiny Tikhonov regularization for numerical stability when x values cluster tightly.
    for (i, row) in ata.iter_mut().enumerate() {
        row[i] += 1e-12;
    }
    solve_linear(ata, aty)
}

fn eval_poly_f64(c: &[f64; 5], x: f64) -> f64 {
    (((c[0] * x + c[1]) * x + c[2]) * x + c[3]) * x + c[4]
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
    let width: usize = parse_arg(&args, "--width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let height: usize = parse_arg(&args, "--height")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let steps: usize = parse_arg(&args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let cfg: f32 = parse_arg(&args, "--cfg")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4.5);
    let shift: f32 = parse_arg(&args, "--shift")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);
    let seed: u64 = parse_arg(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    #[cfg(feature = "cuda")]
    let (device, dtype) = (Device::new_cuda(0)?, DType::BF16);
    #[cfg(not(feature = "cuda"))]
    let (device, dtype) = (Device::Cpu, DType::F32);

    let prompts = [
        (
            "masterpiece, best quality, 1girl, (silver hair:1.2), blue eyes, soft lighting, anime illustration",
            seed,
        ),
        (
            "dramatic sunset over futuristic neon city skyline, rain reflections, cyberpunk street, cinematic lighting, wide shot",
            seed + 1,
        ),
    ];
    let neg = "lowres, bad anatomy, blurry, text, watermark";

    #[cfg(feature = "cuda")]
    let _ = anima_cuda_ops::cuda_mempool_set_threshold(u64::MAX);

    let te_path = models_dir.join("text_encoders").join(&te_name);
    let tok_dir = AnimaTokenizer::default_comfy_dir();
    println!("loading text encoder: {}", te_path.display());
    let te = Qwen3TextEncoder::from_safetensors(&te_path, &tok_dir, &device, dtype)?;
    let neg_cond = te.encode_prompt(neg)?;
    let encoded: Vec<_> = prompts
        .iter()
        .map(|(p, s)| te.encode_prompt(p).map(|c| (c, *s)))
        .collect::<Result<_>>()?;
    drop(te);
    #[cfg(feature = "cuda")]
    let _ = anima_cuda_ops::cuda_mempool_trim(0);

    let dit_path = models_dir.join("diffusion_models").join(&dit_name);
    println!("loading Anima DiT: {}", dit_path.display());
    let dit = AnimaDiT::from_safetensors(&dit_path, &device, dtype)?;
    let sigmas = FlowMatchingSchedule::new(1.0, shift).timesteps(steps);
    let total_steps = sigmas.len().saturating_sub(1);

    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    let t_all = Instant::now();

    for (p_idx, (pos_cond, p_seed)) in encoded.iter().enumerate() {
        let pos_ctx = dit.preprocess_conditioning(pos_cond, &device, dtype)?;
        let neg_ctx = dit.preprocess_conditioning(&neg_cond, &device, dtype)?;
        let ctx_b2 = Tensor::cat(&[&pos_ctx, &neg_ctx], 0)?.contiguous()?;

        let mut x = seeded_gaussian_latent(width, height, *p_seed, &device, dtype)?;
        let (_b, _c, orig_t, orig_h, orig_w) = x.dims5()?;
        let rc = dit.prepare_run_cache(
            2,
            orig_t,
            orig_h,
            orig_w,
            None,
            Some(&ctx_b2),
            &device,
            dtype,
        )?;

        let mut prev_mod: Option<Tensor> = None;
        let mut prev_res: Option<Tensor> = None;
        let mut prev_x0: Option<Tensor> = None;
        let mut prev_dt: f64 = 0.0;

        println!("\n=== Prompt {p_idx} (seed={p_seed}, {width}x{height}, steps={steps}) ===");
        for i in 0..total_steps {
            let sigma = sigmas[i];
            let sigma_next = sigmas[i + 1];
            let dt = (sigma_next - sigma) as f64;

            let x_b = Tensor::cat(&[&x, &x], 0)?.contiguous()?;
            let t_b = Tensor::from_vec(vec![sigma, sigma], (2,), &device)?.to_dtype(dtype)?;
            let (h_in, mod_inp_b1, temb, lora) =
                dit.forward_video_teacache_head_cached(&x_b, &t_b, &rc)?;
            let h_last = dit.forward_video_all_blocks_cached(&h_in, &temb, &lora, &ctx_b2, &rc)?;
            let v_b = dit
                .forward_video_tail_cached(&h_last, &temb, &lora, dtype, orig_t, orig_h, orig_w)?;

            let mod_c = mod_inp_b1.contiguous()?;
            let res_c = (&h_last - &h_in)?.narrow(0, 0, 1)?.contiguous()?;
            if let (Some(pm), Some(pr)) = (&prev_mod, &prev_res) {
                let dx = rel_l1_diff(&mod_c, pm)?;
                let dy = rel_l1_diff(&res_c, pr)?;
                println!("  step {i:2} sigma={sigma:.4} rel_l1_mod={dx:.6} rel_l1_res={dy:.6}");
                xs.push(dx);
                ys.push(dy);
            }
            prev_mod = Some(mod_c);
            prev_res = Some(res_c);

            // DPM++ 2M step
            let v_cond = v_b.narrow(0, 0, 1)?;
            let v_uncond = v_b.narrow(0, 1, 1)?;
            let v = (&v_uncond + ((v_cond - &v_uncond)? * cfg as f64)?)?;
            let x0 = (&x - (&v * sigma as f64)?)?;
            let d_eff = if let Some(ref last_x0) = prev_x0
                && prev_dt.abs() > 1e-9
                && sigma_next > 1e-6
            {
                let r = dt / prev_dt;
                (&x0 + (((&x0 - last_x0)? * (0.5 * r))?))?
            } else {
                x0.clone()
            };
            let ratio = if sigma > 1e-6 {
                (sigma_next / sigma) as f64
            } else {
                0.0
            };
            prev_x0 = Some(x0);
            prev_dt = dt;
            x = ((&x * ratio)? + (&d_eff * (1.0 - ratio))?)?;
        }
    }

    let coeffs = polyfit_deg4(&xs, &ys)?;
    let mean_y = ys.iter().sum::<f64>() / ys.len().max(1) as f64;
    let mut ss_res = 0.0f64;
    let mut ss_tot = 0.0f64;
    println!("\n=== Fit Comparison ({} samples) ===", xs.len());
    for (&dx, &dy) in xs.iter().zip(ys.iter()) {
        let pred = eval_poly_f64(&coeffs, dx);
        ss_res += (dy - pred).powi(2);
        ss_tot += (dy - mean_y).powi(2);
        println!(
            "  x={dx:.6} actual={dy:.6} pred={pred:.6} err={:+.6}",
            pred - dy
        );
    }
    let r2 = if ss_tot > 1e-18 {
        1.0 - ss_res / ss_tot
    } else {
        1.0
    };
    let rmse = (ss_res / xs.len().max(1) as f64).sqrt();
    println!(
        "\nCalibration finished in {:.2}s | R^2 = {r2:.6} | RMSE = {rmse:.6}",
        t_all.elapsed().as_secs_f32()
    );
    println!(
        "pub const ANIMA_2B_TEACACHE_COEFFS: [f32; 5] = [{:.6e}, {:.6e}, {:.6e}, {:.6e}, {:.6e}];",
        coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4]
    );
    Ok(())
}
