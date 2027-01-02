use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

pub const DEFAULT_CALIB_NEG: &str = "lowres, bad anatomy, blurry, text, watermark";
const PROFILES_FILENAME: &str = "teacache_profiles.json";

pub fn default_calib_prompts() -> Vec<String> {
    vec![
        "masterpiece, best quality, 1girl, (silver hair:1.2), blue eyes, soft lighting, anime illustration".to_string(),
        "dramatic sunset over futuristic neon city skyline, rain reflections, cyberpunk street, cinematic lighting, wide shot".to_string(),
    ]
}

#[derive(Debug, Clone)]
pub struct TeaCacheCalibConfig {
    pub models_dir: PathBuf,
    pub dit_path: PathBuf,
    pub te_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub seed: u64,
    pub prompts: Vec<String>,
    pub negative_prompt: String,
}

#[derive(Debug, Clone)]
pub struct TeaCacheCalibProgress {
    pub stage: String,
    pub prompt_idx: usize,
    pub total_prompts: usize,
    pub step: usize,
    pub total_steps: usize,
    pub samples_collected: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeaCacheCalibSample {
    pub step: usize,
    pub sigma: f32,
    pub rel_l1_mod: f64,
    pub rel_l1_res: f64,
    pub predicted: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeaCacheCalibProfile {
    pub model_filename: String,
    pub num_blocks: usize,
    pub coefficients: [f32; 5],
    pub r2: f64,
    pub rmse: f64,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub sample_count: usize,
    pub elapsed_secs: f32,
    #[serde(default)]
    pub samples: Vec<TeaCacheCalibSample>,
}

impl TeaCacheCalibProfile {
    pub fn format_rust_const(&self) -> String {
        let [c4, c3, c2, c1, c0] = self.coefficients;
        format!(
            "pub const TEACACHE_COEFFS: [f32; 5] = [{c4:.6e}, {c3:.6e}, {c2:.6e}, {c1:.6e}, {c0:.6e}];"
        )
    }
}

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
pub fn polyfit_deg4(xs: &[f64], ys: &[f64]) -> Result<[f64; 5]> {
    if xs.len() != ys.len() || xs.is_empty() {
        bail!("polyfit_deg4 requires non-empty equal-length slices");
    }
    let mut ata = [[0.0f64; 5]; 5];
    let mut aty = [0.0f64; 5];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let p = [x.powi(4), x.powi(3), x.powi(2), x, 1.0];
        for i in 0..5 {
            aty[i] += p[i] * y;
            for j in 0..5 {
                ata[i][j] += p[i] * p[j];
            }
        }
    }
    for (i, row) in ata.iter_mut().enumerate() {
        row[i] += 1e-12;
    }
    solve_linear(ata, aty)
}

pub fn eval_poly_f64(c: &[f64; 5], x: f64) -> f64 {
    (((c[0] * x + c[1]) * x + c[2]) * x + c[3]) * x + c[4]
}

#[cfg(feature = "cuda")]
fn build_profile_from_samples(
    model_filename: String,
    num_blocks: usize,
    cfg: &TeaCacheCalibConfig,
    raw_samples: Vec<(usize, f32, f64, f64)>,
    elapsed_secs: f32,
) -> Result<TeaCacheCalibProfile> {
    if raw_samples.len() < 5 {
        bail!(
            "need at least 5 calibration samples to fit degree-4 polynomial, got {}",
            raw_samples.len()
        );
    }
    let xs: Vec<f64> = raw_samples.iter().map(|s| s.2).collect();
    let ys: Vec<f64> = raw_samples.iter().map(|s| s.3).collect();
    let coeffs_f64 = polyfit_deg4(&xs, &ys)?;
    let mean_y = ys.iter().sum::<f64>() / ys.len() as f64;
    let mut ss_res = 0.0f64;
    let mut ss_tot = 0.0f64;
    let mut samples = Vec::with_capacity(raw_samples.len());
    for (step, sigma, dx, dy) in raw_samples {
        let predicted = eval_poly_f64(&coeffs_f64, dx);
        ss_res += (dy - predicted).powi(2);
        ss_tot += (dy - mean_y).powi(2);
        samples.push(TeaCacheCalibSample {
            step,
            sigma,
            rel_l1_mod: dx,
            rel_l1_res: dy,
            predicted,
        });
    }
    let r2 = if ss_tot > 1e-18 {
        1.0 - ss_res / ss_tot
    } else {
        1.0
    };
    let rmse = (ss_res / ys.len() as f64).sqrt();
    Ok(TeaCacheCalibProfile {
        model_filename,
        num_blocks,
        coefficients: [
            coeffs_f64[0] as f32,
            coeffs_f64[1] as f32,
            coeffs_f64[2] as f32,
            coeffs_f64[3] as f32,
            coeffs_f64[4] as f32,
        ],
        r2,
        rmse,
        width: cfg.width,
        height: cfg.height,
        steps: cfg.steps,
        sample_count: samples.len(),
        elapsed_secs,
        samples,
    })
}

/// Run TeaCache polynomial calibration using zero-Candle `NativeAnimaDiT` and `NativeQwen3TextEncoder`.
pub fn calibrate_teacache_with_progress<F>(
    cfg: &TeaCacheCalibConfig,
    cancel: &AtomicBool,
    on_progress: F,
) -> Result<TeaCacheCalibProfile>
where
    F: FnMut(TeaCacheCalibProgress),
{
    if cfg.prompts.is_empty() {
        bail!("TeaCache calibration requires at least one prompt");
    }
    if cfg.steps < 2 {
        bail!("TeaCache calibration requires at least 2 sampling steps");
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cancel, on_progress);
        bail!("TeaCache calibration requires CUDA build (--features cuda)");
    }
    #[cfg(feature = "cuda")]
    {
        calibrate_cuda(cfg, cancel, on_progress)
    }
}

#[cfg(feature = "cuda")]
fn encode_calib_prompts_cuda(
    cfg: &TeaCacheCalibConfig,
    device: &anima_tensor::Device,
    cancel: &AtomicBool,
) -> Result<(
    anima_core::native::NativeConditioningEntry,
    Vec<(anima_core::native::NativeConditioningEntry, u64)>,
)> {
    use std::sync::atomic::Ordering;

    use anima_tensor::DType;

    use crate::anima::{AnimaTokenizer, encode_anima_prompt};
    use crate::common::native::NativeQwen3TextEncoder;
    use crate::common::{Qwen3OutputMode, Qwen3PromptProfile};

    let tok_dir = AnimaTokenizer::resolve_dir(Some(&cfg.models_dir));
    let tokenizer = AnimaTokenizer::from_dir(&tok_dir)?;
    let te = NativeQwen3TextEncoder::load(
        &cfg.te_path,
        &tok_dir,
        Qwen3OutputMode::LastHiddenNormed,
        Qwen3PromptProfile::Qwen3VLInstruct,
        device,
        DType::BF16,
    )?;
    let neg_cond = encode_anima_prompt(&te, &tokenizer, &cfg.negative_prompt, device)?;
    let mut encoded = Vec::with_capacity(cfg.prompts.len());
    for (idx, prompt) in cfg.prompts.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("TeaCache calibration cancelled");
        }
        encoded.push((
            encode_anima_prompt(&te, &tokenizer, prompt, device)?,
            cfg.seed.wrapping_add(idx as u64),
        ));
    }
    drop(te);
    let _ = anima_cuda_ops::cuda_mempool_trim(0);
    Ok((neg_cond, encoded))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn collect_prompt_samples_cuda<F>(
    dit: &crate::anima::dit::native_dit::NativeAnimaDiT,
    pos_ctx: &crate::anima::dit::native_dit::AnimaContext,
    neg_ctx: &crate::anima::dit::native_dit::AnimaContext,
    p_seed: u64,
    sigmas: &[f32],
    cfg_scale: f32,
    lh: usize,
    lw: usize,
    device: &anima_tensor::Device,
    cancel: &AtomicBool,
    raw_samples: &mut Vec<(usize, f32, f64, f64)>,
    p_idx: usize,
    total_prompts: usize,
    on_progress: &mut F,
) -> Result<()>
where
    F: FnMut(TeaCacheCalibProgress),
{
    use std::sync::atomic::Ordering;

    use anima_tensor::{DType, Tensor};

    use crate::common::native::native_seeded_latent;

    let total_steps = sigmas.len().saturating_sub(1);
    let mut x = native_seeded_latent(16, lh, lw, p_seed, device, DType::F32)?.unsqueeze(2)?;
    let mut prev_out: Option<Vec<f32>> = None;
    let mut prev_sigma: Option<f32> = None;

    for i in 0..total_steps {
        if cancel.load(Ordering::Relaxed) {
            bail!("TeaCache calibration cancelled");
        }
        let sigma = sigmas[i];
        let sigma_next = sigmas[i + 1];
        let x_bf = x.to_dtype(DType::BF16)?;
        let v_pos = dit
            .forward_video(&x_bf, &[sigma], pos_ctx, None)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let v_neg = dit
            .forward_video(&x_bf, &[sigma], neg_ctx, None)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let n = 16 * lh * lw;
        let mut v_cfg = vec![0.0f32; n];
        for j in 0..n {
            v_cfg[j] = v_neg[j] + (v_pos[j] - v_neg[j]) * cfg_scale;
        }
        if let (Some(po), Some(ps)) = (&prev_out, prev_sigma) {
            let dx = (ps - sigma).abs() as f64;
            let (mut diff, mut denom) = (0.0f64, 0.0f64);
            for (a, b) in v_cfg.iter().zip(po.iter()) {
                diff += (a - b).abs() as f64;
                denom += b.abs() as f64;
            }
            let dy = if denom > 1e-6 { diff / denom } else { 0.0 };
            raw_samples.push((i, sigma, dx, dy));
        }
        prev_out = Some(v_cfg.clone());
        prev_sigma = Some(sigma);

        let dt = sigma_next - sigma;
        let mut x_vec = x.to_vec1::<f32>()?;
        for (xv, &vv) in x_vec.iter_mut().zip(&v_cfg) {
            *xv += vv * dt;
        }
        x = Tensor::from_slice(&x_vec, (1, 16, 1, lh, lw), device)?;
        on_progress(TeaCacheCalibProgress {
            stage: "Calibrating".to_string(),
            prompt_idx: p_idx + 1,
            total_prompts,
            step: i + 1,
            total_steps,
            samples_collected: raw_samples.len(),
        });
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn calibrate_cuda<F>(
    cfg: &TeaCacheCalibConfig,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<TeaCacheCalibProfile>
where
    F: FnMut(TeaCacheCalibProgress),
{
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use anima_core::NoiseSchedule;
    use anima_tensor::DType;

    use crate::anima::dit::native_dit::NativeAnimaDiT;
    use crate::common::FlowMatchingSchedule;
    use crate::common::native::default_cuda_device;

    let t_all = Instant::now();
    let device = default_cuda_device()?;
    let total_prompts = cfg.prompts.len();

    let _ = anima_cuda_ops::cuda_mempool_set_threshold(u64::MAX);
    on_progress(TeaCacheCalibProgress {
        stage: "Loading text encoder".to_string(),
        prompt_idx: 0,
        total_prompts,
        step: 0,
        total_steps: cfg.steps,
        samples_collected: 0,
    });
    if cancel.load(Ordering::Relaxed) {
        bail!("TeaCache calibration cancelled");
    }

    let (neg_ctx, encoded) = encode_calib_prompts_cuda(cfg, &device, cancel)?;

    on_progress(TeaCacheCalibProgress {
        stage: "Loading diffusion model".to_string(),
        prompt_idx: 0,
        total_prompts,
        step: 0,
        total_steps: cfg.steps,
        samples_collected: 0,
    });
    if cancel.load(Ordering::Relaxed) {
        bail!("TeaCache calibration cancelled");
    }

    let dit = NativeAnimaDiT::load(&cfg.dit_path, &device, DType::BF16, None)?;
    let num_blocks = dit.cfg.num_blocks;
    let neg_ctx = dit.prepare_conditioning(&neg_ctx, &device)?;
    let sigmas = FlowMatchingSchedule::new(1.0, cfg.shift).timesteps(cfg.steps);
    let mut raw_samples: Vec<(usize, f32, f64, f64)> = Vec::new();
    let (lh, lw) = (cfg.height / 8, cfg.width / 8);

    for (p_idx, (pos_cond, p_seed)) in encoded.iter().enumerate() {
        let pos_ctx = dit.prepare_conditioning(pos_cond, &device)?;
        collect_prompt_samples_cuda(
            &dit,
            &pos_ctx,
            &neg_ctx,
            *p_seed,
            &sigmas,
            cfg.cfg,
            lh,
            lw,
            &device,
            cancel,
            &mut raw_samples,
            p_idx,
            total_prompts,
            &mut on_progress,
        )?;
    }

    let model_filename = cfg
        .dit_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| cfg.dit_path.display().to_string());
    build_profile_from_samples(
        model_filename,
        num_blocks,
        cfg,
        raw_samples,
        t_all.elapsed().as_secs_f32(),
    )
}

pub fn teacache_profiles_path(models_dir: &Path) -> PathBuf {
    models_dir.join(PROFILES_FILENAME)
}

pub fn load_teacache_profiles(models_dir: &Path) -> BTreeMap<String, TeaCacheCalibProfile> {
    let path = teacache_profiles_path(models_dir);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return BTreeMap::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn save_teacache_profile(models_dir: &Path, profile: &TeaCacheCalibProfile) -> Result<PathBuf> {
    let path = teacache_profiles_path(models_dir);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut map = load_teacache_profiles(models_dir);
    map.insert(profile.model_filename.clone(), profile.clone());
    let json = serde_json::to_string_pretty(&map).context("serialize teacache profiles")?;
    std::fs::write(&path, json).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(path)
}

pub fn delete_teacache_profile(models_dir: &Path, model_filename: &str) -> Result<()> {
    let path = teacache_profiles_path(models_dir);
    if !path.exists() {
        return Ok(());
    }
    let mut map = load_teacache_profiles(models_dir);
    map.remove(model_filename);
    let json = serde_json::to_string_pretty(&map).context("serialize teacache profiles")?;
    std::fs::write(&path, json).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

pub fn lookup_teacache_coeffs(models_dir: &Path, dit_path: &Path) -> Option<[f32; 5]> {
    let filename = dit_path.file_name()?.to_str()?;
    load_teacache_profiles(models_dir)
        .get(filename)
        .map(|p| p.coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polyfit_deg4_recovers_known_polynomial() -> Result<()> {
        let true_c = [-12.0f64, 8.5, -1.5, 0.4, 0.02];
        let xs: Vec<f64> = (0..25).map(|i| i as f64 * 0.02).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| eval_poly_f64(&true_c, x)).collect();
        let fit = polyfit_deg4(&xs, &ys)?;
        for (&got, &exp) in fit.iter().zip(true_c.iter()) {
            assert!((got - exp).abs() < 1e-4, "got {got}, expected {exp}");
        }
        Ok(())
    }

    #[test]
    fn teacache_profile_store_roundtrip() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anima_tc_prof_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let prof = TeaCacheCalibProfile {
            model_filename: "custom_anima.safetensors".to_string(),
            num_blocks: 28,
            coefficients: [1.0, -2.0, 3.0, -0.5, 0.1],
            r2: 0.95,
            rmse: 0.01,
            width: 512,
            height: 512,
            steps: 12,
            sample_count: 22,
            elapsed_secs: 1.5,
            samples: Vec::new(),
        };
        save_teacache_profile(&dir, &prof)?;
        let found = lookup_teacache_coeffs(&dir, Path::new("/any/dir/custom_anima.safetensors"));
        assert_eq!(found, Some(prof.coefficients));
        assert_eq!(
            lookup_teacache_coeffs(&dir, Path::new("missing.safetensors")),
            None
        );
        delete_teacache_profile(&dir, "custom_anima.safetensors")?;
        assert!(load_teacache_profiles(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
