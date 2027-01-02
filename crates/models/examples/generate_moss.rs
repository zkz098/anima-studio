use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anima_core::{AutoEncoder, ConditioningEntry, ParsedPrompt, TextEncoder};
use anima_models::anima::{FBCacheConfig, SamplerKind, TeaCacheConfig};
use anima_models::common::{SchedulerKind, view_to_tensor};
use anima_models::moss::{
    Flux2Vae, MossImageDiT, MossSamplerOptions, Qwen35Config, Qwen35TextEncoder,
    sample_moss_flow_matching,
};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use image::{Rgb, RgbImage};
use memmap2::MmapOptions;
use safetensors::SafeTensors;

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn load_st_map(path: &Path, device: &Device, dtype: DType) -> Result<HashMap<String, Tensor>> {
    let f = std::fs::File::open(path)?;
    // SAFETY: read-only memory map of local safetensors file.
    let mmap = unsafe { MmapOptions::new().map(&f)? };
    let st = SafeTensors::deserialize(&mmap)?;
    let mut map = HashMap::new();
    for name in st.names() {
        let view = st.tensor(name)?;
        map.insert(name.to_string(), view_to_tensor(&view, device, dtype)?);
    }
    Ok(map)
}

fn load_st_ids(path: &Path, key: &str, device: &Device) -> Result<Tensor> {
    let f = std::fs::File::open(path)?;
    // SAFETY: read-only memory map of local safetensors file.
    let mmap = unsafe { MmapOptions::new().map(&f)? };
    let st = SafeTensors::deserialize(&mmap)?;
    let view = st.tensor(key)?;
    let shape = view.shape().to_vec();
    let bytes = view.data();
    let vals: Vec<u32> = match view.dtype() {
        safetensors::Dtype::I64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c) as u32)
            .collect(),
        safetensors::Dtype::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as u32)
            .collect(),
        safetensors::Dtype::U32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect(),
        other => anyhow::bail!("unsupported token id dtype {other:?}"),
    };
    Ok(Tensor::from_vec(vals, shape, device)?)
}

fn report_diff(label: &str, got: &Tensor, expected: &Tensor) -> Result<()> {
    let g = got
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?;
    let e = expected
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?;
    let g_v = g.to_vec1::<f32>()?;
    let e_v = e.to_vec1::<f32>()?;
    anyhow::ensure!(
        g_v.len() == e_v.len(),
        "{label}: length mismatch {} vs {}",
        g_v.len(),
        e_v.len()
    );
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut ne = 0.0f64;
    let mut all_finite = true;
    for (&a, &b) in g_v.iter().zip(e_v.iter()) {
        if !a.is_finite() {
            all_finite = false;
        }
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d as f64;
        dot += (a as f64) * (b as f64);
        ng += (a as f64) * (a as f64);
        ne += (b as f64) * (b as f64);
    }
    let mean_abs = sum_abs / g_v.len() as f64;
    let cos = if ng > 0.0 && ne > 0.0 {
        dot / (ng.sqrt() * ne.sqrt())
    } else {
        0.0
    };
    println!(
        "[{label}] finite={all_finite} max_abs={max_abs:.6} mean_abs={mean_abs:.6} cos_sim={cos:.6} got_rms={:.6} ref_rms={:.6}",
        (ng / g_v.len() as f64).sqrt(),
        (ne / e_v.len() as f64).sqrt()
    );
    Ok(())
}

fn save_image_tensor(img: &Tensor, out_path: &Path) -> Result<()> {
    let (_b, h, w, c) = img.dims4()?;
    anyhow::ensure!(c == 3, "expected 3 RGB channels, got {c}");
    let data = img.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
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

fn run_parity(
    parity_dir: &Path,
    dit_path: &Path,
    vae_path: &Path,
    te_path: Option<&Path>,
    prompt: &str,
    device: &Device,
) -> Result<()> {
    // 1. Flux2 VAE parity (F32 on CPU or GPU for exact math check)
    let vae_in_p = parity_dir.join("vae_in.safetensors");
    if vae_in_p.exists() {
        let vae_in = load_st_map(&vae_in_p, device, DType::F32)?;
        let vae = Flux2Vae::load(vae_path, device, DType::F32)?;
        if let (Some(z), Some(ref_dec)) = (vae_in.get("z"), vae_in.get("ref_dec_bhwc")) {
            let got = vae.decode(z, None)?;
            report_diff("Flux2Vae.decode(F32)", &got, ref_dec)?;
        }
        if let (Some(img), Some(ref_enc)) = (vae_in.get("img_bhwc"), vae_in.get("ref_enc")) {
            let got = vae.encode(img, None)?;
            report_diff("Flux2Vae.encode(F32)", &got, ref_enc)?;
        }
        drop(vae);
    }

    // 2. Qwen3.5 synthetic 4-layer parity (F32)
    let q_w_p = parity_dir.join("qwen35_weights.safetensors");
    let q_in_p = parity_dir.join("qwen35_in.safetensors");
    if q_w_p.exists() && q_in_p.exists() {
        let wmap = load_st_map(&q_w_p, device, DType::F32)?;
        let refmap = load_st_map(&q_in_p, device, DType::F32)?;
        let ids = load_st_ids(&q_in_p, "input_ids", device)?;
        let cfg = Qwen35Config {
            vocab_size: 256,
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            partial_rotary_factor: 0.25,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            is_full_attn: vec![false, false, false, true],
        };
        let vb = VarBuilder::from_tensors(wmap, DType::F32, device);
        let te = Qwen35TextEncoder::from_varbuilder(cfg, vb, None, "", None, device, DType::F32)?;
        let got = te.forward_ids(&ids)?;
        let ref_out = refmap
            .get("ref_out")
            .context("missing ref_out in qwen35_in")?;
        report_diff("Qwen35(4-layer,F32)", &got, ref_out)?;
    }

    // 2b. Real Qwen3.5-9B INT8+ConvRot parity (token IDs + hidden states)
    let qr_p = parity_dir.join("qwen35_real_in.safetensors");
    if let Some(tp) = te_path
        && qr_p.exists()
    {
        let te_dt = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };
        let t0 = Instant::now();
        let te = Qwen35TextEncoder::load(tp, None, device, te_dt)?;
        println!(
            "Loaded real Qwen3.5-9B TE ({:?}) in {:.2}s",
            te_dt,
            t0.elapsed().as_secs_f32()
        );
        let ref_ids_t = load_st_ids(&qr_p, "token_ids", device)?;
        let ref_ids = ref_ids_t.flatten_all()?.to_vec1::<u32>()?;
        let ref_map = load_st_map(&qr_p, device, te_dt)?;
        let ref_cond = ref_map
            .get("ref_cond")
            .context("missing ref_cond in qwen35_real_in")?;

        let t1 = Instant::now();
        let (got_ids, got_from_prompt) = te.encode_prompt_with_ids(prompt, device)?;
        println!(
            "Real Qwen3.5-9B encode_prompt in {:.2}s",
            t1.elapsed().as_secs_f32()
        );
        let exact_tok = got_ids == ref_ids;
        println!(
            "[Qwen35-9B.tokens] exact_match={exact_tok} got_len={} ref_len={}",
            got_ids.len(),
            ref_ids.len()
        );
        if !exact_tok {
            println!("  got_ids: {got_ids:?}");
            println!("  ref_ids: {ref_ids:?}");
        }
        let got_from_ref_ids = te.forward_ids(&ref_ids_t)?;
        report_diff("Qwen35-9B.forward(ref_ids)", &got_from_ref_ids, ref_cond)?;
        if exact_tok {
            report_diff("Qwen35-9B.encode(prompt)", &got_from_prompt, ref_cond)?;
        }
        drop(te);
        let _ = anima_models::cuda_mempool_trim(0);
    }

    // 3. Real MOSS-Image INT8+ConvRot DiT parity (BF16 on CUDA)
    let dit_in_p = parity_dir.join("dit_in.safetensors");
    if dit_in_p.exists() {
        let dit_dt = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };
        let dit_in = load_st_map(&dit_in_p, device, dit_dt)?;
        let x = dit_in.get("x").context("missing x in dit_in")?;
        let t = dit_in.get("t").context("missing t in dit_in")?;
        let ctx = dit_in.get("context").context("missing context in dit_in")?;
        let ref_out = dit_in.get("ref_out").context("missing ref_out in dit_in")?;
        let t0 = Instant::now();
        let dit = MossImageDiT::load(dit_path, &[], device, dit_dt, None)?;
        println!(
            "Loaded MossImageDiT ({} layers, {:?}) in {:.2}s",
            dit.total_block_count(),
            dit_dt,
            t0.elapsed().as_secs_f32()
        );
        let t1 = Instant::now();
        let got = dit.forward_image(x, t, ctx, &[])?;
        println!(
            "MossImageDiT single forward in {:.2}s",
            t1.elapsed().as_secs_f32()
        );
        report_diff("MossImageDiT.forward(INT8+ConvRot)", &got, ref_out)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dit_path = parse_arg(&args, "--dit")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                "/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin MOSS SFT 1.0 INT8.safetensors",
            )
        });
    let vae_path = parse_arg(&args, "--vae")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("/home/zkz098/ComfyUI/models/vae/flux2-vae_small.safetensors")
        });
    let te_path = parse_arg(&args, "--te").map(PathBuf::from);
    let out_path = parse_arg(&args, "--output")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("output_moss.png"));
    let width: usize = parse_arg(&args, "--width")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let height: usize = parse_arg(&args, "--height")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let steps: usize = parse_arg(&args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let cfg: f32 = parse_arg(&args, "--cfg")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);
    let shift: f32 = parse_arg(&args, "--shift")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5.0);
    let seed: u64 = parse_arg(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let prompt =
        parse_arg(&args, "--prompt").unwrap_or_else(|| "a serene anime landscape".to_string());
    let neg = parse_arg(&args, "--neg").unwrap_or_default();

    #[cfg(feature = "cuda")]
    let (device, dtype) = match Device::new_cuda(0) {
        Ok(d) => (d, DType::BF16),
        Err(_) => (Device::Cpu, DType::F32),
    };
    #[cfg(not(feature = "cuda"))]
    let (device, dtype) = (Device::Cpu, DType::F32);

    if let Some(pdir) = parse_arg(&args, "--parity-dir") {
        return run_parity(
            Path::new(&pdir),
            &dit_path,
            &vae_path,
            te_path.as_deref(),
            &prompt,
            &device,
        );
    }

    let (pos, neg_opt) = if let Some(tp) = te_path {
        let te_t0 = Instant::now();
        let te = Qwen35TextEncoder::load(&tp, None, &device, dtype)?;
        println!(
            "Loaded Qwen3.5-9B TE in {:.2}s",
            te_t0.elapsed().as_secs_f32()
        );
        let enc_t0 = Instant::now();
        let p = te.encode(&ParsedPrompt::plain(prompt), &device)?.remove(0);
        let n = te.encode(&ParsedPrompt::plain(neg), &device)?.remove(0);
        println!(
            "Encoded prompts in {:.2}s (pos={:?}, neg={:?})",
            enc_t0.elapsed().as_secs_f32(),
            p.embeds.dims(),
            n.embeds.dims()
        );
        drop(te);
        let _ = anima_models::cuda_mempool_trim(0);
        (p, Some(n))
    } else {
        println!("No --te provided; using synthetic conditioning [1, 16, 4096] for smoke test.");
        let p = ConditioningEntry::new(
            Tensor::randn(0.0f32, 0.5, (1, 16, 4096), &device)?.to_dtype(dtype)?,
        );
        let n = ConditioningEntry::new(Tensor::zeros((1, 16, 4096), dtype, &device)?);
        (p, Some(n))
    };

    let t0 = Instant::now();
    let dit = MossImageDiT::load(&dit_path, &[], &device, dtype, None)?;
    println!("Loaded MOSS DiT in {:.2}s", t0.elapsed().as_secs_f32());

    let fbcache = parse_arg(&args, "--fbcache")
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|&v| v > 0.0)
        .map(FBCacheConfig::new);
    let teacache = parse_arg(&args, "--teacache")
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|&v| v > 0.0)
        .map(TeaCacheConfig::identity);

    let opts = MossSamplerOptions {
        width,
        height,
        steps,
        cfg,
        shift,
        seed,
        sampler: SamplerKind::Euler,
        scheduler: SchedulerKind::Simple,
        slg_layer: Some(22),
        fbcache,
        teacache,
        denoise: 1.0,
        init_latent: None,
        noise_mask: None,
    };

    let latent = sample_moss_flow_matching(
        &dit,
        &pos,
        neg_opt.as_ref(),
        &opts,
        &device,
        dtype,
        |step, total, ips, _| {
            println!("  step {step}/{total} ({ips:.2} it/s)");
            true
        },
    )?;
    drop(dit);

    let vae = Flux2Vae::load(&vae_path, &device, DType::F32)?;
    let rgb = vae.decode(&latent.to_dtype(DType::F32)?, None)?;
    let flat = rgb
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    anyhow::ensure!(
        flat.iter().all(|v| v.is_finite()),
        "decoded image contains NaN/Inf"
    );
    save_image_tensor(&rgb, &out_path)?;
    println!("Saved {} ({width}x{height})", out_path.display());
    Ok(())
}
