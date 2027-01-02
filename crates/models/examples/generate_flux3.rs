use std::path::PathBuf;

use anima_core::{AutoEncoder, ParsedPrompt, TextEncoder};
use anima_models::common::{CommonQwen3TextEncoder, Qwen3OutputMode, Qwen3PromptProfile};
use anima_models::flux3::{Flux3DiT, Flux3SamplerOptions, sample_flux3_flow_matching};
use anima_models::moss::Flux2Vae;
use anyhow::Result;
use candle_core::{DType, Device};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dit_path = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("flux3.safetensors"),
    );
    let te_path = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("qwen3_vl_4b.safetensors"),
    );
    let vae_path = PathBuf::from(
        args.get(3)
            .map(String::as_str)
            .unwrap_or("flux2-vae_small.safetensors"),
    );
    let tok_dir = PathBuf::from(args.get(4).map(String::as_str).unwrap_or("tokenizers"));
    let prompt = args
        .get(5)
        .map(String::as_str)
        .unwrap_or("a cinematic photo of a cat");
    let out_path = PathBuf::from(
        args.get(6)
            .map(String::as_str)
            .unwrap_or("output_flux3.png"),
    );

    let device = Device::cuda_if_available(0)?;
    let dtype = if device.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };

    let te = CommonQwen3TextEncoder::load_with_options(
        &te_path,
        Some(&tok_dir),
        Qwen3OutputMode::MultiLayerConcat(vec![4, 8, 12, 16, 20, 24, 28, 32]),
        Qwen3PromptProfile::Flux3,
        &device,
        dtype,
        None,
    )?;
    let pos = te.encode(&ParsedPrompt::plain(prompt), &device)?.remove(0);
    let neg = te.encode(&ParsedPrompt::plain(""), &device)?.remove(0);
    drop(te);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let dit = Flux3DiT::load(&dit_path, &[], &device, dtype, None)?;
    let opts = Flux3SamplerOptions {
        steps: if dit.is_flow_map() { 8 } else { 28 },
        cfg: if dit.is_flow_map() { 1.0 } else { 4.0 },
        ..Flux3SamplerOptions::default()
    };
    let latent = sample_flux3_flow_matching(
        &dit,
        &pos,
        (opts.cfg > 1.0 + 1e-4).then_some(&neg),
        &opts,
        &device,
        dtype,
        |step, total, ips, _| {
            println!("step {step}/{total} ({ips:.2} it/s)");
            true
        },
    )?;
    drop(dit);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let vae = Flux2Vae::load(&vae_path, &device, dtype)?;
    let rgb = vae
        .decode(&latent.to_dtype(dtype)?, None)?
        .to_dtype(DType::F32)?;
    let (_b, h, w, _c) = rgb.dims4()?;
    let data = rgb.flatten_all()?.to_vec1::<f32>()?;
    let bytes: Vec<u8> = data
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    image::save_buffer(
        &out_path,
        &bytes,
        w as u32,
        h as u32,
        image::ColorType::Rgb8,
    )?;
    println!("saved {}", out_path.display());
    Ok(())
}
