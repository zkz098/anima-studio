use std::path::PathBuf;

use anima_core::{AutoEncoder, ParsedPrompt, TextEncoder};
use anima_models::common::{CommonQwen3TextEncoder, Flux1Vae, Qwen3OutputMode, Qwen3PromptProfile};
use anima_models::zimage::{ZImageDiT, ZImageSamplerOptions, sample_zimage_flow_matching};
use anyhow::Result;
use candle_core::{DType, Device};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dit_path = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("z_image_turbo_nvfp4.safetensors"),
    );
    let te_path = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("qwen3_4b.safetensors"),
    );
    let vae_path = PathBuf::from(args.get(3).map(String::as_str).unwrap_or("ae.safetensors"));
    let tok_dir = PathBuf::from(args.get(4).map(String::as_str).unwrap_or("tokenizers"));
    let prompt = args
        .get(5)
        .map(String::as_str)
        .unwrap_or("a cinematic photo of a cat");
    let out_path = PathBuf::from(
        args.get(6)
            .map(String::as_str)
            .unwrap_or("output_zimage.png"),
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
        Qwen3OutputMode::HiddenLayer(-2),
        Qwen3PromptProfile::ZImage { thinking: true },
        &device,
        dtype,
        None,
    )?;
    let pos = te.encode(&ParsedPrompt::plain(prompt), &device)?.remove(0);
    drop(te);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let dit = ZImageDiT::load(&dit_path, &[], &device, dtype, None)?;
    let opts = ZImageSamplerOptions::default();
    let latent =
        sample_zimage_flow_matching(&dit, &pos, None, &opts, &device, dtype, |s, t, ips, _| {
            println!("step {s}/{t} ({ips:.2} it/s)");
            true
        })?;
    drop(dit);
    anima_models::release_gpu_scratch();
    let _ = anima_models::cuda_mempool_trim(0);

    let vae = Flux1Vae::load(&vae_path, &device, dtype)?;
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
