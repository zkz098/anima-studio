use std::path::Path;
use std::sync::{Arc, RwLock};

use anima_core::TilingConfig;
use anima_core::native::{NativeAutoEncoder, NativeConditioningEntry, NativeLatentTensor};
use anima_models::anima::dit::native_dit::NativeAnimaDiT;
use anima_models::common::native::{
    NativeFlux1VaeDecoder, NativeQwen3TextEncoder, NativeSamplerOptions, native_cfg_blend,
    native_integrate_flow_matching, prepare_native_flow_init,
};
use anima_models::common::{Qwen3OutputMode, Qwen3PromptProfile};
use anima_models::flux3::native_dit::NativeFlux3DiT;
use anima_models::moss::native_dit::NativeMossImageDiT;
use anima_models::zimage::native_dit::NativeZImageDiT;
use anima_tensor::{DType, Device, Tensor};
use anima_weights::{ModelArchitecture, inspect_safetensors};
use anyhow::Result;

fn find_next_sigma(sigmas: &[f32], cur: f32) -> f32 {
    let mut best_i = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &s) in sigmas.iter().enumerate() {
        let d = (s - cur).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    sigmas[(best_i + 1).min(sigmas.len() - 1)]
}

/// Cached zero-Candle text encoder handle covering Qwen3/Qwen3-VL and Qwen3.5.
#[derive(Clone)]
pub enum LoadedNativeTe {
    Qwen3(Arc<RwLock<NativeQwen3TextEncoder>>),
    Qwen35(Arc<RwLock<anima_models::moss::NativeQwen35TextEncoder>>),
}

/// Zero-Candle loaded DiT handle wrapping any of the four native architectures.
#[derive(Clone)]
pub enum LoadedNativeDit {
    ZImage(Arc<RwLock<NativeZImageDiT>>),
    Flux3(Arc<RwLock<NativeFlux3DiT>>),
    Moss(Arc<RwLock<NativeMossImageDiT>>),
    Anima(Arc<RwLock<NativeAnimaDiT>>),
}

impl LoadedNativeDit {
    pub fn name(&self) -> &str {
        match self {
            Self::ZImage(_) => "z-image",
            Self::Flux3(_) => "flux3-image-klein",
            Self::Moss(_) => "moss-image",
            Self::Anima(_) => "anima-dit",
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::ZImage(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            Self::Flux3(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            Self::Moss(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            Self::Anima(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
        }
    }

    pub fn move_to_device(&self, dev: &Device) -> Result<()> {
        match self {
            Self::ZImage(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(dev),
            Self::Flux3(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(dev),
            Self::Moss(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(dev),
            Self::Anima(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(dev),
        }
    }
}

/// Run zero-Candle Z-Image sampling directly on `anima-tensor`.
pub fn execute_native_zimage_ksampler(
    dit_lock: &Arc<RwLock<NativeZImageDiT>>,
    positive: &NativeConditioningEntry,
    negative: Option<&NativeConditioningEntry>,
    opts: &NativeSamplerOptions,
    device: &Device,
) -> Result<NativeLatentTensor> {
    let dit = dit_lock.read().unwrap_or_else(|e| e.into_inner());
    let lh = (opts.height / 8).max(1);
    let lw = (opts.width / 8).max(1);
    let (sigmas, x_init, masked_blend, done) = prepare_native_flow_init(16, lh, lw, opts, device)?;
    if done {
        return Ok(NativeLatentTensor::new(x_init, 16, 8));
    }
    let pos_ctx = positive.embeds.to_device(device)?.to_dtype(DType::BF16)?;
    let neg_ctx = negative
        .map(|n| n.embeds.to_device(device)?.to_dtype(DType::BF16))
        .transpose()?;
    let use_cfg = neg_ctx.is_some() && (opts.cfg - 1.0).abs() > 1e-4;
    let pos_prep = dit.prepare_cap(&pos_ctx)?;
    let neg_prep = if use_cfg {
        neg_ctx.as_ref().map(|c| dit.prepare_cap(c)).transpose()?
    } else {
        None
    };
    let latent = native_integrate_flow_matching(
        x_init,
        &sigmas,
        opts.sampler,
        masked_blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x_bf = x_cur.to_dtype(DType::BF16)?;
            let v_pos = dit.forward_zimage_prepared(&x_bf, &[sigma_val], &pos_prep)?;
            if use_cfg && let Some(neg_p) = &neg_prep {
                let v_neg = dit.forward_zimage_prepared(&x_bf, &[sigma_val], neg_p)?;
                return native_cfg_blend(&v_pos, &v_neg, opts.cfg);
            }
            Ok(v_pos.to_dtype(DType::F32)?)
        },
        |_, _, _, _| true,
    )?;
    Ok(NativeLatentTensor::new(latent, 16, 8))
}

/// Run zero-Candle FLUX 3 sampling directly on `anima-tensor`.
pub fn execute_native_flux3_ksampler(
    dit_lock: &Arc<RwLock<NativeFlux3DiT>>,
    positive: &NativeConditioningEntry,
    negative: Option<&NativeConditioningEntry>,
    opts: &NativeSamplerOptions,
    device: &Device,
) -> Result<NativeLatentTensor> {
    let dit = dit_lock.read().unwrap_or_else(|e| e.into_inner());
    let channels = dit.config.in_channels;
    let lh = (opts.height / 16).max(1);
    let lw = (opts.width / 16).max(1);
    let (sigmas, x_init, masked_blend, done) =
        prepare_native_flow_init(channels, lh, lw, opts, device)?;
    if done {
        return Ok(NativeLatentTensor::new(x_init, channels, 16));
    }
    let pos_ctx = positive.embeds.to_device(device)?.to_dtype(DType::BF16)?;
    let neg_ctx = negative
        .map(|n| n.embeds.to_device(device)?.to_dtype(DType::BF16))
        .transpose()?;
    let refs: Vec<Tensor> = opts
        .ref_latents
        .iter()
        .map(|r| r.to_device(device)?.to_dtype(DType::BF16))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let use_cfg = neg_ctx.is_some() && (opts.cfg - 1.0).abs() > 1e-4;
    let prep_pos = (!dit.config.flow_map)
        .then(|| dit.preprocess_conds(&pos_ctx, &refs, None))
        .transpose()?;
    let prep_neg = if !dit.config.flow_map && use_cfg {
        neg_ctx
            .as_ref()
            .map(|c| dit.preprocess_conds(c, &refs, None))
            .transpose()?
    } else {
        None
    };
    let sigmas_ref = sigmas.clone();
    let latent = native_integrate_flow_matching(
        x_init,
        &sigmas,
        opts.sampler,
        masked_blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x_bf = x_cur.to_dtype(DType::BF16)?;
            let target = dit
                .config
                .flow_map
                .then_some([find_next_sigma(&sigmas_ref, sigma_val)]);
            let t_slice = target.as_ref().map(|a| &a[..]);
            let v_pos = dit.forward_flux3(
                &x_bf,
                &[sigma_val],
                t_slice,
                &pos_ctx,
                &refs,
                prep_pos.as_ref(),
            )?;
            if use_cfg && let Some(neg_c) = &neg_ctx {
                let v_neg = dit.forward_flux3(
                    &x_bf,
                    &[sigma_val],
                    t_slice,
                    neg_c,
                    &refs,
                    prep_neg.as_ref(),
                )?;
                return native_cfg_blend(&v_pos, &v_neg, opts.cfg);
            }
            Ok(v_pos.to_dtype(DType::F32)?)
        },
        |_, _, _, _| true,
    )?;
    Ok(NativeLatentTensor::new(latent, channels, 16))
}

/// Run zero-Candle MOSS-Image sampling directly on `anima-tensor`.
pub fn execute_native_moss_ksampler(
    dit_lock: &Arc<RwLock<NativeMossImageDiT>>,
    positive: &NativeConditioningEntry,
    negative: Option<&NativeConditioningEntry>,
    opts: &NativeSamplerOptions,
    device: &Device,
) -> Result<NativeLatentTensor> {
    let dit = dit_lock.read().unwrap_or_else(|e| e.into_inner());
    let channels = dit.config.latent_channels;
    let lh = (opts.height / 16).max(1);
    let lw = (opts.width / 16).max(1);
    let (sigmas, x_init, masked_blend, done) =
        prepare_native_flow_init(channels, lh, lw, opts, device)?;
    if done {
        return Ok(NativeLatentTensor::new(x_init, channels, 16));
    }
    let pos_ctx = positive.embeds.to_device(device)?.to_dtype(DType::BF16)?;
    let neg_ctx = negative
        .map(|n| n.embeds.to_device(device)?.to_dtype(DType::BF16))
        .transpose()?;
    let use_cfg = neg_ctx.is_some() && (opts.cfg - 1.0).abs() > 1e-4;
    let latent = native_integrate_flow_matching(
        x_init,
        &sigmas,
        opts.sampler,
        masked_blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x_bf = x_cur.to_dtype(DType::BF16)?;
            let v_pos = dit.forward_image(&x_bf, &[sigma_val], &pos_ctx, &opts.skip_layers)?;
            if use_cfg && let Some(neg_c) = &neg_ctx {
                let v_neg = dit.forward_image(&x_bf, &[sigma_val], neg_c, &opts.skip_layers)?;
                return native_cfg_blend(&v_pos, &v_neg, opts.cfg);
            }
            Ok(v_pos.to_dtype(DType::F32)?)
        },
        |_, _, _, _| true,
    )?;
    Ok(NativeLatentTensor::new(latent, channels, 16))
}

/// Decode a zero-Candle [`NativeLatentTensor`] directly to packed RGB `u8` pixels.
pub fn execute_native_vae_decode(
    vae: &dyn NativeAutoEncoder,
    latent: &NativeLatentTensor,
    tiling: Option<TilingConfig>,
) -> Result<(usize, usize, Vec<u8>)> {
    vae.decode_rgb_u8(&latent.tensor, tiling)
}

impl super::ModelPool {
    /// Load (or fetch from 1-slot cache) a zero-Candle DiT directly into `anima-tensor`.
    pub fn get_or_load_native_dit(
        &self,
        path: &Path,
        device: &Device,
        dtype: DType,
    ) -> Result<LoadedNativeDit> {
        let mut slot = self.native_dit.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_path, cached)) = slot.as_ref()
            && cached_path == path
        {
            return Ok(cached.clone());
        }
        *slot = None;
        let arch = inspect_safetensors(path, "diffusion_models")
            .map(|i| i.architecture)
            .unwrap_or(ModelArchitecture::AnimaDiT);
        let dit = match arch {
            ModelArchitecture::MossImageDiT => LoadedNativeDit::Moss(Arc::new(RwLock::new(
                NativeMossImageDiT::load(path, device, dtype, None)?,
            ))),
            ModelArchitecture::Flux3DiT => LoadedNativeDit::Flux3(Arc::new(RwLock::new(
                NativeFlux3DiT::load(path, device, dtype, None)?,
            ))),
            ModelArchitecture::ZImageDiT => LoadedNativeDit::ZImage(Arc::new(RwLock::new(
                NativeZImageDiT::load(path, device, dtype, None)?,
            ))),
            _ => LoadedNativeDit::Anima(Arc::new(RwLock::new(NativeAnimaDiT::load(
                path, device, dtype, None,
            )?))),
        };
        *slot = Some((path.to_path_buf(), dit.clone()));
        Ok(dit)
    }

    /// Load (or fetch from 1-slot cache) a zero-Candle VAE decoder (FLUX.1/Z-Image or FLUX.2/MOSS).
    pub fn get_or_load_native_vae(
        &self,
        path: &Path,
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<dyn NativeAutoEncoder>> {
        let mut slot = self.native_vae.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_path, cached)) = slot.as_ref()
            && cached_path == path
        {
            return Ok(Arc::clone(cached));
        }
        *slot = None;
        let arch = inspect_safetensors(path, "vae")
            .map(|i| i.architecture)
            .unwrap_or(ModelArchitecture::Flux1Vae);
        let vae: Arc<dyn NativeAutoEncoder> = match arch {
            ModelArchitecture::Flux2Vae => Arc::new(
                anima_models::moss::NativeFlux2VaeDecoder::load(path, device, dtype)?,
            ),
            ModelArchitecture::Wan21Vae => Arc::new(
                anima_models::anima::NativeWan21VaeDecoder::load(path, device, dtype)?,
            ),
            _ => Arc::new(NativeFlux1VaeDecoder::load(path, device, dtype)?),
        };
        *slot = Some((path.to_path_buf(), Arc::clone(&vae)));
        Ok(vae)
    }

    /// Load (or fetch from 1-slot cache) a zero-Candle Qwen3/Qwen3-VL or Qwen3.5 text encoder.
    pub fn get_or_load_native_te(
        &self,
        path: &Path,
        tok_dir: &Path,
        output_mode: Qwen3OutputMode,
        prompt_profile: Qwen3PromptProfile,
        device: &Device,
        dtype: DType,
    ) -> Result<LoadedNativeTe> {
        let mut slot = self.native_te.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_path, cached)) = slot.as_ref()
            && cached_path == path
        {
            return Ok(cached.clone());
        }
        *slot = None;
        let arch = inspect_safetensors(path, "text_encoders")
            .map(|i| i.architecture)
            .unwrap_or(ModelArchitecture::Qwen3TextEncoder);
        let te = match arch {
            ModelArchitecture::Qwen35TextEncoder => LoadedNativeTe::Qwen35(Arc::new(RwLock::new(
                anima_models::moss::NativeQwen35TextEncoder::load(
                    path,
                    tok_dir.exists().then_some(tok_dir),
                    device,
                    dtype,
                )?,
            ))),
            _ => LoadedNativeTe::Qwen3(Arc::new(RwLock::new(NativeQwen3TextEncoder::load(
                path,
                tok_dir,
                output_mode,
                prompt_profile,
                device,
                dtype,
            )?))),
        };
        *slot = Some((path.to_path_buf(), te.clone()));
        Ok(te)
    }

    /// Drop cached zero-Candle DiT, VAE, and TE handles.
    pub fn clear_native_cache(&self) {
        *self.native_dit.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.native_vae.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.native_te.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use anima_models::common::SchedulerKind;
    use anima_models::common::native::{
        NativeFlux1VaeDecoder, NativeSamplerKind, default_cuda_device,
    };
    use anima_models::zimage::ZImageConfig;
    use anima_tensor::{DType, WeightStore};

    use super::*;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 23 + 5) % 97) as f32 / 97.0 - 0.5) * scale + bias)
            .collect()
    }

    /// Write a minimal valid safetensors file without pulling `safetensors` into `anima-graph`.
    fn write_safetensors_f32(path: &std::path::Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (i, (name, shape, vals)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let nbytes = vals.len() * 4;
            let end = offset + nbytes;
            let shape_s = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{offset},{end}]}}"
            ));
            offset = end;
        }
        header.push('}');
        let hdr_bytes = header.as_bytes();
        let mut buf = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr_bytes);
        for (_, _, vals) in tensors {
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, buf).expect("write safetensors");
    }

    fn push_t(
        raw: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
        name: &str,
        shape: Vec<usize>,
        seed: usize,
        scale: f32,
        bias: f32,
    ) {
        let n: usize = shape.iter().product();
        raw.push((name.to_string(), shape, det(n, seed, scale, bias)));
    }

    fn push_z_blk(
        raw: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
        p: &str,
        cfg: &ZImageConfig,
        with_mod: bool,
        seed: usize,
    ) {
        let (d, ffn, hd) = (cfg.dim, cfg.ffn_hidden_dim, cfg.head_dim());
        for (i, (sub, shape, sc, b)) in [
            ("attention.qkv.weight", vec![3 * d, d], 0.1, 0.0),
            ("attention.out.weight", vec![d, d], 0.1, 0.0),
            ("attention.q_norm.weight", vec![hd], 0.2, 1.0),
            ("attention.k_norm.weight", vec![hd], 0.2, 1.0),
            ("feed_forward.w1.weight", vec![ffn, d], 0.1, 0.0),
            ("feed_forward.w2.weight", vec![d, ffn], 0.1, 0.0),
            ("feed_forward.w3.weight", vec![ffn, d], 0.1, 0.0),
            ("attention_norm1.weight", vec![d], 0.2, 1.0),
            ("attention_norm2.weight", vec![d], 0.2, 1.0),
            ("ffn_norm1.weight", vec![d], 0.2, 1.0),
            ("ffn_norm2.weight", vec![d], 0.2, 1.0),
        ]
        .into_iter()
        .enumerate()
        {
            push_t(raw, &format!("{p}.{sub}"), shape, seed + i, sc, b);
        }
        if with_mod {
            let mod_in = d.min(256);
            push_t(
                raw,
                &format!("{p}.adaLN_modulation.0.weight"),
                vec![4 * d, mod_in],
                seed + 20,
                0.1,
                0.0,
            );
            push_t(
                raw,
                &format!("{p}.adaLN_modulation.0.bias"),
                vec![4 * d],
                seed + 21,
                0.05,
                0.0,
            );
        }
    }

    fn push_conv(
        raw: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
        p: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
        seed: usize,
    ) {
        push_t(
            raw,
            &format!("{p}.weight"),
            vec![out_c, in_c, k, k],
            seed,
            0.08,
            0.0,
        );
        push_t(raw, &format!("{p}.bias"), vec![out_c], seed + 1, 0.02, 0.0);
    }

    fn push_gn(raw: &mut Vec<(String, Vec<usize>, Vec<f32>)>, p: &str, c: usize, seed: usize) {
        push_t(raw, &format!("{p}.weight"), vec![c], seed, 0.2, 1.0);
        push_t(raw, &format!("{p}.bias"), vec![c], seed + 1, 0.05, 0.0);
    }

    fn push_res(
        raw: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
        p: &str,
        in_c: usize,
        out_c: usize,
        seed: usize,
    ) {
        push_gn(raw, &format!("{p}.norm1"), in_c, seed);
        push_conv(raw, &format!("{p}.conv1"), out_c, in_c, 3, seed + 2);
        push_gn(raw, &format!("{p}.norm2"), out_c, seed + 4);
        push_conv(raw, &format!("{p}.conv2"), out_c, out_c, 3, seed + 6);
        if in_c != out_c {
            push_conv(raw, &format!("{p}.nin_shortcut"), out_c, in_c, 1, seed + 8);
        }
    }

    #[test]
    fn native_zimage_sample_and_vae_decode_e2e_gpu() -> Result<()> {
        let dev = default_cuda_device()?;
        let cfg = ZImageConfig {
            dim: 128,
            n_layers: 1,
            n_refiner_layers: 1,
            n_heads: 1,
            n_kv_heads: 1,
            ffn_hidden_dim: 256,
            cap_feat_dim: 64,
            in_channels: 16,
            patch_size: 2,
            pad_tokens_multiple: Some(32),
        };
        let (d, p2c) = (cfg.dim, cfg.patch_size * cfg.patch_size * cfg.in_channels);
        let mut z_raw = Vec::new();
        push_t(&mut z_raw, "x_embedder.weight", vec![d, p2c], 1, 0.1, 0.0);
        push_t(&mut z_raw, "x_embedder.bias", vec![d], 2, 0.05, 0.0);
        push_t(
            &mut z_raw,
            "cap_embedder.0.weight",
            vec![cfg.cap_feat_dim],
            3,
            0.2,
            1.0,
        );
        push_t(
            &mut z_raw,
            "cap_embedder.1.weight",
            vec![d, cfg.cap_feat_dim],
            4,
            0.1,
            0.0,
        );
        push_t(&mut z_raw, "cap_embedder.1.bias", vec![d], 5, 0.05, 0.0);
        push_t(
            &mut z_raw,
            "t_embedder.mlp.0.weight",
            vec![d, 256],
            6,
            0.1,
            0.0,
        );
        push_t(&mut z_raw, "t_embedder.mlp.0.bias", vec![d], 7, 0.05, 0.0);
        push_t(
            &mut z_raw,
            "t_embedder.mlp.2.weight",
            vec![d, d],
            8,
            0.1,
            0.0,
        );
        push_t(&mut z_raw, "t_embedder.mlp.2.bias", vec![d], 9, 0.05, 0.0);
        push_t(&mut z_raw, "x_pad_token", vec![1, d], 10, 0.05, 0.0);
        push_t(&mut z_raw, "cap_pad_token", vec![1, d], 11, 0.05, 0.0);
        push_z_blk(&mut z_raw, "context_refiner.0", &cfg, false, 20);
        push_z_blk(&mut z_raw, "noise_refiner.0", &cfg, true, 50);
        push_z_blk(&mut z_raw, "layers.0", &cfg, true, 80);
        push_t(
            &mut z_raw,
            "final_layer.adaLN_modulation.1.weight",
            vec![d, d],
            120,
            0.1,
            0.0,
        );
        push_t(
            &mut z_raw,
            "final_layer.adaLN_modulation.1.bias",
            vec![d],
            121,
            0.05,
            0.0,
        );
        push_t(
            &mut z_raw,
            "final_layer.linear.weight",
            vec![p2c, d],
            122,
            0.1,
            0.0,
        );
        push_t(
            &mut z_raw,
            "final_layer.linear.bias",
            vec![p2c],
            123,
            0.05,
            0.0,
        );

        let ch = 32usize;
        let z_ch = 16usize;
        let mut v_raw = Vec::new();
        push_conv(&mut v_raw, "decoder.conv_in", 2 * ch, z_ch, 3, 1);
        push_res(&mut v_raw, "decoder.mid.block_1", 2 * ch, 2 * ch, 5);
        push_gn(&mut v_raw, "decoder.mid.attn_1.norm", 2 * ch, 15);
        for (i, n) in ["q", "k", "v", "proj_out"].into_iter().enumerate() {
            push_conv(
                &mut v_raw,
                &format!("decoder.mid.attn_1.{n}"),
                2 * ch,
                2 * ch,
                1,
                17 + i * 2,
            );
        }
        push_res(&mut v_raw, "decoder.mid.block_2", 2 * ch, 2 * ch, 25);
        push_res(&mut v_raw, "decoder.up.1.block.0", 2 * ch, 2 * ch, 35);
        push_res(&mut v_raw, "decoder.up.1.block.1", 2 * ch, 2 * ch, 45);
        push_conv(
            &mut v_raw,
            "decoder.up.1.upsample.conv",
            2 * ch,
            2 * ch,
            3,
            55,
        );
        push_res(&mut v_raw, "decoder.up.0.block.0", 2 * ch, ch, 60);
        push_res(&mut v_raw, "decoder.up.0.block.1", ch, ch, 70);
        push_gn(&mut v_raw, "decoder.norm_out", ch, 80);
        push_conv(&mut v_raw, "decoder.conv_out", 3, ch, 3, 82);

        let pid = std::process::id();
        let dit_path = std::env::temp_dir().join(format!("anima_e2e_dit_{pid}.safetensors"));
        let vae_path = std::env::temp_dir().join(format!("anima_e2e_vae_{pid}.safetensors"));
        write_safetensors_f32(&dit_path, &z_raw);
        write_safetensors_f32(&vae_path, &v_raw);

        let dit_store = Arc::new(WeightStore::from_safetensors_file(
            &dit_path,
            DType::BF16,
            &dev,
        )?);
        let dit = Arc::new(RwLock::new(NativeZImageDiT::from_var_prefix(
            cfg,
            &dit_store.var_prefix(),
        )?));
        let vae_store = Arc::new(WeightStore::from_safetensors_file(
            &vae_path,
            DType::BF16,
            &dev,
        )?);
        let vae =
            NativeFlux1VaeDecoder::from_var_prefix(&vae_store.var_prefix(), ch, &[1, 2], 1, z_ch)?;

        let pos = NativeConditioningEntry::new(
            Tensor::from_slice(&det(5 * 64, 200, 0.5, 0.0), (1, 5, 64), &dev)?
                .to_dtype(DType::BF16)?,
        );
        let neg = NativeConditioningEntry::new(
            Tensor::from_slice(&det(5 * 64, 201, 0.5, 0.0), (1, 5, 64), &dev)?
                .to_dtype(DType::BF16)?,
        );

        for sampler in [NativeSamplerKind::Euler, NativeSamplerKind::DpmPlusPlus2M] {
            let opts = NativeSamplerOptions {
                width: 32,
                height: 32,
                steps: 3,
                cfg: 2.0,
                shift: 3.0,
                seed: 42,
                sampler,
                scheduler: SchedulerKind::Simple,
                ..Default::default()
            };
            let latent = execute_native_zimage_ksampler(&dit, &pos, Some(&neg), &opts, &dev)?;
            assert_eq!(latent.tensor.dims(), &[1, 16, 4, 4]);
            let vals = latent.tensor.to_vec1::<f32>()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite latent for {sampler:?}"
            );
            let (w, h, rgb) = execute_native_vae_decode(&vae, &latent, None)?;
            assert_eq!((w, h, rgb.len()), (8, 8, 8 * 8 * 3));
        }

        let _ = std::fs::remove_file(&dit_path);
        let _ = std::fs::remove_file(&vae_path);
        Ok(())
    }
}
