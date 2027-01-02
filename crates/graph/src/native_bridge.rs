use anima_core::native::{
    NativeAutoEncoder, NativeConditioningEntry, NativeDenoiserModel, NativeLatentTensor,
};
use anima_core::{ConditioningEntry, ForwardHooks, LatentTensor, TilingConfig};
use anyhow::{Result, anyhow};

/// Import a Candle tensor (CPU or CUDA) into `anima_tensor::Tensor`.
/// On CUDA this is zero-copy with GPU-side event ordering.
pub fn candle_to_native_tensor(t: &candle_core::Tensor) -> Result<anima_tensor::Tensor> {
    if t.device().is_cuda() {
        let ctx = anima_models::common::native::default_cuda_ctx()?;
        anima_tensor::Tensor::from_candle(t, Some(&ctx))
            .map_err(|e| anyhow!("candle_to_native_tensor CUDA import failed: {e}"))
    } else {
        anima_tensor::Tensor::from_candle(t, None)
            .map_err(|e| anyhow!("candle_to_native_tensor CPU import failed: {e}"))
    }
}

/// Export an `anima_tensor::Tensor` back to `candle_core::Tensor` on `device`.
pub fn native_to_candle_tensor(
    t: &anima_tensor::Tensor,
    device: &candle_core::Device,
) -> Result<candle_core::Tensor> {
    t.to_candle(device)
        .map_err(|e| anyhow!("native_to_candle_tensor failed: {e}"))
}

/// Convert a Candle [`LatentTensor`] into a zero-Candle [`NativeLatentTensor`].
pub fn candle_to_native_latent(latent: &LatentTensor) -> Result<NativeLatentTensor> {
    let tensor = candle_to_native_tensor(&latent.tensor)?;
    let noise_mask = latent
        .noise_mask
        .as_ref()
        .map(candle_to_native_tensor)
        .transpose()?;
    Ok(NativeLatentTensor {
        tensor,
        channels: latent.channels,
        downscale_factor: latent.downscale_factor,
        noise_mask,
    })
}

/// Convert a zero-Candle [`NativeLatentTensor`] back into a Candle [`LatentTensor`].
pub fn native_to_candle_latent(
    latent: &NativeLatentTensor,
    device: &candle_core::Device,
) -> Result<LatentTensor> {
    let tensor = native_to_candle_tensor(&latent.tensor, device)?;
    let noise_mask = latent
        .noise_mask
        .as_ref()
        .map(|m| native_to_candle_tensor(m, device))
        .transpose()?;
    Ok(LatentTensor {
        tensor,
        channels: latent.channels,
        downscale_factor: latent.downscale_factor,
        noise_mask,
    })
}

/// Convert a Candle [`ConditioningEntry`] into a zero-Candle [`NativeConditioningEntry`].
pub fn candle_to_native_cond(entry: &ConditioningEntry) -> Result<NativeConditioningEntry> {
    let mut extra = std::collections::HashMap::with_capacity(entry.extra.len());
    for (k, v) in &entry.extra {
        extra.insert(k.clone(), candle_to_native_tensor(v)?);
    }
    Ok(NativeConditioningEntry {
        embeds: candle_to_native_tensor(&entry.embeds)?,
        t5xxl_ids: entry
            .t5xxl_ids
            .as_ref()
            .map(candle_to_native_tensor)
            .transpose()?,
        t5xxl_weights: entry
            .t5xxl_weights
            .as_ref()
            .map(candle_to_native_tensor)
            .transpose()?,
        pooled_output: entry
            .pooled_output
            .as_ref()
            .map(candle_to_native_tensor)
            .transpose()?,
        mask: entry
            .mask
            .as_ref()
            .map(candle_to_native_tensor)
            .transpose()?,
        timestep_range: entry.timestep_range,
        extra,
    })
}

/// Execute a single denoising step on a zero-Candle [`NativeDenoiserModel`]
/// from graph-level Candle tensors via zero-copy CUDA interop.
pub fn run_native_denoiser_step(
    model: &dyn NativeDenoiserModel,
    latent: &LatentTensor,
    timesteps: &[f32],
    conds: &[ConditioningEntry],
    hooks: &mut ForwardHooks,
    out_device: &candle_core::Device,
) -> Result<LatentTensor> {
    let n_latent = candle_to_native_tensor(&latent.tensor)?;
    let n_conds: Vec<NativeConditioningEntry> = conds
        .iter()
        .map(candle_to_native_cond)
        .collect::<Result<_>>()?;
    let n_out = model.forward(&n_latent, timesteps, &n_conds, hooks)?;
    let c_out = native_to_candle_tensor(&n_out, out_device)?;
    let mut out = LatentTensor::new(c_out, latent.channels, latent.downscale_factor);
    out.noise_mask = latent.noise_mask.clone();
    Ok(out)
}

/// Decode a Candle [`LatentTensor`] directly to packed RGB `u8` pixels via a zero-Candle [`NativeAutoEncoder`].
pub fn run_native_vae_decode_rgb_u8(
    vae: &dyn NativeAutoEncoder,
    latent: &LatentTensor,
    tiling: Option<TilingConfig>,
) -> Result<(usize, usize, Vec<u8>)> {
    let n_latent = candle_to_native_tensor(&latent.tensor)?;
    vae.decode_rgb_u8(&n_latent, tiling)
}

#[cfg(test)]
mod tests {
    use candle_core::{Device as CDevice, Tensor as CTensor};

    use super::*;

    #[test]
    fn native_bridge_roundtrip_gpu() -> Result<()> {
        let c_dev = CDevice::new_cuda(0)?;
        let vals: Vec<f32> = (0..(2 * 16 * 4 * 4))
            .map(|i| ((i * 17 + 3) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let ct = CTensor::from_vec(vals.clone(), (2, 16, 4, 4), &c_dev)?;
        let mask_vals: Vec<f32> = (0..(2 * 4 * 4)).map(|i| (i % 2) as f32).collect();
        let cm = CTensor::from_vec(mask_vals.clone(), (2, 1, 4, 4), &c_dev)?;
        let latent = LatentTensor::new(ct, 16, 8).with_noise_mask(cm);

        let n_latent = candle_to_native_latent(&latent)?;
        let round = native_to_candle_latent(&n_latent, &c_dev)?;
        assert_eq!(
            round.tensor.flatten_all()?.to_vec1::<f32>()?,
            vals,
            "GPU zero-copy latent roundtrip mismatch"
        );
        assert_eq!(
            round
                .noise_mask
                .as_ref()
                .expect("mask")
                .flatten_all()?
                .to_vec1::<f32>()?,
            mask_vals,
            "GPU zero-copy noise_mask roundtrip mismatch"
        );

        let ce_t = CTensor::from_vec(vec![0.25f32; 12], (1, 3, 4), &c_dev)?;
        let mut cond = ConditioningEntry::new(ce_t);
        cond.timestep_range = Some((0.1, 0.9));
        let n_cond = candle_to_native_cond(&cond)?;
        assert_eq!(n_cond.timestep_range, Some((0.1, 0.9)));
        let back = native_to_candle_tensor(&n_cond.embeds, &c_dev)?;
        assert_eq!(back.flatten_all()?.to_vec1::<f32>()?, vec![0.25f32; 12]);
        assert_eq!(round.channels, 16);
        assert_eq!(round.downscale_factor, 8);
        Ok(())
    }
}
