use anima_core::native::NativeConditioningEntry;
use anima_tensor::{DType, Device, Tensor};
use anyhow::Result;

use super::AnimaTokenizer;
use super::dit::native_dit::NativeAnimaDiT;
use crate::common::native::{
    NativeQwen3TextEncoder, NativeSamplerOptions, native_cfg_blend, native_integrate_flow_matching,
    prepare_native_flow_init,
};

/// Encode a raw prompt string for Anima using the dual Qwen3 + T5-XXL tokenizer
/// (`AnimaTokenizer`) and `NativeQwen3TextEncoder::encode_token_ids`, returning
/// a `NativeConditioningEntry` populated with `embeds`, `t5xxl_ids`, and
/// `t5xxl_weights`.
///
/// Single source of truth shared by `anima-graph` nodes, CLI examples, and
/// calibration tools so Qwen3 chat-template formatting and emphasis weights
/// never drift across entry points.
pub fn encode_anima_prompt(
    te: &NativeQwen3TextEncoder,
    tokenizer: &AnimaTokenizer,
    prompt: &str,
    device: &Device,
) -> Result<NativeConditioningEntry> {
    let (qwen_ids, t5_ids, t5_weights) = tokenizer.encode(prompt)?;
    let embeds = te.encode_token_ids(&qwen_ids, device)?;
    let mut entry = NativeConditioningEntry::new(embeds);
    entry.t5xxl_ids = Some(Tensor::from_slice(&t5_ids, (t5_ids.len(),), &Device::Cpu)?);
    entry.t5xxl_weights = Some(Tensor::from_slice(
        &t5_weights,
        (t5_weights.len(),),
        &Device::Cpu,
    )?);
    Ok(entry)
}

/// Run Anima flow-matching sampling with `NativeAnimaDiT`, enforcing
/// `LLMAdapter` conditioning preparation and cross-attention K/V run-cache
/// precomputation.
///
/// Returns the sampled 4D latent `[1, 16, lh, lw]`.
pub fn sample_anima_flow<F>(
    dit: &NativeAnimaDiT,
    positive: &NativeConditioningEntry,
    negative: Option<&NativeConditioningEntry>,
    opts: &NativeSamplerOptions,
    device: &Device,
    on_step: F,
) -> Result<Tensor>
where
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let lh = (opts.height / 8).max(1);
    let lw = (opts.width / 8).max(1);
    let (sigmas, x_init, blend, done) = prepare_native_flow_init(16, lh, lw, opts, device)?;
    if done {
        return Ok(x_init);
    }

    let pos_ctx = dit.prepare_conditioning(positive, device)?;
    let neg_ctx = negative
        .map(|n| dit.prepare_conditioning(n, device))
        .transpose()?;
    let use_cfg = neg_ctx.is_some() && (opts.cfg - 1.0).abs() > 1e-4;

    let pos_cache = dit.prepare_run_cache(1, 1, lh, lw, None, Some(&pos_ctx), device)?;
    let neg_cache = if use_cfg {
        neg_ctx
            .as_ref()
            .map(|nc| dit.prepare_run_cache(1, 1, lh, lw, None, Some(nc), device))
            .transpose()?
    } else {
        None
    };

    native_integrate_flow_matching(
        x_init,
        &sigmas,
        opts.sampler,
        blend.as_ref(),
        |x_cur, sigma_val, _| {
            let x5 = x_cur.to_dtype(DType::BF16)?.unsqueeze(2)?;
            let v_pos = dit
                .forward_video_cached(&x5, &[sigma_val], &pos_ctx, &pos_cache)?
                .squeeze(2)?;
            if use_cfg
                && let Some(neg_c) = &neg_ctx
                && let Some(nc) = &neg_cache
            {
                let v_neg = dit
                    .forward_video_cached(&x5, &[sigma_val], neg_c, nc)?
                    .squeeze(2)?;
                return native_cfg_blend(&v_pos, &v_neg, opts.cfg);
            }
            Ok(v_pos.to_dtype(DType::F32)?)
        },
        on_step,
    )
}
