use std::collections::HashMap;
use std::str::FromStr;
use std::sync::{Arc, RwLock};

use anima_core::{ConditioningEntry, LatentTensor, ServerEvent, Value};
use anima_models::anima::{FBCacheConfig, SamplerKind, TeaCacheConfig};
use anima_models::common::{Flux2LatentFormat, SchedulerKind};
use anima_models::moss::{MossImageDiT, MossSamplerOptions, sample_moss_flow_matching};
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};

use super::nodes::{drain_preview_events, tensor_to_rgb_image};
use crate::registry::ExecutionContext;

fn parse_moss_opts(
    params: &HashMap<String, serde_json::Value>,
    pixel_w: usize,
    pixel_h: usize,
    seed: u64,
    latent_in: &LatentTensor,
    batch_idx: usize,
    use_init: bool,
) -> Result<MossSamplerOptions> {
    let slg_raw = params
        .get("slg_layer")
        .and_then(|v| v.as_i64())
        .unwrap_or(22);
    let slg_layer = (slg_raw >= 0).then_some(slg_raw as usize);
    let steps = params.get("steps").and_then(|v| v.as_u64()).unwrap_or(28) as usize;
    let cfg = params.get("cfg").and_then(|v| v.as_f64()).unwrap_or(3.0) as f32;
    let shift = params.get("shift").and_then(|v| v.as_f64()).unwrap_or(5.0) as f32;
    let denoise = params
        .get("denoise")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0) as f32;
    let sampler = params
        .get("sampler_name")
        .and_then(|v| v.as_str())
        .and_then(|s| SamplerKind::from_str(s).ok())
        .unwrap_or(SamplerKind::Euler);
    let scheduler = params
        .get("scheduler")
        .and_then(|v| v.as_str())
        .and_then(|s| SchedulerKind::from_str(s).ok())
        .unwrap_or_default();
    let init_latent = use_init
        .then(|| latent_in.tensor.narrow(0, batch_idx, 1))
        .transpose()?;
    let noise_mask = if use_init {
        latent_in
            .noise_mask
            .as_ref()
            .map(|m| {
                let idx = if m.dims()[0] > batch_idx {
                    batch_idx
                } else {
                    0
                };
                m.narrow(0, idx, 1)
            })
            .transpose()?
    } else {
        None
    };
    let fbcache_threshold = params
        .get("fbcache_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let fbcache = (fbcache_threshold > 0.0).then(|| FBCacheConfig::new(fbcache_threshold));
    let teacache_threshold = params
        .get("teacache_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let teacache = (teacache_threshold > 0.0).then(|| TeaCacheConfig::identity(teacache_threshold));
    Ok(MossSamplerOptions {
        width: pixel_w,
        height: pixel_h,
        steps: steps.max(1),
        cfg,
        shift,
        seed,
        sampler,
        scheduler,
        slg_layer,
        fbcache,
        teacache,
        denoise,
        init_latent,
        noise_mask,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_moss_ksampler(
    ctx: &ExecutionContext<'_>,
    moss_lock: &Arc<RwLock<MossImageDiT>>,
    positive: &ConditioningEntry,
    negative: Option<&ConditioningEntry>,
    latent_in: &LatentTensor,
    params: &HashMap<String, serde_json::Value>,
    batch_size: usize,
    pixel_w: usize,
    pixel_h: usize,
    device: &Device,
    dtype: DType,
) -> Result<HashMap<String, Value>> {
    let moss_guard = moss_lock.read().unwrap_or_else(|e| e.into_inner());
    let moss = &*moss_guard;
    let flux_fmt = Flux2LatentFormat;
    let base_seed = params.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
    let denoise = params
        .get("denoise")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0) as f32;
    let use_init =
        latent_in.channels == 128 && (denoise < 1.0 - 1e-6 || latent_in.noise_mask.is_some());

    let (preview_tx, preview_rx) = std::sync::mpsc::sync_channel::<Tensor>(1);
    let (result_tx, result_rx) = std::sync::mpsc::channel::<(usize, usize, Arc<Vec<u8>>)>();
    let preview_worker = std::thread::spawn(move || {
        while let Ok(rgb_t) = preview_rx.recv() {
            if let Ok(rgb) = tensor_to_rgb_image(&rgb_t) {
                let (w, h) = (rgb.width() as usize, rgb.height() as usize);
                let _ = result_tx.send((w, h, Arc::new(rgb.into_raw())));
            }
        }
    });

    let mut batch_outputs = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        if ctx.is_cancelled() {
            break;
        }
        let opts = parse_moss_opts(
            params,
            pixel_w,
            pixel_h,
            base_seed.wrapping_add(b as u64),
            latent_in,
            b,
            use_init,
        )?;
        let sample = sample_moss_flow_matching(
            moss,
            positive,
            negative,
            &opts,
            device,
            dtype,
            |step, total, it_per_sec, x| {
                ctx.emit_event(ServerEvent::StepProgress {
                    job_id: ctx.job_id.to_string(),
                    node_id: ctx.node_id.to_string(),
                    step,
                    total_steps: total,
                    it_per_sec,
                });
                drain_preview_events(ctx, &result_rx);
                if (step % 2 == 0 || step == total)
                    && let Ok(rgb_t) = flux_fmt.latent_to_rgb_preview(x)
                {
                    let _ = preview_tx.try_send(rgb_t);
                }
                !ctx.is_cancelled()
            },
        );
        match sample {
            Ok(t) => batch_outputs.push(t),
            Err(err) => {
                drop(preview_tx);
                let _ = preview_worker.join();
                drain_preview_events(ctx, &result_rx);
                return Err(err);
            }
        }
    }
    drop(preview_tx);
    let _ = preview_worker.join();
    drain_preview_events(ctx, &result_rx);
    if batch_outputs.is_empty() {
        bail!("sampling cancelled before producing any latent");
    }
    let sampled = if batch_outputs.len() == 1 {
        batch_outputs.remove(0)
    } else {
        let refs: Vec<&Tensor> = batch_outputs.iter().collect();
        Tensor::cat(&refs, 0)?
    };
    Ok(HashMap::from([(
        "latent".into(),
        Value::Latent(Arc::new(LatentTensor::new(sampled, 128, 16))),
    )]))
}
