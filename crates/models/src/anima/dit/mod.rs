mod adaln;
mod attention;
mod block;
mod calibrate;
mod final_layer;
mod loader;
#[cfg(feature = "cuda")]
pub mod native_block;
#[cfg(feature = "cuda")]
pub mod native_dit;
mod offload;

use anima_core::{ConditioningEntry, DenoiserModel, ForwardHooks};
use anima_weights::AnimaModelMeta;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Linear, Module, RmsNorm};

use self::block::{DiTBlock, TimestepEmbedding, apply_linear_nd};
use self::final_layer::FinalLayer;
use self::offload::{OffloadBlock, alloc_uninit_slab};
use crate::anima::llm_adapter::{LLMAdapter, LLMAdapterConfig};
use crate::common::VideoRopePosition3DEmb;

#[derive(Debug, Clone)]
pub struct AnimaConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_spatial: usize,
    pub patch_temporal: usize,
    pub concat_padding_mask: bool,
    pub model_channels: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub crossattn_emb_channels: usize,
    pub adaln_lora_dim: usize,
    pub rope_h_extrapolation_ratio: f64,
    pub rope_w_extrapolation_ratio: f64,
    pub rope_t_extrapolation_ratio: f64,
    pub rope_enable_fps_modulation: bool,
    pub adapter: LLMAdapterConfig,
}

impl Default for AnimaConfig {
    fn default() -> Self {
        Self {
            in_channels: 16,
            out_channels: 16,
            patch_spatial: 2,
            patch_temporal: 1,
            concat_padding_mask: true,
            model_channels: 2048,
            num_blocks: 28,
            num_heads: 16,
            mlp_ratio: 4.0,
            crossattn_emb_channels: 1024,
            adaln_lora_dim: 256,
            rope_h_extrapolation_ratio: 4.0,
            rope_w_extrapolation_ratio: 4.0,
            rope_t_extrapolation_ratio: 1.0,
            rope_enable_fps_modulation: true,
            adapter: LLMAdapterConfig::default(),
        }
    }
}

impl AnimaConfig {
    /// Construct an `AnimaConfig` directly from inspected safetensors metadata
    /// (supports both 28-block 2B and 40-block 2.9B Anima checkpoints).
    pub fn from_anima_meta(meta: &AnimaModelMeta) -> Self {
        Self {
            in_channels: meta.in_channels,
            out_channels: meta.out_channels,
            model_channels: meta.model_channels,
            num_blocks: meta.num_blocks,
            num_heads: meta.num_heads,
            ..Self::default()
        }
    }
}

/// Precomputed per-run GPU constants reused across every denoising step
/// (required for zero-allocation CUDA Graph capture & replay).
#[derive(Debug, Clone)]
pub struct DiTRunCache {
    pub rope: (Tensor, Tensor),
    pub padding_mask: Option<Tensor>,
    pub sin_freqs: Tensor,
    pub cross_kv: Vec<(Tensor, Tensor)>,
}

impl DiTRunCache {
    /// Derive a `B=1` run cache by slicing batch index 0 from a `B=2` cache
    /// (shares `rope` and `sin_freqs` with zero extra VRAM).
    pub fn slice_batch0(&self) -> Result<Self> {
        let padding_mask = match &self.padding_mask {
            Some(m) => Some(m.narrow(0, 0, 1)?.contiguous()?),
            None => None,
        };
        let mut cross_kv = Vec::with_capacity(self.cross_kv.len());
        for (k, v) in &self.cross_kv {
            cross_kv.push((
                k.narrow(0, 0, 1)?.contiguous()?,
                v.narrow(0, 0, 1)?.contiguous()?,
            ));
        }
        Ok(Self {
            rope: self.rope.clone(),
            padding_mask,
            sin_freqs: self.sin_freqs.clone(),
            cross_kv,
        })
    }
}

/// Candle port of `Anima(MiniTrainDIT)` from ComfyUI.
#[derive(Debug, Clone)]
pub struct AnimaDiT {
    cfg: AnimaConfig,
    x_embedder: Linear,
    t_embedder: TimestepEmbedding,
    t_embedding_norm: RmsNorm,
    pos_embedder: VideoRopePosition3DEmb,
    // NOTE: Must be declared before `blocks` and `offload_blocks` so Rust unregisters pinned
    // host memory before dropping CPU block tensor storages.
    pinned_regs: Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
    offload_blocks: Vec<OffloadBlock>,
    slab_max_u8: usize,
    slab_max_bf16: usize,
    blocks: Vec<DiTBlock>,
    final_layer: FinalLayer,
    llm_adapter: LLMAdapter,
    resident_blocks: usize,
    compute_device: Device,
}

#[allow(clippy::too_many_arguments)]
fn run_block_step(
    block: &DiTBlock,
    block_idx: usize,
    hidden: Tensor,
    pending: &mut Option<(Tensor, Tensor)>,
    use_cuda_fused: bool,
    t_emb_silu: &Tensor,
    adaln_lora: &Tensor,
    crossattn_emb: &Tensor,
    cache: &DiTRunCache,
) -> Result<Tensor> {
    if use_cuda_fused {
        let prev_ref = pending.as_ref().map(|(y, m)| (y, m));
        let (x_next, mlp_out, mod_mlp) = block.forward_cuda_pipelined(
            hidden,
            prev_ref,
            t_emb_silu,
            adaln_lora,
            crossattn_emb,
            cache.cross_kv.get(block_idx),
            &cache.rope,
        )?;
        *pending = Some((mlp_out, mod_mlp));
        Ok(x_next)
    } else {
        block.forward(
            hidden,
            t_emb_silu,
            adaln_lora,
            crossattn_emb,
            cache.cross_kv.get(block_idx),
            &cache.rope,
        )
    }
}

fn flush_pending_gate(hidden: Tensor, pending: Option<(Tensor, Tensor)>) -> Result<Tensor> {
    if let Some((mlp_out, mod_mlp)) = pending {
        anima_cuda_ops::fused_residual_gate_packed_bf16(&hidden, &mlp_out, &mod_mlp)
    } else {
        Ok(hidden)
    }
}

impl AnimaDiT {
    pub fn preprocess_conditioning(
        &self,
        entry: &ConditioningEntry,
        device: &Device,
        dtype: DType,
    ) -> anyhow::Result<Tensor> {
        let embeds = entry.embeds.to_device(device)?.to_dtype(dtype)?;
        if let Some(ref ids) = entry.t5xxl_ids {
            let ids = ids.to_device(device)?;
            let weights = match entry.t5xxl_weights {
                Some(ref w) => Some(w.to_device(device)?.to_dtype(dtype)?),
                None => None,
            };
            Ok(self
                .llm_adapter
                .preprocess_text_embeds(&embeds, &ids, weights.as_ref())?)
        } else {
            Ok(embeds)
        }
    }

    fn patchify_and_embed(&self, x: &Tensor) -> Result<(Tensor, usize, usize, usize)> {
        let (b, c, t, h, w) = x.dims5()?;
        let pt = self.cfg.patch_temporal;
        let ps = self.cfg.patch_spatial;
        if t % pt != 0 || h % ps != 0 || w % ps != 0 {
            candle_core::bail!(
                "latent dims ({t}, {h}, {w}) must be divisible by patch size ({pt}, {ps}, {ps})"
            );
        }
        let tp = t / pt;
        let hp = h / ps;
        let wp = w / ps;

        // Rearrange: b c (tp pt) (hp ps) (wp ps) -> b tp hp wp (c pt ps ps)
        let x = x
            .reshape(&[b, c, tp, pt, hp, ps, wp, ps])?
            .permute([0, 2, 4, 6, 1, 3, 5, 7])?
            .contiguous()?
            .reshape((b, tp, hp, wp, c * pt * ps * ps))?;
        let emb = apply_linear_nd(&self.x_embedder, &x)?;
        Ok((emb, tp, hp, wp))
    }

    fn unpatchify(
        &self,
        x: &Tensor,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
    ) -> Result<Tensor> {
        let (b, tp, hp, wp, _) = x.dims5()?;
        let pt = self.cfg.patch_temporal;
        let ps = self.cfg.patch_spatial;
        let c = self.cfg.out_channels;

        // Rearrange: b tp hp wp (ps ps pt c) -> b c (tp pt) (hp ps) (wp ps)
        // Matches predict2.py `unpatchify` pattern: `B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)`
        let out = x
            .reshape(&[b, tp, hp, wp, ps, ps, pt, c])?
            .permute([0, 7, 1, 6, 2, 4, 3, 5])?
            .contiguous()?
            .reshape((b, c, tp * pt, hp * ps, wp * ps))?;
        out.narrow(2, 0, orig_t)?
            .narrow(3, 0, orig_h)?
            .narrow(4, 0, orig_w)
    }

    /// Precompute RoPE tables, padding mask, sinusoidal frequency vector, and
    /// (optionally) cross-attention K/V projections once on GPU before the denoising loop.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_run_cache(
        &self,
        batch: usize,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
        fps: Option<f64>,
        crossattn_emb: Option<&Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<DiTRunCache> {
        let pt = self.cfg.patch_temporal;
        let ps = self.cfg.patch_spatial;
        let tp = orig_t / pt;
        let hp = orig_h / ps;
        let wp = orig_w / ps;

        let rope = self
            .pos_embedder
            .generate_cos_sin(tp, hp, wp, fps, device, dtype)?;
        let padding_mask = if self.cfg.concat_padding_mask {
            Some(Tensor::zeros(
                (batch, 1, orig_t, orig_h, orig_w),
                dtype,
                device,
            )?)
        } else {
            None
        };

        let half_dim = self.cfg.model_channels / 2;
        let log_10000 = -(10000.0f64.ln());
        let freqs: Vec<f32> = (0..half_dim)
            .map(|i| (log_10000 * (i as f64 / half_dim as f64)).exp() as f32)
            .collect();
        let sin_freqs = Tensor::from_vec(freqs, (1, half_dim), device)?;

        let cross_kv = match crossattn_emb {
            Some(ctx) => {
                let mut kvs = Vec::with_capacity(self.blocks.len());
                for (i, block) in self.blocks.iter().enumerate() {
                    if !device.is_cuda() || i < self.resident_blocks {
                        kvs.push(block.cross_attn.precompute_kv_bshd(ctx)?);
                    } else {
                        kvs.push(block.cross_attn.precompute_kv_bshd_from_cpu(ctx, device)?);
                    }
                }
                kvs
            }
            None => Vec::new(),
        };

        Ok(DiTRunCache {
            rope,
            padding_mask,
            sin_freqs,
            cross_kv,
        })
    }

    fn embed_inputs_and_timesteps(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let x_in = match &cache.padding_mask {
            Some(mask) => Tensor::cat(&[x, mask], 1)?,
            None => x.clone(),
        };
        let (mut hidden, _tp, _hp, _wp) = self.patchify_and_embed(&x_in)?;

        let ts_2d = match timesteps.rank() {
            1 => timesteps.unsqueeze(1)?,
            2 => timesteps.clone(),
            r => candle_core::bail!("expected timesteps rank 1 or 2, got {r}"),
        };
        let (tb, tt) = ts_2d.dims2()?;
        let flat = ts_2d.flatten_all()?.to_dtype(DType::F32)?;
        let args = flat.unsqueeze(1)?.broadcast_mul(&cache.sin_freqs)?;
        let t_sin = Tensor::cat(&[&args.cos()?, &args.sin()?], 1)?
            .reshape((tb, tt, self.cfg.model_channels))?
            .to_dtype(hidden.dtype())?;
        let (t_emb, adaln_lora) = self.t_embedder.forward(&t_sin)?;
        let t_emb_silu = self.t_embedding_norm.forward(&t_emb)?.silu()?;

        if hidden.dtype() == DType::F16 {
            hidden = hidden.to_dtype(DType::F32)?;
        }

        Ok((hidden, t_emb_silu, adaln_lora))
    }

    /// TeaCache stage 1 (CUDA-Graph safe): patchify + timestep embedding + Block 0 SA AdaLN input.
    /// Returns `(h_in, mod_inp_b1, t_emb_silu, adaln_lora)` where `mod_inp_b1` is always `B=1`
    /// (identical across cond/uncond before Cross-Attention).
    pub fn forward_video_teacache_head_cached(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (hidden, t_emb_silu, adaln_lora) =
            self.embed_inputs_and_timesteps(x, timesteps, cache)?;
        let b = hidden.dim(0)?;
        let mod_inp_b1 = if b > 1 {
            let x_b1 = hidden.narrow(0, 0, 1)?.contiguous()?;
            let emb_b1 = if t_emb_silu.dim(0)? > 1 {
                t_emb_silu.narrow(0, 0, 1)?.contiguous()?
            } else {
                t_emb_silu.clone()
            };
            let lora_b1 = if adaln_lora.dim(0)? > 1 {
                adaln_lora.narrow(0, 0, 1)?.contiguous()?
            } else {
                adaln_lora.clone()
            };
            self.blocks[0].compute_sa_modulated_input(&x_b1, &emb_b1, &lora_b1)?
        } else {
            self.blocks[0].compute_sa_modulated_input(&hidden, &t_emb_silu, &adaln_lora)?
        };
        Ok((hidden, mod_inp_b1, t_emb_silu, adaln_lora))
    }

    /// FBCache stage 1 (CUDA-Graph safe): patchify + timestep embedding + block 0.
    /// Returns `(h0, r0, t_emb_silu, adaln_lora)` where `r0 = h0 - h_in`.
    pub fn forward_video_head_cached(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        _crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (hidden, t_emb_silu, adaln_lora) =
            self.embed_inputs_and_timesteps(x, timesteps, cache)?;

        let h0 = self.blocks[0].forward(
            hidden.clone(),
            &t_emb_silu,
            &adaln_lora,
            _crossattn_emb,
            cache.cross_kv.first(),
            &cache.rope,
        )?;
        let r0 = (&h0 - &hidden)?;
        Ok((h0, r0, t_emb_silu, adaln_lora))
    }

    fn prefetch_offload_slot(
        &self,
        off_idx: usize,
        slot: usize,
        slots: &[(Tensor, Tensor); 2],
        split: usize,
        gpu: &Device,
    ) -> Result<Option<DiTBlock>> {
        let direct = match &self.offload_blocks[off_idx] {
            OffloadBlock::Packed(pb) => {
                let has_u8 = pb.u8_slab.elem_count() > 0;
                if has_u8 {
                    anima_cuda_ops::copy_h2d_slot_async_into(
                        slot,
                        true,
                        &slots[slot].0,
                        &pb.u8_slab,
                    )?;
                }
                anima_cuda_ops::copy_h2d_slot_async_into(
                    slot,
                    !has_u8,
                    &slots[slot].1,
                    &pb.bf16_slab,
                )?;
                None
            }
            OffloadBlock::Direct => Some(self.blocks[split + off_idx].clone_to_gpu_async(gpu)?),
        };
        anima_cuda_ops::copy_stream_commit()?;
        Ok(direct)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_body_packed_offload(
        &self,
        mut hidden: Tensor,
        mut pending: Option<(Tensor, Tensor)>,
        split: usize,
        use_cuda_fused: bool,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        let gpu = &self.compute_device;
        let n_offload = self.blocks.len() - split;
        let slots: [(Tensor, Tensor); 2] = [
            (
                alloc_uninit_slab(DType::U8, self.slab_max_u8, gpu)?,
                alloc_uninit_slab(DType::BF16, self.slab_max_bf16, gpu)?,
            ),
            (
                alloc_uninit_slab(DType::U8, self.slab_max_u8, gpu)?,
                alloc_uninit_slab(DType::BF16, self.slab_max_bf16, gpu)?,
            ),
        ];
        anima_cuda_ops::slot_mark_done(0, gpu)?;
        anima_cuda_ops::slot_mark_done(1, gpu)?;

        let mut direct_cur = self.prefetch_offload_slot(0, 0, &slots, split, gpu)?;
        anima_cuda_ops::copy_stream_wait(gpu)?;

        for off_idx in 0..n_offload {
            let slot = off_idx & 1;
            if matches!(self.offload_blocks[off_idx], OffloadBlock::Direct) {
                gpu.synchronize()?;
            }
            let direct_next = if off_idx + 1 < n_offload {
                self.prefetch_offload_slot(off_idx + 1, slot ^ 1, &slots, split, gpu)?
            } else {
                None
            };
            let cur_gpu = match (direct_cur.take(), &self.offload_blocks[off_idx]) {
                (Some(d_blk), _) => d_blk,
                (None, OffloadBlock::Packed(pb)) => {
                    DiTBlock::from_slab_views(&pb.layout, &slots[slot].0, &slots[slot].1)?
                }
                (None, OffloadBlock::Direct) => unreachable!(),
            };
            hidden = run_block_step(
                &cur_gpu,
                split + off_idx,
                hidden,
                &mut pending,
                use_cuda_fused,
                t_emb_silu,
                adaln_lora,
                crossattn_emb,
                cache,
            )?;
            drop(cur_gpu);
            anima_cuda_ops::slot_mark_done(slot, gpu)?;
            if off_idx + 1 < n_offload {
                anima_cuda_ops::copy_stream_wait(gpu)?;
            }
            direct_cur = direct_next;
        }
        anima_cuda_ops::clear_nvfp4_delayed_amax_cache();
        flush_pending_gate(hidden, pending)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_body_direct_offload(
        &self,
        mut hidden: Tensor,
        mut pending: Option<(Tensor, Tensor)>,
        split: usize,
        use_cuda_fused: bool,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        let gpu = &self.compute_device;
        let mut cur_gpu = self.blocks[split].clone_to_gpu_async(gpu)?;
        anima_cuda_ops::copy_stream_commit()?;
        anima_cuda_ops::copy_stream_wait(gpu)?;
        for i in split..self.blocks.len() {
            let next_gpu = if let Some(nb) = self.blocks.get(i + 1) {
                let pref = nb.clone_to_gpu_async(gpu)?;
                anima_cuda_ops::copy_stream_commit()?;
                Some(pref)
            } else {
                None
            };
            hidden = run_block_step(
                &cur_gpu,
                i,
                hidden,
                &mut pending,
                use_cuda_fused,
                t_emb_silu,
                adaln_lora,
                crossattn_emb,
                cache,
            )?;
            if next_gpu.is_some() {
                anima_cuda_ops::copy_stream_wait(gpu)?;
            }
            drop(cur_gpu);
            match next_gpu {
                Some(pref) => cur_gpu = pref,
                None => break,
            }
        }
        flush_pending_gate(hidden, pending)
    }

    fn forward_video_body_from_cached(
        &self,
        start_block: usize,
        h_start: &Tensor,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        let mut hidden = h_start.clone();
        let use_cuda_fused = anima_cuda_ops::cuda_available()
            && hidden.device().is_cuda()
            && hidden.dtype() == DType::BF16
            && t_emb_silu.dtype() == DType::BF16;

        let split = if !self.compute_device.is_cuda() || self.resident_blocks >= self.blocks.len() {
            self.blocks.len()
        } else {
            self.resident_blocks.max(1).min(self.blocks.len())
        };

        let mut pending: Option<(Tensor, Tensor)> = None;
        for (i, block) in self.blocks.iter().enumerate().take(split).skip(start_block) {
            hidden = run_block_step(
                block,
                i,
                hidden,
                &mut pending,
                use_cuda_fused,
                t_emb_silu,
                adaln_lora,
                crossattn_emb,
                cache,
            )?;
        }

        if split >= self.blocks.len() {
            return flush_pending_gate(hidden, pending);
        }

        let n_offload = self.blocks.len() - split;
        if !self.offload_blocks.is_empty() && self.offload_blocks.len() == n_offload {
            return self.forward_body_packed_offload(
                hidden,
                pending,
                split,
                use_cuda_fused,
                t_emb_silu,
                adaln_lora,
                crossattn_emb,
                cache,
            );
        }
        self.forward_body_direct_offload(
            hidden,
            pending,
            split,
            use_cuda_fused,
            t_emb_silu,
            adaln_lora,
            crossattn_emb,
            cache,
        )
    }

    /// TeaCache stage 2: run all blocks `0..num_blocks` with full cross-block fusion.
    pub fn forward_video_all_blocks_cached(
        &self,
        h_in: &Tensor,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        self.forward_video_body_from_cached(0, h_in, t_emb_silu, adaln_lora, crossattn_emb, cache)
    }

    /// FBCache stage 2: run blocks `1..num_blocks`.
    /// Uses cross-block `ResidualGate + AdaLN` fusion on CUDA BF16 so each block boundary
    /// avoids 1 full activation global memory round-trip.
    pub fn forward_video_body_cached(
        &self,
        h0: &Tensor,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        self.forward_video_body_from_cached(1, h0, t_emb_silu, adaln_lora, crossattn_emb, cache)
    }

    /// FBCache stage 3 (CUDA-Graph safe): final AdaLN projection + unpatchify.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_video_tail_cached(
        &self,
        h_last: &Tensor,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        compute_dtype: DType,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
    ) -> Result<Tensor> {
        let out =
            self.final_layer
                .forward(&h_last.to_dtype(compute_dtype)?, t_emb_silu, adaln_lora)?;
        self.unpatchify(&out, orig_t, orig_h, orig_w)
    }

    /// Zero-host-allocation forward pass using precomputed `DiTRunCache`
    /// and already-adapted `crossattn_emb`. Safe for CUDA Graph capture & replay.
    pub fn forward_video_cached(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        let (_b, _c, orig_t, orig_h, orig_w) = x.dims5()?;
        let compute_dtype = crossattn_emb.dtype();
        let (hidden, t_emb_silu, adaln_lora) =
            self.embed_inputs_and_timesteps(x, timesteps, cache)?;
        let h_last = self.forward_video_all_blocks_cached(
            &hidden,
            &t_emb_silu,
            &adaln_lora,
            crossattn_emb,
            cache,
        )?;
        self.forward_video_tail_cached(
            &h_last,
            &t_emb_silu,
            &adaln_lora,
            compute_dtype,
            orig_t,
            orig_h,
            orig_w,
        )
    }

    pub fn forward_video(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        context: &Tensor,
        t5xxl_ids: Option<&Tensor>,
        t5xxl_weights: Option<&Tensor>,
        fps: Option<f64>,
    ) -> Result<Tensor> {
        let (b, _c, orig_t, orig_h, orig_w) = x.dims5()?;
        let compute_dtype = context.dtype();

        let crossattn_emb = match t5xxl_ids {
            Some(ids) => self
                .llm_adapter
                .preprocess_text_embeds(context, ids, t5xxl_weights)?,
            None => context.clone(),
        };

        let cache = self.prepare_run_cache(
            b,
            orig_t,
            orig_h,
            orig_w,
            fps,
            None,
            x.device(),
            compute_dtype,
        )?;
        self.forward_video_cached(x, timesteps, &crossattn_emb, &cache)
    }

    pub fn config(&self) -> &AnimaConfig {
        &self.cfg
    }
}

impl DenoiserModel for AnimaDiT {
    fn name(&self) -> &str {
        "anima-dit"
    }

    fn forward(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        cond: &[ConditioningEntry],
        _hooks: &mut ForwardHooks,
    ) -> anyhow::Result<Tensor> {
        let entry = cond
            .first()
            .ok_or_else(|| anyhow::anyhow!("AnimaDiT requires at least one conditioning entry"))?;

        // Support both 4D [B, C, H, W] and 5D [B, C, T, H, W] latents cleanly.
        let (x_5d, was_4d) = match latent.rank() {
            4 => (latent.unsqueeze(2)?, true),
            5 => (latent.clone(), false),
            r => anyhow::bail!("expected latent rank 4 or 5, got {r}"),
        };

        let out = self.forward_video(
            &x_5d,
            timestep,
            &entry.embeds,
            entry.t5xxl_ids.as_ref(),
            entry.t5xxl_weights.as_ref(),
            None,
        )?;
        if was_4d { Ok(out.squeeze(2)?) } else { Ok(out) }
    }
}
