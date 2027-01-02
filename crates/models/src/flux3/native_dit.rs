use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::dit::Flux3Config;
use super::native_block::{
    NativeFlux3Block, NativeFlux3FinalLayer, NativeFlux3MlpEmbedder, NativeFlux3ModOut,
    NativeFlux3Modulation,
};
use crate::common::native::{NativeLinearLayer, native_embed_nd_rope, native_timestep_embedding};

const IMAGE_ROPE_SCALE: f32 = 0.5;
const AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
const ROPE_THETA: f64 = 10_000.0;

/// Precomputed early-block states for text and reference images (zero-Candle).
#[derive(Clone)]
pub struct NativeFlux3PreparedConds {
    pub txt_states: Tensor,
    pub ref_states: Option<Tensor>,
    pub ref_shapes: Vec<(usize, usize)>,
}

fn image_pos_ids(h: usize, w: usize, index: f32) -> Vec<f32> {
    let mut ids = Vec::with_capacity(h * w * 4);
    for r in 0..h {
        let rf = r as f32 * IMAGE_ROPE_SCALE;
        for c in 0..w {
            ids.push(0.0);
            ids.push(rf);
            ids.push(c as f32 * IMAGE_ROPE_SCALE);
            ids.push(index);
        }
    }
    ids
}

fn text_pos_ids(len: usize) -> Vec<f32> {
    let mut ids = Vec::with_capacity(len * 4);
    for i in 0..len {
        ids.push(0.0);
        ids.push(0.0);
        ids.push(0.0);
        ids.push(i as f32);
    }
    ids
}

fn rope_from_flat_ids(flat: &[f32], n_tokens: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    native_embed_nd_rope(flat, 1, n_tokens, &AXES_DIMS, ROPE_THETA, device)
}

fn load_blocks(
    vb: &VarPrefix,
    sub: &str,
    count: usize,
    cfg: &Flux3Config,
    quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
    prefix: &str,
) -> Result<Vec<NativeFlux3Block>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(NativeFlux3Block::load_with_quant(
            &vb.pp(format!("{sub}.{i}")),
            cfg,
            quant,
            &format!("{prefix}{sub}.{i}."),
        )?);
    }
    Ok(out)
}

fn repeat_batch(t: &Tensor, batch: usize) -> Result<Tensor> {
    if t.dims()[0] == batch {
        return Ok(t.clone());
    }
    if t.dims()[0] != 1 {
        bail!("cannot repeat batch from {} to {batch}", t.dims()[0]);
    }
    let refs: Vec<&Tensor> = std::iter::repeat_n(t, batch).collect();
    Ok(Tensor::cat(&refs, 0)?)
}

/// Full zero-Candle FLUX 3 Image Klein DiT running 100% on `anima-tensor` + `anima_cuda_ops::native`.
pub struct NativeFlux3DiT {
    pub config: Flux3Config,
    emb_in_image: NativeLinearLayer,
    emb_in_image_cond: NativeLinearLayer,
    txt_in: NativeLinearLayer,
    time_in: NativeFlux3MlpEmbedder,
    ref_time_in: Option<NativeFlux3MlpEmbedder>,
    early_mod_image: NativeFlux3Modulation,
    early_mod_image_cond: NativeFlux3Modulation,
    early_mod_txt: NativeFlux3Modulation,
    single_mod_image: NativeFlux3Modulation,
    single_mod_image_cond: NativeFlux3Modulation,
    single_mod_txt: NativeFlux3Modulation,
    blocks_image: Vec<NativeFlux3Block>,
    blocks_image_cond: Vec<NativeFlux3Block>,
    blocks_txt: Vec<NativeFlux3Block>,
    single_blocks: Vec<NativeFlux3Block>,
    final_layer: NativeFlux3FinalLayer,
    resident_blocks: usize,
}

impl NativeFlux3DiT {
    pub fn from_var_prefix(cfg: Flux3Config, vb: &VarPrefix) -> Result<Self> {
        Self::from_var_prefix_with_quant(cfg, vb, None, "")
    }

    pub fn from_var_prefix_with_quant(
        cfg: Flux3Config,
        vb: &VarPrefix,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let axes_sum: usize = AXES_DIMS.iter().sum();
        if head_dim != axes_sum {
            bail!("NativeFlux3DiT expects head_dim == {axes_sum}, got {head_dim}");
        }
        let h = cfg.hidden_size;
        let ref_time_in = if cfg.flow_map {
            Some(NativeFlux3MlpEmbedder::load(
                &vb.pp("ref_time_in"),
                cfg.timestep_channels,
                h,
            )?)
        } else {
            None
        };
        let total = cfg.depth_single_blocks;
        Ok(Self {
            emb_in_image: NativeLinearLayer::load_dense(
                &vb.pp("emb_in.image"),
                cfg.in_channels,
                h,
                false,
            )?,
            emb_in_image_cond: NativeLinearLayer::load_dense(
                &vb.pp("emb_in.image_cond"),
                cfg.in_channels,
                h,
                false,
            )?,
            txt_in: NativeLinearLayer::load_dense(&vb.pp("txt_in"), cfg.txt_in_dim, h, false)?,
            time_in: NativeFlux3MlpEmbedder::load(&vb.pp("time_in"), cfg.timestep_channels, h)?,
            ref_time_in,
            early_mod_image: NativeFlux3Modulation::load(
                &vb.pp("early_stream_modulations.image"),
                h,
            )?,
            early_mod_image_cond: NativeFlux3Modulation::load(
                &vb.pp("early_stream_modulations.image_cond"),
                h,
            )?,
            early_mod_txt: NativeFlux3Modulation::load(&vb.pp("early_stream_modulations.txt"), h)?,
            single_mod_image: NativeFlux3Modulation::load(
                &vb.pp("single_stream_modulations.image"),
                h,
            )?,
            single_mod_image_cond: NativeFlux3Modulation::load(
                &vb.pp("single_stream_modulations.image_cond"),
                h,
            )?,
            single_mod_txt: NativeFlux3Modulation::load(
                &vb.pp("single_stream_modulations.txt"),
                h,
            )?,
            blocks_image: load_blocks(
                vb,
                "content_mode_blocks.image",
                cfg.depth,
                &cfg,
                quant,
                prefix,
            )?,
            blocks_image_cond: load_blocks(
                vb,
                "content_mode_blocks.image_cond",
                cfg.depth,
                &cfg,
                quant,
                prefix,
            )?,
            blocks_txt: load_blocks(vb, "txt_mode_blocks", cfg.depth, &cfg, quant, prefix)?,
            single_blocks: load_blocks(
                vb,
                "single_blocks",
                cfg.depth_single_blocks,
                &cfg,
                quant,
                prefix,
            )?,
            final_layer: NativeFlux3FinalLayer::load(
                &vb.pp("final_layer.image"),
                h,
                cfg.in_channels,
            )?,
            config: cfg,
            resident_blocks: total,
        })
    }

    pub fn load(
        path: &std::path::Path,
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let info = anima_weights::inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != anima_weights::ModelArchitecture::Flux3DiT {
            bail!(
                "expected Flux3DiT checkpoint at {}, got {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .flux3_meta
            .ok_or_else(|| anyhow::anyhow!("Flux3DiT checkpoint missing flux3_meta"))?;
        let cfg = Flux3Config {
            hidden_size: meta.hidden_size,
            num_heads: meta.num_heads,
            depth: meta.depth,
            depth_single_blocks: meta.depth_single_blocks,
            fused_qkv: meta.fused_qkv,
            flow_map: meta.flow_map,
            ..Flux3Config::default()
        };
        let ckpt =
            crate::common::native::load_native_checkpoint(path, device, dtype, resident_blocks)?;
        let root = ckpt.var_prefix().pp(meta.prefix.trim_end_matches('.'));
        let mut dit =
            Self::from_var_prefix_with_quant(cfg, &root, Some(&ckpt.quant_layers), &meta.prefix)?;
        if let Some(keep) = resident_blocks {
            dit.set_resident_blocks(keep);
        }
        Ok(dit)
    }

    pub fn set_resident_blocks(&mut self, count: usize) {
        self.resident_blocks = count.min(self.single_blocks.len());
    }

    pub fn preprocess_conds(
        &self,
        context: &Tensor,
        ref_latents: &[Tensor],
        vec_target: Option<&Tensor>,
    ) -> Result<NativeFlux3PreparedConds> {
        let dev = context.device();
        let zero_emb = native_timestep_embedding(
            &[0.0f32],
            self.config.timestep_channels,
            10_000.0,
            1000.0,
            &dev,
            DType::BF16,
        )?;
        let mut vec = self.time_in.forward(&zero_emb)?;
        if let Some(vt) = vec_target {
            vec = vec.broadcast_add(vt)?;
        }

        let ctx_bf = if context.dtype() == DType::BF16 {
            context.clone()
        } else {
            context.to_dtype(DType::BF16)?
        };
        let mut txt = self.txt_in.forward(&ctx_bf)?;
        let txt_len = txt.dims()[1];
        let txt_mod = self.early_mod_txt.forward(&vec)?;
        let (txt_cos, txt_sin) = rope_from_flat_ids(&text_pos_ids(txt_len), txt_len, &dev)?;
        let txt_span = [(0, txt_len, &txt_mod)];
        for block in &self.blocks_txt {
            txt = block.forward(&txt, &txt_span, &txt_cos, &txt_sin)?;
        }

        let mut ref_shapes = Vec::with_capacity(ref_latents.len());
        let ref_states = if ref_latents.is_empty() {
            None
        } else {
            let mut flat_refs = Vec::with_capacity(ref_latents.len());
            let mut ref_ids = Vec::new();
            for (i, r) in ref_latents.iter().enumerate() {
                let (rb, rc, rh, rw) = r.dims4()?;
                ref_shapes.push((rh, rw));
                ref_ids.extend_from_slice(&image_pos_ids(rh, rw, -1.0 - (i as f32)));
                let r_bf = if r.dtype() == DType::BF16 {
                    r.clone()
                } else {
                    r.to_dtype(DType::BF16)?
                };
                flat_refs.push(
                    r_bf.reshape((rb, rc, rh * rw))?
                        .transpose(1, 2)?
                        .contiguous()?,
                );
            }
            let ref_refs: Vec<&Tensor> = flat_refs.iter().collect();
            let mut refs = self
                .emb_in_image_cond
                .forward(&Tensor::cat(&ref_refs, 1)?)?;
            let ref_len = refs.dims()[1];
            let ref_mod = self.early_mod_image_cond.forward(&vec)?;
            let (ref_cos, ref_sin) = rope_from_flat_ids(&ref_ids, ref_len, &dev)?;
            let ref_span = [(0, ref_len, &ref_mod)];
            for block in &self.blocks_image_cond {
                refs = block.forward(&refs, &ref_span, &ref_cos, &ref_sin)?;
            }
            Some(refs)
        };

        Ok(NativeFlux3PreparedConds {
            txt_states: txt,
            ref_states,
            ref_shapes,
        })
    }

    pub fn forward_flux3(
        &self,
        x: &Tensor,
        timestep: &[f32],
        target_timestep: Option<&[f32]>,
        context: &Tensor,
        ref_latents: &[Tensor],
        prepared: Option<&NativeFlux3PreparedConds>,
    ) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let dev = x.device();

        let vec_target = match (&self.ref_time_in, target_timestep) {
            (Some(rti), Some(tt)) => {
                let emb = native_timestep_embedding(
                    tt,
                    self.config.timestep_channels,
                    10_000.0,
                    1000.0,
                    &dev,
                    DType::BF16,
                )?;
                Some(rti.forward(&emb)?)
            }
            _ => None,
        };

        let owned_conds;
        let conds = if let Some(p) = prepared {
            p
        } else {
            owned_conds = self.preprocess_conds(context, ref_latents, vec_target.as_ref())?;
            &owned_conds
        };

        let mut t_cat = Vec::with_capacity(timestep.len() + 1);
        t_cat.extend_from_slice(timestep);
        t_cat.push(0.0);
        let t_emb = native_timestep_embedding(
            &t_cat,
            self.config.timestep_channels,
            10_000.0,
            1000.0,
            &dev,
            DType::BF16,
        )?;
        let mut vec = self.time_in.forward(&t_emb)?;
        if let Some(vt) = &vec_target {
            vec = vec.broadcast_add(vt)?;
        }
        let vec_img = vec.narrow(0, 0, b)?.contiguous()?;
        let vec_zero = vec.narrow(0, b, 1)?.contiguous()?;

        let x_bf = if x.dtype() == DType::BF16 {
            x.clone()
        } else {
            x.to_dtype(DType::BF16)?
        };
        let img_tokens = x_bf.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?;
        let mut img = self.emb_in_image.forward(&img_tokens)?;
        let img_len = h * w;
        let early_img_mod = self.early_mod_image.forward(&vec_img)?;
        let (img_cos, img_sin) = rope_from_flat_ids(&image_pos_ids(h, w, 0.0), img_len, &dev)?;
        let img_span = [(0, img_len, &early_img_mod)];
        for block in &self.blocks_image {
            img = block.forward(&img, &img_span, &img_cos, &img_sin)?;
        }

        let mut all_ids = image_pos_ids(h, w, 0.0);
        let mut seq_parts: Vec<Tensor> = vec![img];
        let sm_img = self.single_mod_image.forward(&vec_img)?;
        let sm_ref = self.single_mod_image_cond.forward(&vec_zero)?;
        let sm_txt = self.single_mod_txt.forward(&vec_zero)?;
        let mut span_ranges: Vec<(usize, usize, &NativeFlux3ModOut)> = vec![(0, img_len, &sm_img)];
        let mut cursor = img_len;

        if let Some(refs) = &conds.ref_states {
            for (i, &(rh, rw)) in conds.ref_shapes.iter().enumerate() {
                all_ids.extend_from_slice(&image_pos_ids(rh, rw, -1.0 - (i as f32)));
            }
            let rlen = refs.dims()[1];
            seq_parts.push(repeat_batch(refs, b)?);
            span_ranges.push((cursor, cursor + rlen, &sm_ref));
            cursor += rlen;
        }
        let tlen = conds.txt_states.dims()[1];
        all_ids.extend_from_slice(&text_pos_ids(tlen));
        seq_parts.push(repeat_batch(&conds.txt_states, b)?);
        span_ranges.push((cursor, cursor + tlen, &sm_txt));
        cursor += tlen;

        let part_refs: Vec<&Tensor> = seq_parts.iter().collect();
        let mut joint = Tensor::cat(&part_refs, 1)?;
        let (joint_cos, joint_sin) = rope_from_flat_ids(&all_ids, cursor, &dev)?;

        for (i, block) in self.single_blocks.iter().enumerate() {
            if i >= self.resident_blocks && dev.is_cuda() {
                let mut tmp = block.clone();
                tmp.move_to_device(&dev)?;
                joint = tmp.forward(&joint, &span_ranges, &joint_cos, &joint_sin)?;
            } else {
                joint = block.forward(&joint, &span_ranges, &joint_cos, &joint_sin)?;
            }
        }

        let out_tokens = self
            .final_layer
            .forward(&joint.narrow(1, 0, img_len)?.contiguous()?, &vec_img)?;
        Ok(out_tokens
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, self.config.in_channels, h, w))?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.emb_in_image.move_to_device(dev)?;
        self.emb_in_image_cond.move_to_device(dev)?;
        self.txt_in.move_to_device(dev)?;
        self.time_in.move_to_device(dev)?;
        if let Some(rti) = &mut self.ref_time_in {
            rti.move_to_device(dev)?;
        }
        self.early_mod_image.move_to_device(dev)?;
        self.early_mod_image_cond.move_to_device(dev)?;
        self.early_mod_txt.move_to_device(dev)?;
        self.single_mod_image.move_to_device(dev)?;
        self.single_mod_image_cond.move_to_device(dev)?;
        self.single_mod_txt.move_to_device(dev)?;
        for b in &mut self.blocks_image {
            b.move_to_device(dev)?;
        }
        for b in &mut self.blocks_image_cond {
            b.move_to_device(dev)?;
        }
        for b in &mut self.blocks_txt {
            b.move_to_device(dev)?;
        }
        for b in &mut self.single_blocks {
            b.move_to_device(dev)?;
        }
        self.final_layer.move_to_device(dev)?;
        self.resident_blocks = if dev.is_cuda() {
            self.single_blocks.len()
        } else {
            0
        };
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        let sum_b = |v: &[NativeFlux3Block]| {
            v.iter()
                .map(NativeFlux3Block::estimated_bytes)
                .sum::<usize>()
        };
        self.emb_in_image.estimated_bytes()
            + self.emb_in_image_cond.estimated_bytes()
            + self.txt_in.estimated_bytes()
            + self.time_in.estimated_bytes()
            + self
                .ref_time_in
                .as_ref()
                .map(NativeFlux3MlpEmbedder::estimated_bytes)
                .unwrap_or(0)
            + self.early_mod_image.estimated_bytes()
            + self.early_mod_image_cond.estimated_bytes()
            + self.early_mod_txt.estimated_bytes()
            + self.single_mod_image.estimated_bytes()
            + self.single_mod_image_cond.estimated_bytes()
            + self.single_mod_txt.estimated_bytes()
            + sum_b(&self.blocks_image)
            + sum_b(&self.blocks_image_cond)
            + sum_b(&self.blocks_txt)
            + sum_b(&self.single_blocks)
            + self.final_layer.estimated_bytes()
    }
}

impl anima_core::native::NativeOffloadable for NativeFlux3DiT {
    fn name(&self) -> &str {
        "flux3-image-klein"
    }

    fn estimated_bytes(&self) -> usize {
        self.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.resident_blocks > 0
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.move_to_device(device)
    }
}

impl anima_core::native::NativeDenoiserModel for NativeFlux3DiT {
    fn name(&self) -> &str {
        "flux3-image-klein"
    }

    fn forward(
        &self,
        latent: &Tensor,
        timestep: &[f32],
        cond: &[anima_core::native::NativeConditioningEntry],
        _hooks: &mut anima_core::ForwardHooks,
    ) -> Result<Tensor> {
        let entry = cond
            .first()
            .ok_or_else(|| anyhow::anyhow!("NativeFlux3DiT requires at least one conditioning"))?;
        self.forward_flux3(latent, timestep, None, &entry.embeds, &[], None)
    }
}
