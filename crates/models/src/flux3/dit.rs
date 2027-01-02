use std::path::Path;

use super::dit_blocks::{
    FinalLayer, Flux3Block, MlpEmbedder, ModOut, Modulation, flux_timestep_embedding, load_lin_nb,
};
use anima_core::{ConditioningEntry, DenoiserModel, ForwardHooks, Offloadable};
use anima_weights::{LoraPatch, ModelArchitecture, inspect_safetensors};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

use crate::common::{
    LinearLayer, NativeQuantWeights, embed_nd_rope, load_native_blackwell_weights_ex,
};

const IMAGE_ROPE_SCALE: f32 = 0.5;
const AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
const ROPE_THETA: f64 = 10_000.0;

#[derive(Debug, Clone)]
pub struct Flux3Config {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub depth: usize,
    pub depth_single_blocks: usize,
    pub mlp_ratio: f32,
    pub in_channels: usize,
    pub txt_in_dim: usize,
    pub timestep_channels: usize,
    pub fused_qkv: bool,
    pub flow_map: bool,
}

impl Default for Flux3Config {
    fn default() -> Self {
        Self {
            hidden_size: 3072,
            num_heads: 24,
            depth: 5,
            depth_single_blocks: 28,
            mlp_ratio: 3.0,
            in_channels: 128,
            txt_in_dim: 20480,
            timestep_channels: 256,
            fused_qkv: false,
            flow_map: true,
        }
    }
}

impl Flux3Config {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn mlp_hidden_dim(&self) -> usize {
        (self.hidden_size as f32 * self.mlp_ratio) as usize
    }
}

/// Precomputed early-block states for text and reference images (when `!flow_map`).
#[derive(Debug, Clone)]
pub struct Flux3PreparedConds {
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
    let ids = Tensor::from_slice(flat, (1, n_tokens, 4), device)?;
    Ok(embed_nd_rope(&ids, &AXES_DIMS, ROPE_THETA)?)
}

/// FLUX 3 Image Klein DiT (`comfy/ldm/flux3/model.py`).
pub struct Flux3DiT {
    pub config: Flux3Config,
    emb_in_image: LinearLayer,
    emb_in_image_cond: LinearLayer,
    txt_in: LinearLayer,
    time_in: MlpEmbedder,
    ref_time_in: Option<MlpEmbedder>,
    early_mod_image: Modulation,
    early_mod_image_cond: Modulation,
    early_mod_txt: Modulation,
    single_mod_image: Modulation,
    single_mod_image_cond: Modulation,
    single_mod_txt: Modulation,
    blocks_image: Vec<Flux3Block>,
    blocks_image_cond: Vec<Flux3Block>,
    blocks_txt: Vec<Flux3Block>,
    single_blocks: Vec<Flux3Block>,
    final_layer: FinalLayer,
    compute_dtype: DType,
    on_gpu: bool,
    resident_blocks: usize,
}

impl Flux3DiT {
    pub fn load(
        path: &Path,
        _patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let info = inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != ModelArchitecture::Flux3DiT {
            bail!(
                "expected Flux3DiT checkpoint at {}, got {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .flux3_meta
            .context("Flux3DiT checkpoint missing flux3_meta")?;
        let cfg = Flux3Config {
            hidden_size: meta.hidden_size,
            num_heads: meta.num_heads,
            depth: meta.depth,
            depth_single_blocks: meta.depth_single_blocks,
            fused_qkv: meta.fused_qkv,
            flow_map: meta.flow_map,
            ..Flux3Config::default()
        };
        let (dense_gpu, dense_cpu, quant) =
            load_native_blackwell_weights_ex(path, device, dtype, resident_blocks)?;
        let mut all_dense = dense_gpu;
        all_dense.extend(dense_cpu);
        let vb = VarBuilder::from_tensors(all_dense, dtype, device);
        let mut dit = Self::from_varbuilder(cfg, vb, Some(&quant), &meta.prefix, device, dtype)?;
        let total = dit.total_block_count();
        dit.resident_blocks = if device.is_cuda() {
            resident_blocks.unwrap_or(total).min(total)
        } else {
            0
        };
        Ok(dit)
    }

    pub fn from_varbuilder(
        cfg: Flux3Config,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let pvb = if prefix.is_empty() {
            vb
        } else {
            vb.pp(prefix.trim_end_matches('.'))
        };
        let h = cfg.hidden_size;
        let load_blocks = |sub: &str, count: usize| -> Result<Vec<Flux3Block>> {
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                out.push(Flux3Block::load(
                    pvb.pp(format!("{sub}.{i}")),
                    &format!("{prefix}{sub}.{i}."),
                    &cfg,
                    quant,
                )?);
            }
            Ok(out)
        };
        let ref_time_in = if cfg.flow_map {
            Some(MlpEmbedder::load(
                pvb.pp("ref_time_in"),
                &format!("{prefix}ref_time_in."),
                cfg.timestep_channels,
                h,
                quant,
            )?)
        } else {
            None
        };
        let total = cfg.depth_single_blocks;
        Ok(Self {
            emb_in_image: load_lin_nb(
                pvb.pp("emb_in.image"),
                cfg.in_channels,
                h,
                quant,
                &format!("{prefix}emb_in.image"),
            )?,
            emb_in_image_cond: load_lin_nb(
                pvb.pp("emb_in.image_cond"),
                cfg.in_channels,
                h,
                quant,
                &format!("{prefix}emb_in.image_cond"),
            )?,
            txt_in: load_lin_nb(
                pvb.pp("txt_in"),
                cfg.txt_in_dim,
                h,
                quant,
                &format!("{prefix}txt_in"),
            )?,
            time_in: MlpEmbedder::load(
                pvb.pp("time_in"),
                &format!("{prefix}time_in."),
                cfg.timestep_channels,
                h,
                quant,
            )?,
            ref_time_in,
            early_mod_image: Modulation::load(
                pvb.pp("early_stream_modulations.image"),
                &format!("{prefix}early_stream_modulations.image."),
                h,
                quant,
            )?,
            early_mod_image_cond: Modulation::load(
                pvb.pp("early_stream_modulations.image_cond"),
                &format!("{prefix}early_stream_modulations.image_cond."),
                h,
                quant,
            )?,
            early_mod_txt: Modulation::load(
                pvb.pp("early_stream_modulations.txt"),
                &format!("{prefix}early_stream_modulations.txt."),
                h,
                quant,
            )?,
            single_mod_image: Modulation::load(
                pvb.pp("single_stream_modulations.image"),
                &format!("{prefix}single_stream_modulations.image."),
                h,
                quant,
            )?,
            single_mod_image_cond: Modulation::load(
                pvb.pp("single_stream_modulations.image_cond"),
                &format!("{prefix}single_stream_modulations.image_cond."),
                h,
                quant,
            )?,
            single_mod_txt: Modulation::load(
                pvb.pp("single_stream_modulations.txt"),
                &format!("{prefix}single_stream_modulations.txt."),
                h,
                quant,
            )?,
            blocks_image: load_blocks("content_mode_blocks.image", cfg.depth)?,
            blocks_image_cond: load_blocks("content_mode_blocks.image_cond", cfg.depth)?,
            blocks_txt: load_blocks("txt_mode_blocks", cfg.depth)?,
            single_blocks: load_blocks("single_blocks", cfg.depth_single_blocks)?,
            final_layer: FinalLayer::load(
                pvb.pp("final_layer.image"),
                &format!("{prefix}final_layer.image."),
                h,
                cfg.in_channels,
                quant,
            )?,
            config: cfg,
            compute_dtype: dtype,
            on_gpu: device.is_cuda(),
            resident_blocks: if device.is_cuda() { total } else { 0 },
        })
    }

    pub fn is_flow_map(&self) -> bool {
        self.config.flow_map
    }

    pub fn total_block_count(&self) -> usize {
        self.single_blocks.len()
    }

    pub fn gpu_block_count(&self) -> usize {
        self.resident_blocks
    }

    pub fn all_blocks_on_gpu(&self) -> bool {
        self.on_gpu && self.resident_blocks >= self.single_blocks.len()
    }

    pub fn preprocess_conds(
        &self,
        context: &Tensor,
        ref_latents: &[Tensor],
        vec_target: Option<&Tensor>,
    ) -> Result<Flux3PreparedConds> {
        let device = context.device();
        let zero_t = Tensor::zeros(1, DType::F32, device)?;
        let mut vec = self.time_in.forward(&flux_timestep_embedding(
            &zero_t,
            self.config.timestep_channels,
            10_000.0,
            1000.0,
            device,
            self.compute_dtype,
        )?)?;
        if let Some(vt) = vec_target {
            vec = (vec + vt)?;
        }

        let mut txt = self
            .txt_in
            .forward(&context.to_dtype(self.compute_dtype)?)?;
        let txt_len = txt.dims()[1];
        let txt_mod = self.early_mod_txt.forward(&vec)?;
        let (txt_cos, txt_sin) = rope_from_flat_ids(&text_pos_ids(txt_len), txt_len, device)?;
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
                let (_rb, _rc, rh, rw) = r.dims4()?;
                ref_shapes.push((rh, rw));
                ref_ids.extend_from_slice(&image_pos_ids(rh, rw, -1.0 - (i as f32)));
                flat_refs.push(
                    r.to_dtype(self.compute_dtype)?
                        .flatten_from(2)?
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
            let (ref_cos, ref_sin) = rope_from_flat_ids(&ref_ids, ref_len, device)?;
            let ref_span = [(0, ref_len, &ref_mod)];
            for block in &self.blocks_image_cond {
                refs = block.forward(&refs, &ref_span, &ref_cos, &ref_sin)?;
            }
            Some(refs)
        };

        Ok(Flux3PreparedConds {
            txt_states: txt,
            ref_states,
            ref_shapes,
        })
    }

    pub fn forward_flux3(
        &self,
        x: &Tensor,
        timestep: &Tensor,
        target_timestep: Option<&Tensor>,
        context: &Tensor,
        ref_latents: &[Tensor],
        prepared: Option<&Flux3PreparedConds>,
    ) -> Result<Tensor> {
        let (b, _c, h, w) = x.dims4()?;
        let device = x.device();
        let dtype = self.compute_dtype;

        let vec_target = match (&self.ref_time_in, target_timestep) {
            (Some(rti), Some(tt)) => Some(rti.forward(&flux_timestep_embedding(
                tt,
                self.config.timestep_channels,
                10_000.0,
                1000.0,
                device,
                dtype,
            )?)?),
            _ => None,
        };

        let owned_conds;
        let conds = if let Some(p) = prepared {
            p
        } else {
            owned_conds = self.preprocess_conds(context, ref_latents, vec_target.as_ref())?;
            &owned_conds
        };

        let t_cat = Tensor::cat(
            &[
                &timestep.to_device(device)?.to_dtype(DType::F32)?,
                &Tensor::zeros(1, DType::F32, device)?,
            ],
            0,
        )?;
        let mut vec = self.time_in.forward(&flux_timestep_embedding(
            &t_cat,
            self.config.timestep_channels,
            10_000.0,
            1000.0,
            device,
            dtype,
        )?)?;
        if let Some(vt) = &vec_target {
            vec = vec.broadcast_add(vt)?;
        }
        let vec_img = vec.narrow(0, 0, b)?;
        let vec_zero = vec.narrow(0, b, 1)?;

        let img_tokens = x
            .to_dtype(dtype)?
            .flatten_from(2)?
            .transpose(1, 2)?
            .contiguous()?;
        let mut img = self.emb_in_image.forward(&img_tokens)?;
        let img_len = h * w;
        let early_img_mod = self.early_mod_image.forward(&vec_img)?;
        let (img_cos, img_sin) = rope_from_flat_ids(&image_pos_ids(h, w, 0.0), img_len, device)?;
        let img_span = [(0, img_len, &early_img_mod)];
        for block in &self.blocks_image {
            img = block.forward(&img, &img_span, &img_cos, &img_sin)?;
        }

        let mut all_ids = image_pos_ids(h, w, 0.0);
        let mut seq_parts: Vec<Tensor> = vec![img];
        let sm_img = self.single_mod_image.forward(&vec_img)?;
        let sm_ref = self.single_mod_image_cond.forward(&vec_zero)?;
        let sm_txt = self.single_mod_txt.forward(&vec_zero)?;
        let mut span_ranges: Vec<(usize, usize, &ModOut)> = vec![(0, img_len, &sm_img)];
        let mut cursor = img_len;

        if let Some(refs) = &conds.ref_states {
            for (i, &(rh, rw)) in conds.ref_shapes.iter().enumerate() {
                all_ids.extend_from_slice(&image_pos_ids(rh, rw, -1.0 - (i as f32)));
            }
            let rlen = refs.dims()[1];
            let rrep = if refs.dims()[0] == b {
                refs.clone()
            } else {
                refs.repeat((b, 1, 1))?
            };
            seq_parts.push(rrep);
            span_ranges.push((cursor, cursor + rlen, &sm_ref));
            cursor += rlen;
        }
        let tlen = conds.txt_states.dims()[1];
        all_ids.extend_from_slice(&text_pos_ids(tlen));
        let trep = if conds.txt_states.dims()[0] == b {
            conds.txt_states.clone()
        } else {
            conds.txt_states.repeat((b, 1, 1))?
        };
        seq_parts.push(trep);
        span_ranges.push((cursor, cursor + tlen, &sm_txt));
        cursor += tlen;

        let part_refs: Vec<&Tensor> = seq_parts.iter().collect();
        let mut joint = Tensor::cat(&part_refs, 1)?;
        let (joint_cos, joint_sin) = rope_from_flat_ids(&all_ids, cursor, device)?;

        for (i, block) in self.single_blocks.iter().enumerate() {
            let streaming = i >= self.resident_blocks && device.is_cuda();
            joint = if streaming {
                let mut tmp = block.clone();
                tmp.move_to_device(device)?;
                tmp.forward(&joint, &span_ranges, &joint_cos, &joint_sin)?
            } else {
                block.forward(&joint, &span_ranges, &joint_cos, &joint_sin)?
            };
        }

        let out_tokens = self
            .final_layer
            .forward(&joint.narrow(1, 0, img_len)?, &vec_img)?;
        Ok(out_tokens
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, self.config.in_channels, h, w))?)
    }
}

impl Offloadable for Flux3DiT {
    fn name(&self) -> &str {
        "flux3-image-klein"
    }

    fn estimated_bytes(&self) -> usize {
        let sum_b = |v: &[Flux3Block]| v.iter().map(Flux3Block::estimated_bytes).sum::<usize>();
        self.emb_in_image.estimated_bytes()
            + self.emb_in_image_cond.estimated_bytes()
            + self.txt_in.estimated_bytes()
            + self.time_in.estimated_bytes()
            + self
                .ref_time_in
                .as_ref()
                .map(MlpEmbedder::estimated_bytes)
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

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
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
        self.on_gpu = dev.is_cuda();
        self.resident_blocks = if self.on_gpu {
            self.single_blocks.len()
        } else {
            0
        };
        Ok(())
    }
}

impl DenoiserModel for Flux3DiT {
    fn name(&self) -> &str {
        "flux3-image-klein"
    }

    fn forward(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        cond: &[ConditioningEntry],
        _hooks: &mut ForwardHooks,
    ) -> Result<Tensor> {
        let entry = cond
            .first()
            .context("Flux3DiT::forward requires at least one ConditioningEntry")?;
        self.forward_flux3(latent, timestep, None, &entry.embeds, &[], None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_tiny_flux3(flow_map: bool) -> Result<Flux3DiT> {
        let dev = Device::Cpu;
        let cfg = Flux3Config {
            hidden_size: 128,
            num_heads: 1,
            depth: 1,
            depth_single_blocks: 1,
            mlp_ratio: 1.0,
            in_channels: 4,
            txt_in_dim: 16,
            timestep_channels: 8,
            fused_qkv: true,
            flow_map,
        };
        let mut t = HashMap::new();
        let z = |s: &[usize]| Tensor::zeros(s, DType::F32, &dev);
        let o = |n: usize| Tensor::ones(n, DType::F32, &dev);
        t.insert("emb_in.image.weight".into(), z(&[128, 4])?);
        t.insert("emb_in.image_cond.weight".into(), z(&[128, 4])?);
        t.insert("txt_in.weight".into(), z(&[128, 16])?);
        t.insert("time_in.in_layer.weight".into(), z(&[128, 8])?);
        t.insert("time_in.out_layer.weight".into(), z(&[128, 128])?);
        if flow_map {
            t.insert("ref_time_in.in_layer.weight".into(), z(&[128, 8])?);
            t.insert("ref_time_in.out_layer.weight".into(), z(&[128, 128])?);
        }
        for m in ["image", "image_cond", "txt"] {
            t.insert(
                format!("early_stream_modulations.{m}.lin.weight"),
                z(&[384, 128])?,
            );
            t.insert(
                format!("single_stream_modulations.{m}.lin.weight"),
                z(&[384, 128])?,
            );
        }
        for b in [
            "content_mode_blocks.image.0",
            "content_mode_blocks.image_cond.0",
            "txt_mode_blocks.0",
            "single_blocks.0",
        ] {
            t.insert(format!("{b}.qkv.weight"), z(&[384, 128])?);
            t.insert(format!("{b}.mlp_in.weight"), z(&[256, 128])?);
            t.insert(format!("{b}.attn_out.weight"), z(&[128, 128])?);
            t.insert(format!("{b}.mlp_out.weight"), z(&[128, 128])?);
            t.insert(format!("{b}.norm.query_norm.weight"), o(128)?);
            t.insert(format!("{b}.norm.key_norm.weight"), o(128)?);
        }
        t.insert(
            "final_layer.image.adaLN_modulation.1.weight".into(),
            z(&[256, 128])?,
        );
        t.insert("final_layer.image.linear.weight".into(), z(&[4, 128])?);
        let vb = VarBuilder::from_tensors(t, DType::F32, &dev);
        Flux3DiT::from_varbuilder(cfg, vb, None, "", &dev, DType::F32)
    }

    #[test]
    fn flux3_synthetic_forward_both_modes_and_refs() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::zeros((1, 4, 2, 2), DType::F32, &dev)?;
        let ctx = Tensor::zeros((1, 3, 16), DType::F32, &dev)?;
        let r = Tensor::zeros((1, 4, 2, 2), DType::F32, &dev)?;
        let ts = Tensor::from_slice(&[0.5f32], 1, &dev)?;
        let tt = Tensor::from_slice(&[0.25f32], 1, &dev)?;

        let d_base = make_tiny_flux3(false)?;
        let prep = d_base.preprocess_conds(&ctx, std::slice::from_ref(&r), None)?;
        let y_base =
            d_base.forward_flux3(&x, &ts, None, &ctx, std::slice::from_ref(&r), Some(&prep))?;
        assert_eq!(y_base.dims(), &[1, 4, 2, 2]);

        let d_fm = make_tiny_flux3(true)?;
        let y_fm = d_fm.forward_flux3(&x, &ts, Some(&tt), &ctx, &[r], None)?;
        assert_eq!(y_fm.dims(), &[1, 4, 2, 2]);
        Ok(())
    }
}
