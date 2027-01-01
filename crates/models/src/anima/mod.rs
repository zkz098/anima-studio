pub mod dit;
pub mod llm_adapter;
pub mod runtime_config;
pub mod sampler;
pub mod text_encoder;
pub mod vae;

pub use dit::*;
pub use llm_adapter::*;
pub use runtime_config::*;
pub use sampler::*;
pub use text_encoder::*;
pub use vae::*;

#[cfg(test)]
mod tests {
    use anima_core::NoiseSchedule;
    use anima_weights::{ModelArchitecture, inspect_safetensors};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    use crate::anima::{AnimaConfig, AnimaDiT, LLMAdapter, LLMAdapterConfig};
    use crate::common::{FlowMatchingSchedule, Wan21LatentFormat};

    #[test]
    fn tiny_llm_adapter_forward_shapes_and_finite() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let cfg = LLMAdapterConfig {
            vocab_size: 64,
            source_dim: 32,
            target_dim: 32,
            model_dim: 32,
            num_layers: 2,
            num_heads: 4,
            mlp_ratio: 2.0,
            use_self_attn: true,
            pad_to_len: 16,
        };
        let adapter = LLMAdapter::new(cfg.clone(), vb)?;

        let source_hidden = Tensor::randn(0.0f32, 1.0, (1, 6, 32), &device)?;
        let target_ids = Tensor::from_vec(vec![1u32, 5, 10, 2, 7], (1, 5), &device)?;
        let weights = Tensor::from_vec(vec![1.0f32, 1.2, 0.8, 1.0, 1.1], (1, 5, 1), &device)?;

        let out = adapter.preprocess_text_embeds(&source_hidden, &target_ids, Some(&weights))?;
        assert_eq!(out.dims3()?, (1, 16, 32));

        let vals: Vec<f32> = out.flatten_all()?.to_vec1()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "adapter output contains NaN/Inf"
        );
        Ok(())
    }

    #[test]
    fn tiny_anima_dit_forward_shapes_and_finite() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        // head_dim = 48 / 2 = 24 -> dim_h = 8, dim_w = 8, dim_t = 8 (valid for 3D RoPE NTK)
        let cfg = AnimaConfig {
            in_channels: 16,
            out_channels: 16,
            patch_spatial: 2,
            patch_temporal: 1,
            concat_padding_mask: true,
            model_channels: 48,
            num_blocks: 2,
            num_heads: 2,
            mlp_ratio: 2.0,
            crossattn_emb_channels: 32,
            adaln_lora_dim: 16,
            rope_h_extrapolation_ratio: 4.0,
            rope_w_extrapolation_ratio: 4.0,
            rope_t_extrapolation_ratio: 1.0,
            rope_enable_fps_modulation: true,
            adapter: LLMAdapterConfig {
                vocab_size: 64,
                source_dim: 32,
                target_dim: 32,
                model_dim: 32,
                num_layers: 1,
                num_heads: 4,
                mlp_ratio: 2.0,
                use_self_attn: true,
                pad_to_len: 8,
            },
        };

        let dit = AnimaDiT::new(cfg, vb)?;
        let x = Tensor::randn(0.0f32, 1.0, (1, 16, 1, 8, 8), &device)?;
        let timesteps = Tensor::from_vec(vec![0.5f32], (1,), &device)?;
        let context = Tensor::randn(0.0f32, 1.0, (1, 8, 32), &device)?;

        let out = dit.forward_video(&x, &timesteps, &context, None, None, None)?;
        assert_eq!(out.dims5()?, (1, 16, 1, 8, 8));

        let vals: Vec<f32> = out.flatten_all()?.to_vec1()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "DiT output contains NaN/Inf"
        );
        Ok(())
    }

    #[test]
    fn wan21_latent_roundtrip_and_schedule() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let fmt = Wan21LatentFormat::default();
        let latent = Tensor::randn(0.0f32, 1.0, (1, 16, 1, 4, 4), &device)?;
        let roundtrip = fmt.process_out(&fmt.process_in(&latent)?)?;
        let diff = (roundtrip - latent)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "latent roundtrip error too high: {diff}");

        let preview =
            fmt.latent_to_rgb_preview(&Tensor::zeros((1, 16, 1, 4, 4), DType::F32, &device)?)?;
        assert_eq!(preview.dims3()?, (4, 4, 3));

        let sched = FlowMatchingSchedule::default();
        let ts = sched.timesteps(10);
        assert_eq!(ts.len(), 11);
        assert!((ts[0] - 1.0).abs() < 1e-6);
        assert!((ts[10] - 0.0).abs() < 1e-6);
        assert!(
            ts[5] > 0.5,
            "shift=3.0 should bias midpoint sigma above 0.5"
        );
        Ok(())
    }

    #[test]
    fn inspect_real_anima_checkpoint() -> anyhow::Result<()> {
        let models_dir = anima_weights::default_models_dir();
        let path = models_dir
            .join("diffusion_models")
            .join("miaomiaoRealskin_anima13.safetensors");
        if !path.exists() {
            return Ok(());
        }
        let info = inspect_safetensors(&path, "diffusion_models")?;
        assert_eq!(info.architecture, ModelArchitecture::AnimaDiT);
        let meta = info.anima_meta.expect("anima_meta should be present");
        assert_eq!(meta.prefix, "net.");
        assert_eq!(meta.model_channels, 2048);
        assert_eq!(meta.in_channels, 16);
        assert_eq!(meta.num_blocks, 28);
        assert_eq!(meta.num_heads, 16);
        assert!(meta.has_llm_adapter);

        let cfg = AnimaConfig::from_anima_meta(&meta);
        assert_eq!(cfg.num_blocks, 28);
        assert_eq!(cfg.model_channels, 2048);
        Ok(())
    }

    fn make_tiny_dit(device: &Device) -> anyhow::Result<AnimaDiT> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let cfg = AnimaConfig {
            in_channels: 16,
            out_channels: 16,
            patch_spatial: 2,
            patch_temporal: 1,
            concat_padding_mask: true,
            model_channels: 48,
            num_blocks: 2,
            num_heads: 2,
            mlp_ratio: 2.0,
            crossattn_emb_channels: 32,
            adaln_lora_dim: 16,
            rope_h_extrapolation_ratio: 4.0,
            rope_w_extrapolation_ratio: 4.0,
            rope_t_extrapolation_ratio: 1.0,
            rope_enable_fps_modulation: true,
            adapter: LLMAdapterConfig {
                vocab_size: 64,
                source_dim: 32,
                target_dim: 32,
                model_dim: 32,
                num_layers: 1,
                num_heads: 4,
                mlp_ratio: 2.0,
                use_self_attn: true,
                pad_to_len: 8,
            },
        };
        Ok(AnimaDiT::new(cfg, vb)?)
    }

    #[test]
    fn tiny_anima_dit_teacache_head_body_tail_matches_full_forward() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let dit = make_tiny_dit(&device)?;

        for batch in [1usize, 2] {
            let x = Tensor::randn(0.0f32, 1.0, (batch, 16, 1, 8, 8), &device)?;
            let timesteps = Tensor::from_vec(vec![0.5f32; batch], (batch,), &device)?;
            let context = Tensor::randn(0.0f32, 1.0, (batch, 8, 32), &device)?;
            let cache =
                dit.prepare_run_cache(batch, 1, 8, 8, None, Some(&context), &device, DType::F32)?;

            let full = dit.forward_video_cached(&x, &timesteps, &context, &cache)?;
            let (h_in, mod_inp_b1, t_emb_silu, adaln_lora) =
                dit.forward_video_teacache_head_cached(&x, &timesteps, &cache)?;
            assert_eq!(mod_inp_b1.dim(0)?, 1);

            let h_last = dit.forward_video_all_blocks_cached(
                &h_in,
                &t_emb_silu,
                &adaln_lora,
                &context,
                &cache,
            )?;
            let split = dit.forward_video_tail_cached(
                &h_last,
                &t_emb_silu,
                &adaln_lora,
                DType::F32,
                1,
                8,
                8,
            )?;

            let max_diff = (full - split)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                max_diff < 1e-5,
                "batch={batch} TeaCache split forward mismatch: max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn tiny_anima_dit_teacache_sampling_runs_and_skips() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let dit = make_tiny_dit(&device)?;
        let pos =
            anima_core::ConditioningEntry::new(Tensor::randn(0.0f32, 1.0, (1, 8, 32), &device)?);
        let neg =
            anima_core::ConditioningEntry::new(Tensor::randn(0.0f32, 1.0, (1, 8, 32), &device)?);

        let opts = crate::anima::SamplerOptions {
            width: 64,
            height: 64,
            steps: 6,
            cfg: 4.5,
            shift: 3.0,
            seed: 42,
            sampler: crate::anima::SamplerKind::DpmPlusPlus2M,
            scheduler: crate::common::SchedulerKind::Simple,
            batched_cfg: true,
            use_cuda_graph: false,
            cfg_start_percent: 0.0,
            cfg_end_percent: 1.0,
            fbcache: None,
            // Very large threshold forces skipping on all eligible steps 1..5
            teacache: Some(crate::anima::TeaCacheConfig::identity(1e6)),
            ..Default::default()
        };

        let out = crate::anima::sample_flow_matching(
            &dit,
            &pos,
            Some(&neg),
            &opts,
            &device,
            DType::F32,
            |_, _, _, _| true,
        )?;
        assert_eq!(out.dims5()?, (1, 16, 1, 8, 8));
        let vals: Vec<f32> = out.flatten_all()?.to_vec1()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "TeaCache sampled output contains NaN/Inf"
        );
        Ok(())
    }

    #[test]
    fn tiny_anima_dit_b1_timestep_broadcast_matches_b2() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let dit = make_tiny_dit(&device)?;
        let x = Tensor::randn(0.0f32, 1.0, (2, 16, 1, 8, 8), &device)?;
        let context = Tensor::randn(0.0f32, 1.0, (2, 8, 32), &device)?;
        let cache = dit.prepare_run_cache(2, 1, 8, 8, None, Some(&context), &device, DType::F32)?;

        let t_b2 = Tensor::from_vec(vec![0.42f32, 0.42f32], (2,), &device)?;
        let t_b1 = Tensor::from_vec(vec![0.42f32], (1,), &device)?;

        let out_b2 = dit.forward_video_cached(&x, &t_b2, &context, &cache)?;
        let out_b1 = dit.forward_video_cached(&x, &t_b1, &context, &cache)?;
        let max_diff = (out_b2 - out_b1)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            max_diff < 1e-5,
            "B=1 timestep broadcast mismatch against B=2: max_diff={max_diff}"
        );

        #[cfg(feature = "cuda")]
        if anima_cuda_ops::cuda_available() {
            let cuda_dev = Device::new_cuda(0)?;
            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::BF16, &cuda_dev);
            let cfg = AnimaConfig {
                in_channels: 16,
                out_channels: 16,
                patch_spatial: 2,
                patch_temporal: 1,
                concat_padding_mask: true,
                model_channels: 2048,
                num_blocks: 2,
                num_heads: 16,
                mlp_ratio: 1.0,
                crossattn_emb_channels: 128,
                adaln_lora_dim: 64,
                rope_h_extrapolation_ratio: 4.0,
                rope_w_extrapolation_ratio: 4.0,
                rope_t_extrapolation_ratio: 1.0,
                rope_enable_fps_modulation: true,
                adapter: LLMAdapterConfig {
                    vocab_size: 64,
                    source_dim: 128,
                    target_dim: 128,
                    model_dim: 128,
                    num_layers: 1,
                    num_heads: 4,
                    mlp_ratio: 1.0,
                    use_self_attn: true,
                    pad_to_len: 8,
                },
            };
            let cuda_dit = AnimaDiT::new(cfg, vb)?;
            let x_c =
                Tensor::randn(0.0f32, 1.0, (2, 16, 1, 8, 8), &cuda_dev)?.to_dtype(DType::BF16)?;
            let ctx_c =
                Tensor::randn(0.0f32, 1.0, (2, 8, 128), &cuda_dev)?.to_dtype(DType::BF16)?;
            let cache_c = cuda_dit.prepare_run_cache(
                2,
                1,
                8,
                8,
                None,
                Some(&ctx_c),
                &cuda_dev,
                DType::BF16,
            )?;
            let t2_c = Tensor::from_vec(vec![0.42f32, 0.42f32], (2,), &cuda_dev)?;
            let t1_c = Tensor::from_vec(vec![0.42f32], (1,), &cuda_dev)?;

            let out2_c = cuda_dit
                .forward_video_cached(&x_c, &t2_c, &ctx_c, &cache_c)?
                .to_dtype(DType::F32)?;
            let out1_c = cuda_dit
                .forward_video_cached(&x_c, &t1_c, &ctx_c, &cache_c)?
                .to_dtype(DType::F32)?;
            let diff_c = (&out2_c - &out1_c)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let v2 = out2_c.flatten_all()?.to_vec1::<f32>()?;
            let v1 = out1_c.flatten_all()?.to_vec1::<f32>()?;
            let dot: f64 = v2
                .iter()
                .zip(&v1)
                .map(|(a, b)| (*a as f64) * (*b as f64))
                .sum();
            let n2 = v2
                .iter()
                .map(|a| (*a as f64) * (*a as f64))
                .sum::<f64>()
                .sqrt();
            let n1 = v1
                .iter()
                .map(|b| (*b as f64) * (*b as f64))
                .sum::<f64>()
                .sqrt();
            let cos = dot / (n2 * n1).max(1e-12);
            eprintln!("CUDA BF16 D=2048 B=1 vs B=2: max_diff={diff_c:.6}, cos={cos:.8}");
            assert!(
                diff_c < 5e-2 && cos > 0.9999,
                "CUDA BF16 B=1 vs B=2 mismatch: max_diff={diff_c}, cos={cos}"
            );
        }
        Ok(())
    }
}
