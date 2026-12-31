pub mod dit;
pub mod llm_adapter;
pub mod sampler;
pub mod text_encoder;
pub mod vae;

pub use dit::*;
pub use llm_adapter::*;
pub use sampler::*;
pub use text_encoder::*;
pub use vae::*;

#[cfg(test)]
mod tests {
    use std::path::Path;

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
    fn inspect_real_comfyui_anima_checkpoint() -> anyhow::Result<()> {
        let path = Path::new(
            "/home/zkz098/ComfyUI/models/diffusion_models/miaomiaoRealskin_anima13.safetensors",
        );
        if !path.exists() {
            return Ok(());
        }
        let info = inspect_safetensors(path, "diffusion_models")?;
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
}
