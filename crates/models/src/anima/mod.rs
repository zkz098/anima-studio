pub mod dit;
#[cfg(feature = "cuda")]
pub mod pipeline;
pub mod runtime_config;
pub mod sampler;
pub mod text_encoder;
pub mod vae;

pub use dit::*;
#[cfg(feature = "cuda")]
pub use pipeline::*;
pub use runtime_config::*;
pub use sampler::*;
pub use text_encoder::*;
#[cfg(feature = "cuda")]
pub use vae::*;

#[cfg(test)]
mod tests {
    use anima_core::NoiseSchedule;
    use anima_weights::{ModelArchitecture, inspect_safetensors};

    use crate::anima::AnimaConfig;
    use crate::common::FlowMatchingSchedule;

    #[test]
    fn flow_matching_schedule_shift_biases_midpoint() {
        let sched = FlowMatchingSchedule::default();
        let ts = sched.timesteps(10);
        assert_eq!(ts.len(), 11);
        assert!((ts[0] - 1.0).abs() < 1e-6);
        assert!((ts[10] - 0.0).abs() < 1e-6);
        assert!(
            ts[5] > 0.5,
            "shift=3.0 should bias midpoint sigma above 0.5"
        );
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
}
