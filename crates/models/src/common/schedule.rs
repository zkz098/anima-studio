use anima_core::NoiseSchedule;

/// Flow-matching schedule with time shift matching ComfyUI `Anima.sampling_settings`
/// (`multiplier = 1.0`, `shift = 3.0`).
#[derive(Debug, Clone, Copy)]
pub struct FlowMatchingSchedule {
    pub multiplier: f32,
    pub shift: f32,
}

impl Default for FlowMatchingSchedule {
    fn default() -> Self {
        Self {
            multiplier: 1.0,
            shift: 3.0,
        }
    }
}

impl FlowMatchingSchedule {
    pub fn new(multiplier: f32, shift: f32) -> Self {
        Self { multiplier, shift }
    }
}

impl NoiseSchedule for FlowMatchingSchedule {
    fn sigma(&self, timestep: f32) -> f32 {
        let t = (timestep / self.multiplier).clamp(0.0, 1.0);
        if t == 0.0 {
            return 0.0;
        }
        (self.shift * t) / (1.0 + (self.shift - 1.0) * t)
    }

    fn timesteps(&self, steps: usize) -> Vec<f32> {
        if steps == 0 {
            return Vec::new();
        }
        (0..=steps)
            .map(|i| {
                let raw = 1.0 - (i as f32 / steps as f32);
                self.sigma(raw * self.multiplier)
            })
            .collect()
    }
}
