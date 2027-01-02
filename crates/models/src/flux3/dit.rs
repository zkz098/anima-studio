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
