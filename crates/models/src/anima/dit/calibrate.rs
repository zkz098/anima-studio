use candle_core::{Result, Tensor};

use super::block::DiTBlock;
use super::{AnimaDiT, DiTRunCache};
use crate::common::CalibrationDataset;

impl AnimaDiT {
    /// Run a BF16/dense forward pass collecting per-layer input second-order activation
    /// statistics for all 16 quantized linear projections in every transformer block.
    pub fn forward_collect_calibration(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
        stats: &mut CalibrationDataset,
    ) -> Result<Tensor> {
        let (_b, _c, orig_t, orig_h, orig_w) = x.dims5()?;
        let compute_dtype = crossattn_emb.dtype();
        let (mut hidden, t_emb_silu, adaln_lora) =
            self.embed_inputs_and_timesteps(x, timesteps, cache)?;

        for (i, block) in self.blocks.iter().enumerate() {
            let prefix = format!("blocks.{i}");
            hidden = run_block_calibrated(
                block,
                &prefix,
                hidden,
                &t_emb_silu,
                &adaln_lora,
                crossattn_emb,
                cache.cross_kv.get(i),
                &cache.rope,
                stats,
            )?;
        }

        let out =
            self.final_layer
                .forward(&hidden.to_dtype(compute_dtype)?, &t_emb_silu, &adaln_lora)?;
        self.unpatchify(&out, orig_t, orig_h, orig_w)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_block_calibrated(
    block: &DiTBlock,
    prefix: &str,
    mut x: Tensor,
    emb_silu: &Tensor,
    adaln_lora: &Tensor,
    crossattn_emb: &Tensor,
    cached_cross_kv: Option<&(Tensor, Tensor)>,
    rope: &(Tensor, Tensor),
    stats: &mut CalibrationDataset,
) -> Result<Tensor> {
    let (b, t, h, w, d) = x.dims5()?;
    let sq = t * h * w;
    let residual_dtype = x.dtype();
    let compute_dtype = emb_silu.dtype();

    // AdaLN modulation linear_1 (shared input) & linear_2 projections.
    let adaln_out = block.adaln.forward_raw_with_hiddens(emb_silu)?;
    let (r_sa, r_ca, r_mlp) = adaln_out.raw;
    let (h_sa, h_ca, h_mlp) = adaln_out.hiddens;
    let (sa1, ca1, mlp1) = (
        format!("{prefix}.adaln_modulation_self_attn.1"),
        format!("{prefix}.adaln_modulation_cross_attn.1"),
        format!("{prefix}.adaln_modulation_mlp.1"),
    );
    stats
        .record_shared(&[&sa1, &ca1, &mlp1], emb_silu)
        .map_err(candle_core::Error::wrap)?;
    stats
        .record(&format!("{prefix}.adaln_modulation_self_attn.2"), &h_sa)
        .map_err(candle_core::Error::wrap)?;
    stats
        .record(&format!("{prefix}.adaln_modulation_cross_attn.2"), &h_ca)
        .map_err(candle_core::Error::wrap)?;
    stats
        .record(&format!("{prefix}.adaln_modulation_mlp.2"), &h_mlp)
        .map_err(candle_core::Error::wrap)?;

    // Self-attention
    let (shift_sa, scale_sa, gate_sa) = block.split_mod_2d(&r_sa, adaln_lora)?;
    let sa_in = DiTBlock::modulate(
        &block.norm_self_attn,
        &x,
        &scale_sa.reshape((b, t, 1, 1, d))?,
        &shift_sa.reshape((b, t, 1, 1, d))?,
    )?
    .to_dtype(compute_dtype)?
    .reshape((b, sq, d))?;
    let (sq_k, sk_k, sv_k) = (
        format!("{prefix}.self_attn.q_proj"),
        format!("{prefix}.self_attn.k_proj"),
        format!("{prefix}.self_attn.v_proj"),
    );
    stats
        .record_shared(&[&sq_k, &sk_k, &sv_k], &sa_in)
        .map_err(candle_core::Error::wrap)?;
    let (sa_proj_in, sa_out) =
        block
            .self_attn
            .forward_with_out_proj_input(&sa_in, None, None, Some(rope), (b, sq))?;
    stats
        .record(&format!("{prefix}.self_attn.output_proj"), &sa_proj_in)
        .map_err(candle_core::Error::wrap)?;
    let g_sa = gate_sa.reshape((b, t, 1, 1, d))?.to_dtype(residual_dtype)?;
    x = x.broadcast_add(&sa_out.reshape((b, t, h, w, d))?.broadcast_mul(&g_sa)?)?;

    // Cross-attention
    let (shift_ca, scale_ca, gate_ca) = block.split_mod_2d(&r_ca, adaln_lora)?;
    let ca_in = DiTBlock::modulate(
        &block.norm_cross_attn,
        &x,
        &scale_ca.reshape((b, t, 1, 1, d))?,
        &shift_ca.reshape((b, t, 1, 1, d))?,
    )?
    .to_dtype(compute_dtype)?
    .reshape((b, sq, d))?;
    stats
        .record(&format!("{prefix}.cross_attn.q_proj"), &ca_in)
        .map_err(candle_core::Error::wrap)?;
    let (ck_k, cv_k) = (
        format!("{prefix}.cross_attn.k_proj"),
        format!("{prefix}.cross_attn.v_proj"),
    );
    stats
        .record_shared(&[&ck_k, &cv_k], crossattn_emb)
        .map_err(candle_core::Error::wrap)?;
    let (ca_proj_in, ca_out) = block.cross_attn.forward_with_out_proj_input(
        &ca_in,
        Some(crossattn_emb),
        cached_cross_kv,
        None,
        (b, sq),
    )?;
    stats
        .record(&format!("{prefix}.cross_attn.output_proj"), &ca_proj_in)
        .map_err(candle_core::Error::wrap)?;
    let g_ca = gate_ca.reshape((b, t, 1, 1, d))?.to_dtype(residual_dtype)?;
    x = x.broadcast_add(&ca_out.reshape((b, t, h, w, d))?.broadcast_mul(&g_ca)?)?;

    // MLP
    let (shift_mlp, scale_mlp, gate_mlp) = block.split_mod_2d(&r_mlp, adaln_lora)?;
    let mlp_in = DiTBlock::modulate(
        &block.norm_mlp,
        &x,
        &scale_mlp.reshape((b, t, 1, 1, d))?,
        &shift_mlp.reshape((b, t, 1, 1, d))?,
    )?
    .to_dtype(compute_dtype)?;
    stats
        .record(&format!("{prefix}.mlp.layer1"), &mlp_in)
        .map_err(candle_core::Error::wrap)?;
    let mlp_mid = block.mlp.layer1.forward(&mlp_in)?.gelu_erf()?;
    stats
        .record(&format!("{prefix}.mlp.layer2"), &mlp_mid)
        .map_err(candle_core::Error::wrap)?;
    let mlp_out = block
        .mlp
        .layer2
        .forward(&mlp_mid)?
        .to_dtype(residual_dtype)?;
    let g_mlp = gate_mlp
        .reshape((b, t, 1, 1, d))?
        .to_dtype(residual_dtype)?;
    x.broadcast_add(&mlp_out.broadcast_mul(&g_mlp)?)
}
