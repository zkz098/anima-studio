use super::block::load_linear_layer;
use crate::common::{LinearLayer, NativeQuantWeights, apply_split_half_rope};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;

pub(super) fn apply_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16 {
        return anima_cuda_ops::fused_rmsnorm_bf16(x, weight, eps as f32);
    }
    let orig_dtype = x.dtype();
    let xf = match orig_dtype {
        DType::F32 | DType::F64 => x.clone(),
        _ => x.to_dtype(DType::F32)?,
    };
    let last_dim = xf.rank().saturating_sub(1);
    let norm = (xf.sqr()?.mean_keepdim(last_dim)? + eps)?.sqrt()?;
    let wf = if weight.dtype() != xf.dtype() {
        weight.to_dtype(xf.dtype())?
    } else {
        weight.clone()
    };
    let out = xf.broadcast_div(&norm)?.broadcast_mul(&wf)?;
    if out.dtype() != orig_dtype {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
}

#[derive(Debug, Clone)]

pub(super) enum QkvProj {
    Fused(LinearLayer),
    Separate {
        q: LinearLayer,
        k: LinearLayer,
        v: LinearLayer,
    },
}

#[derive(Debug, Clone)]
pub(super) struct DiTAttention {
    pub(super) is_self_attn: bool,
    pub(super) n_heads: usize,
    pub(super) head_dim: usize,
    pub(super) qkv: QkvProj,
    pub(super) q_norm_w: Tensor,
    pub(super) k_norm_w: Tensor,
    pub(super) output_proj: LinearLayer,
}

impl DiTAttention {
    pub(super) fn new(
        query_dim: usize,
        context_dim: Option<usize>,
        n_heads: usize,
        head_dim: usize,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        key_prefix: &str,
    ) -> Result<Self> {
        let is_self_attn = context_dim.is_none();
        let ctx_dim = context_dim.unwrap_or(query_dim);
        let inner_dim = n_heads * head_dim;
        let q_proj = load_linear_layer(
            query_dim,
            inner_dim,
            vb.pp("q_proj"),
            quant,
            &format!("{key_prefix}.q_proj"),
        )?;
        let k_proj = load_linear_layer(
            ctx_dim,
            inner_dim,
            vb.pp("k_proj"),
            quant,
            &format!("{key_prefix}.k_proj"),
        )?;
        let v_proj = load_linear_layer(
            ctx_dim,
            inner_dim,
            vb.pp("v_proj"),
            quant,
            &format!("{key_prefix}.v_proj"),
        )?;
        let qkv = if is_self_attn && std::env::var_os("ANIMA_NO_NVFP4_FUSED_QKV").is_none() {
            match LinearLayer::fuse_three(&q_proj, &k_proj, &v_proj)? {
                Some(fused) => QkvProj::Fused(fused),
                None => QkvProj::Separate {
                    q: q_proj,
                    k: k_proj,
                    v: v_proj,
                },
            }
        } else {
            QkvProj::Separate {
                q: q_proj,
                k: k_proj,
                v: v_proj,
            }
        };
        Ok(Self {
            is_self_attn,
            n_heads,
            head_dim,
            qkv,
            q_norm_w: vb.pp("q_norm").get(head_dim, "weight")?,
            k_norm_w: vb.pp("k_norm").get(head_dim, "weight")?,
            output_proj: load_linear_layer(
                inner_dim,
                query_dim,
                vb.pp("output_proj"),
                quant,
                &format!("{key_prefix}.output_proj"),
            )?,
        })
    }

    pub(super) fn is_nvfp4_qkv(&self) -> bool {
        match &self.qkv {
            QkvProj::Fused(l) => l.is_nvfp4(),
            QkvProj::Separate { q, k, v } => q.is_nvfp4() && k.is_nvfp4() && v.is_nvfp4(),
        }
    }

    pub(super) fn is_mxfp8_qkv(&self) -> bool {
        match &self.qkv {
            QkvProj::Fused(l) => l.is_mxfp8(),
            QkvProj::Separate { q, k, v } => q.is_mxfp8() && k.is_mxfp8() && v.is_mxfp8(),
        }
    }

    pub(super) fn q_nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32)> {
        match &self.qkv {
            QkvProj::Separate { q, .. } => q.nvfp4_parts(),
            QkvProj::Fused(_) => None,
        }
    }

    pub(super) fn q_mxfp8_parts(&self) -> Option<(&Tensor, &Tensor)> {
        match &self.qkv {
            QkvProj::Separate { q, .. } => q.mxfp8_parts(),
            QkvProj::Fused(_) => None,
        }
    }

    pub(super) fn has_timestep_gated_lora(&self) -> bool {
        let qkv_g = match &self.qkv {
            QkvProj::Fused(l) => l.has_timestep_gated_lora(),
            QkvProj::Separate { q, k, v } => {
                q.has_timestep_gated_lora()
                    || k.has_timestep_gated_lora()
                    || v.has_timestep_gated_lora()
            }
        };
        qkv_g || self.output_proj.has_timestep_gated_lora()
    }

    pub(super) fn update_lora_strengths(&mut self, strengths: &[f32]) -> Result<bool> {
        let mut ok = match &mut self.qkv {
            QkvProj::Fused(l) => l.update_lora_strengths(strengths)?,
            QkvProj::Separate { q, k, v } => {
                q.update_lora_strengths(strengths)?
                    && k.update_lora_strengths(strengths)?
                    && v.update_lora_strengths(strengths)?
            }
        };
        ok &= self.output_proj.update_lora_strengths(strengths)?;
        Ok(ok)
    }

    pub(super) fn can_use_fused_qkv_bshd(&self, x: &Tensor) -> bool {
        anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && x.dtype() == DType::BF16
            && matches!(
                anima_cuda_ops::selected_attn_backend(),
                anima_cuda_ops::AttnBackend::Sage
                    | anima_cuda_ops::AttnBackend::Fa2
                    | anima_cuda_ops::AttnBackend::CutileAot
            )
            && matches!(self.head_dim, 64 | 128)
            && (self.n_heads * self.head_dim).is_multiple_of(8)
    }

    pub(super) fn run_fused_qkv_attn_bshd(
        &self,
        qkv: &Tensor,
        rope: &(Tensor, Tensor),
        b: usize,
        sq: usize,
    ) -> Result<Tensor> {
        let inner = self.n_heads * self.head_dim;
        let scale = (self.head_dim as f64).powf(-0.5) as f32;
        let (cos, sin) = rope;
        let out = if anima_cuda_ops::selected_attn_backend() == anima_cuda_ops::AttnBackend::Sage
            && sq >= 2048
            && self.head_dim == 128
            && std::env::var_os("ANIMA_NO_SAGE_QKV_ROPE").is_none()
        {
            anima_cuda_ops::sage2pp_qkv_rope_bshd_bf16(
                qkv,
                &self.q_norm_w,
                &self.k_norm_w,
                cos,
                sin,
                b,
                sq,
                self.n_heads,
                self.head_dim,
                1e-6,
                scale,
            )?
        } else {
            let q = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                qkv,
                &self.q_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                3 * inner,
                0,
                1e-6,
            )?;
            let k = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                qkv,
                &self.k_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                3 * inner,
                inner,
                1e-6,
            )?;
            anima_cuda_ops::attn_bshd_strided_v_auto(
                &q,
                &k,
                qkv,
                3 * inner,
                2 * inner,
                scale,
                false,
            )?
        };
        let out = out.reshape((b, sq, inner))?;
        self.output_proj.forward(&out)
    }

    pub(super) fn forward_self_attn_mxfp8_packed(
        &self,
        x: &Tensor,
        mod_sum: &Tensor,
        rope: &(Tensor, Tensor),
        b_sq: (usize, usize),
    ) -> Result<Tensor> {
        let (b, sq) = b_sq;

        if let QkvProj::Fused(ref qkv_layer) = self.qkv
            && let Some((wqkv, wqkvs)) = qkv_layer.mxfp8_parts()
            && self.can_use_fused_qkv_bshd(x)
        {
            let qkv =
                anima_cuda_ops::adaln_mxfp8_linear_packed(x, mod_sum, wqkv, wqkvs, 1e-6, &[b, sq])?;
            return self.run_fused_qkv_attn_bshd(&qkv, rope, b, sq);
        }

        let sa_in = anima_cuda_ops::fused_adaln_layernorm_packed_bf16(x, mod_sum, 1e-6)?
            .reshape((b, sq, self.n_heads * self.head_dim))?;
        if let Some(fused_out) = self.forward_self_attn_fused_qkv_bshd(&sa_in, rope, (b, sq))? {
            Ok(fused_out)
        } else {
            self.forward_with_prequant(&sa_in, None, None, None, Some(rope), (b, sq))
        }
    }

    pub(super) fn forward_self_attn_fused_qkv_bshd(
        &self,
        sa_in: &Tensor,
        rope: &(Tensor, Tensor),
        b_sq: (usize, usize),
    ) -> Result<Option<Tensor>> {
        let QkvProj::Fused(ref qkv_layer) = self.qkv else {
            return Ok(None);
        };
        if !self.can_use_fused_qkv_bshd(sa_in) {
            return Ok(None);
        }
        let qkv = qkv_layer.forward(sa_in)?; // [B, S, 3*inner]
        Ok(Some(
            self.run_fused_qkv_attn_bshd(&qkv, rope, b_sq.0, b_sq.1)?,
        ))
    }

    pub(super) fn precompute_kv_bshd(&self, ctx: &Tensor) -> Result<(Tensor, Tensor)> {
        let QkvProj::Separate {
            k: k_proj,
            v: v_proj,
            ..
        } = &self.qkv
        else {
            candle_core::bail!("precompute_kv_bshd called on fused self-attn QKV layer");
        };
        let (b, sk, _) = ctx.dims3()?;
        let k = k_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        let k = apply_rms_norm(&k, &self.k_norm_w, 1e-6)?;
        let v = v_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        Ok((k, v))
    }

    /// Minimal cross-attention KV precomputation for CPU-offloaded blocks:
    /// uploads ONLY `k_proj`, `v_proj`, and `k_norm_w` (skipping `q_proj` and `output_proj`).
    pub(super) fn precompute_kv_bshd_from_cpu(
        &self,
        ctx: &Tensor,
        gpu: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let QkvProj::Separate {
            k: k_proj,
            v: v_proj,
            ..
        } = &self.qkv
        else {
            candle_core::bail!("precompute_kv_bshd_from_cpu called on fused self-attn QKV layer");
        };
        let k_gpu = k_proj.clone_to_device(gpu)?;
        let v_gpu = v_proj.clone_to_device(gpu)?;
        let kn_gpu = self.k_norm_w.to_device(gpu)?;
        let (b, sk, _) = ctx.dims3()?;
        let k = k_gpu
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        let k = apply_rms_norm(&k, &kn_gpu, 1e-6)?;
        let v = v_gpu
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        Ok((k, v))
    }

    pub(super) fn forward_self_attn_nvfp4_packed(
        &self,
        x: &Tensor,
        mod_sum: &Tensor,
        rope: &(Tensor, Tensor),
        b_sq: (usize, usize),
    ) -> Result<Tensor> {
        let (b, sq) = b_sq;
        let inner = self.n_heads * self.head_dim;
        let scale = (self.head_dim as f64).powf(-0.5) as f32;

        // Fast fused N=6144 QKV GEMM path when NVFP4 Q/K/V weights were unified at load time.
        if let QkvProj::Fused(ref qkv_layer) = self.qkv
            && let Some((wqkv, wqkvs, s2qkv)) = qkv_layer.nvfp4_parts()
        {
            let qkv = anima_cuda_ops::adaln_nvfp4_linear_packed(
                x,
                mod_sum,
                wqkv,
                wqkvs,
                s2qkv,
                1e-6,
                &[b, sq],
            )?; // [B, S, 3*inner]
            if self.can_use_fused_qkv_bshd(x) {
                return self.run_fused_qkv_attn_bshd(&qkv, rope, b, sq);
            }
            let q_bshd = qkv.narrow(2, 0, inner)?.contiguous()?.reshape((
                b,
                sq,
                self.n_heads,
                self.head_dim,
            ))?;
            let k_bshd = qkv.narrow(2, inner, inner)?.contiguous()?.reshape((
                b,
                sq,
                self.n_heads,
                self.head_dim,
            ))?;
            let v_bshd = qkv.narrow(2, 2 * inner, inner)?.contiguous()?.reshape((
                b,
                sq,
                self.n_heads,
                self.head_dim,
            ))?;
            let v = v_bshd.transpose(1, 2)?.contiguous()?;
            let mut q = apply_rms_norm(&q_bshd, &self.q_norm_w, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let mut k = apply_rms_norm(&k_bshd, &self.k_norm_w, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let (cos, sin) = rope;
            q = apply_split_half_rope(&q, cos, sin)?;
            k = apply_split_half_rope(&k, cos, sin)?;
            let out = if anima_cuda_ops::supports_flash_attn(&q) {
                anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale, false)?
            } else {
                let attn = (q.matmul(&k.transpose(2, 3)?)? * (scale as f64))?;
                let attn = candle_nn::ops::softmax_last_dim(&attn)?;
                attn.matmul(&v)?
            };
            let out = out.transpose(1, 2)?.contiguous()?.reshape((b, sq, inner))?;
            return self.output_proj.forward(&out);
        }

        let QkvProj::Separate {
            q: q_proj,
            k: k_proj,
            v: v_proj,
        } = &self.qkv
        else {
            unreachable!()
        };
        let (wq, wqs, s2q) = q_proj.nvfp4_parts().expect("NVFP4 q_proj");
        let (wk, wks, s2k) = k_proj.nvfp4_parts().expect("NVFP4 k_proj");
        let (wv, wvs, s2v) = v_proj.nvfp4_parts().expect("NVFP4 v_proj");
        let (q_lin, k_lin, v_lin) = anima_cuda_ops::adaln_nvfp4_qkv_packed(
            x, mod_sum, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, 1e-6, b, sq,
        )?;
        let q_bshd = q_lin.reshape((b, sq, self.n_heads, self.head_dim))?;
        let k_bshd = k_lin.reshape((b, sq, self.n_heads, self.head_dim))?;
        let v_bshd = v_lin.reshape((b, sq, self.n_heads, self.head_dim))?;
        if anima_cuda_ops::supports_flash_attn_bshd(&q_bshd) {
            let (cos, sin) = rope;
            let q = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &q_bshd,
                &self.q_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                inner,
                0,
                1e-6,
            )?;
            let k = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &k_bshd,
                &self.k_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                inner,
                0,
                1e-6,
            )?;
            let out = anima_cuda_ops::attn_bshd_auto(&q, &k, &v_bshd, scale, false)?;
            let out = out.reshape((b, sq, inner))?;
            return self.output_proj.forward(&out);
        }
        let v = v_bshd.transpose(1, 2)?.contiguous()?;
        let mut q = apply_rms_norm(&q_bshd, &self.q_norm_w, 1e-6)?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = apply_rms_norm(&k_bshd, &self.k_norm_w, 1e-6)?
            .transpose(1, 2)?
            .contiguous()?;
        let (cos, sin) = rope;
        q = apply_split_half_rope(&q, cos, sin)?;
        k = apply_split_half_rope(&k, cos, sin)?;
        let out = if anima_cuda_ops::supports_flash_attn(&q) {
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale, false)?
        } else {
            let attn = (q.matmul(&k.transpose(2, 3)?)? * (scale as f64))?;
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, sq, inner))?;
        self.output_proj.forward(&out)
    }

    pub(super) fn resolve_q_and_fused_kv(
        &self,
        x: &Tensor,
        q_override: Option<Tensor>,
        cached_kv: Option<&(Tensor, Tensor)>,
        b: usize,
        sq: usize,
        sk: usize,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let inner = self.n_heads * self.head_dim;
        match (&self.qkv, q_override) {
            (QkvProj::Fused(qkv_layer), None) if cached_kv.is_none() => {
                let qkv = qkv_layer.forward(x)?;
                let q = qkv.narrow(2, 0, inner)?.contiguous()?.reshape((
                    b,
                    sq,
                    self.n_heads,
                    self.head_dim,
                ))?;
                let k = qkv.narrow(2, inner, inner)?.contiguous()?.reshape((
                    b,
                    sk,
                    self.n_heads,
                    self.head_dim,
                ))?;
                let v = qkv.narrow(2, 2 * inner, inner)?.contiguous()?.reshape((
                    b,
                    sk,
                    self.n_heads,
                    self.head_dim,
                ))?;
                Ok((q, Some((k, v))))
            }
            (_, Some(q_pre)) => Ok((q_pre.reshape((b, sq, self.n_heads, self.head_dim))?, None)),
            (QkvProj::Separate { q: q_proj, .. }, None) => Ok((
                q_proj
                    .forward(x)?
                    .reshape((b, sq, self.n_heads, self.head_dim))?,
                None,
            )),
            (QkvProj::Fused(_), None) => {
                candle_core::bail!("fused QKV layer cannot be used with cached_kv")
            }
        }
    }

    pub(super) fn resolve_kv_bshd(
        &self,
        ctx: &Tensor,
        fused_kv: Option<(Tensor, Tensor)>,
        b: usize,
        sk: usize,
    ) -> Result<(Tensor, Tensor)> {
        if let Some(pair) = fused_kv {
            return Ok(pair);
        }
        match &self.qkv {
            QkvProj::Separate {
                k: k_proj,
                v: v_proj,
                ..
            } => Ok((
                k_proj
                    .forward(ctx)?
                    .reshape((b, sk, self.n_heads, self.head_dim))?,
                v_proj
                    .forward(ctx)?
                    .reshape((b, sk, self.n_heads, self.head_dim))?,
            )),
            QkvProj::Fused(_) => unreachable!(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_bshd_flash_attn(
        &self,
        q: Tensor,
        ctx: &Tensor,
        fused_kv: Option<(Tensor, Tensor)>,
        cached_kv: Option<&(Tensor, Tensor)>,
        rope: Option<&(Tensor, Tensor)>,
        b: usize,
        sq: usize,
        sk: usize,
        scale: f64,
    ) -> Result<Tensor> {
        let inner = self.n_heads * self.head_dim;
        let (q, k, v) = if let Some((k_normed, v_bshd)) = cached_kv
            && !self.is_self_attn
        {
            (
                apply_rms_norm(&q, &self.q_norm_w, 1e-6)?,
                k_normed.clone(),
                v_bshd.clone(),
            )
        } else {
            let (k, v) = self.resolve_kv_bshd(ctx, fused_kv, b, sk)?;
            let (qn, kn) = if self.is_self_attn
                && let Some((cos, sin)) = rope
            {
                (
                    anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                        &q,
                        &self.q_norm_w,
                        cos,
                        sin,
                        self.n_heads,
                        self.head_dim,
                        inner,
                        0,
                        1e-6,
                    )?,
                    anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                        &k,
                        &self.k_norm_w,
                        cos,
                        sin,
                        self.n_heads,
                        self.head_dim,
                        inner,
                        0,
                        1e-6,
                    )?,
                )
            } else {
                (
                    apply_rms_norm(&q, &self.q_norm_w, 1e-6)?,
                    apply_rms_norm(&k, &self.k_norm_w, 1e-6)?,
                )
            };
            (qn, kn, v)
        };
        let out = anima_cuda_ops::attn_bshd_auto(&q, &k, &v, scale as f32, false)?;
        self.output_proj.forward(&out.reshape((b, sq, inner))?)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_sdpa_fallback(
        &self,
        q: Tensor,
        ctx: &Tensor,
        fused_kv: Option<(Tensor, Tensor)>,
        cached_kv: Option<&(Tensor, Tensor)>,
        rope: Option<&(Tensor, Tensor)>,
        b: usize,
        sq: usize,
        sk: usize,
        scale: f64,
    ) -> Result<Tensor> {
        let (k_normed, v_bshd) = if let Some((ck, cv)) = cached_kv
            && !self.is_self_attn
        {
            (ck.clone(), cv.clone())
        } else {
            let (k, v) = self.resolve_kv_bshd(ctx, fused_kv, b, sk)?;
            (apply_rms_norm(&k, &self.k_norm_w, 1e-6)?, v)
        };
        let v = v_bshd.transpose(1, 2)?.contiguous()?;
        let mut q = apply_rms_norm(&q, &self.q_norm_w, 1e-6)?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = k_normed.transpose(1, 2)?.contiguous()?;
        if self.is_self_attn
            && let Some((cos, sin)) = rope
        {
            q = apply_split_half_rope(&q, cos, sin)?;
            k = apply_split_half_rope(&k, cos, sin)?;
        }
        let out = if anima_cuda_ops::supports_flash_attn(&q) {
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale as f32, false)?
        } else {
            let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, sq, self.n_heads * self.head_dim))?;
        self.output_proj.forward(&out)
    }

    pub(super) fn forward_with_prequant(
        &self,
        x: &Tensor,
        q_override: Option<Tensor>,
        context: Option<&Tensor>,
        cached_kv: Option<&(Tensor, Tensor)>,
        rope: Option<&(Tensor, Tensor)>,
        b_sq: (usize, usize),
    ) -> Result<Tensor> {
        let (b, sq) = b_sq;
        let sk = cached_kv
            .map(|(k, _)| k.dims()[1])
            .or_else(|| context.map(|c| c.dims()[1]))
            .unwrap_or(sq);
        let ctx = context.unwrap_or(x);
        let (q, fused_kv) = self.resolve_q_and_fused_kv(x, q_override, cached_kv, b, sq, sk)?;
        let scale = (self.head_dim as f64).powf(-0.5);

        // Zero-transpose [B, S, H, D] fast path for Official FlashAttention-2 / Sage2++ on CUDA BF16.
        if anima_cuda_ops::supports_flash_attn_bshd(&q) {
            return self
                .forward_bshd_flash_attn(q, ctx, fused_kv, cached_kv, rope, b, sq, sk, scale);
        }
        self.forward_sdpa_fallback(q, ctx, fused_kv, cached_kv, rope, b, sq, sk, scale)
    }

    /// Run attention and return `(output_proj_input, final_output)` for activation calibration.
    pub(super) fn forward_with_out_proj_input(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        cached_kv: Option<&(Tensor, Tensor)>,
        rope: Option<&(Tensor, Tensor)>,
        b_sq: (usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let (b, sq) = b_sq;
        let sk = cached_kv
            .map(|(k, _)| k.dims()[1])
            .or_else(|| context.map(|c| c.dims()[1]))
            .unwrap_or(sq);
        let ctx = context.unwrap_or(x);
        let (q, fused_kv) = self.resolve_q_and_fused_kv(x, None, cached_kv, b, sq, sk)?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let inner = self.n_heads * self.head_dim;

        let (k_normed, v_bshd) = if let Some((ck, cv)) = cached_kv
            && !self.is_self_attn
        {
            (ck.clone(), cv.clone())
        } else {
            let (k, v) = self.resolve_kv_bshd(ctx, fused_kv, b, sk)?;
            (apply_rms_norm(&k, &self.k_norm_w, 1e-6)?, v)
        };
        let v = v_bshd.transpose(1, 2)?.contiguous()?;
        let mut q = apply_rms_norm(&q, &self.q_norm_w, 1e-6)?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = k_normed.transpose(1, 2)?.contiguous()?;
        if self.is_self_attn
            && let Some((cos, sin)) = rope
        {
            q = apply_split_half_rope(&q, cos, sin)?;
            k = apply_split_half_rope(&k, cos, sin)?;
        }
        let attn_out = if anima_cuda_ops::supports_flash_attn(&q) {
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale as f32, false)?
        } else {
            let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let proj_in = attn_out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, sq, inner))?;
        let final_out = self.output_proj.forward(&proj_in)?;
        Ok((proj_in, final_out))
    }
}
