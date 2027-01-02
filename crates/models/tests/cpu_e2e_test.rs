use std::sync::Arc;

use anima_core::native::NativeConditioningEntry;
use anima_models::anima::dit::native_dit::NativeAnimaDiT;
use anima_models::anima::{AnimaConfig, LLMAdapterConfig, sample_anima_flow};
use anima_models::common::native::vae::native_upsample_2x_nhwc;
use anima_models::common::native::{
    NativeQwen3Backbone, NativeSamplerKind, NativeSamplerOptions, NativeVaeAttnBlock,
    NativeVaeConv2d, NativeVaeResnetBlock,
};
use anima_models::common::{Qwen3OutputMode, Qwen3VariantConfig, SchedulerKind};
use anima_tensor::{DType, Device, Tensor, WeightStore};
use anyhow::Result;
use foldhash::HashMap as FastMap;

fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + seed * 19 + 7) % 97) as f32 / 97.0 - 0.5) * scale + bias)
        .collect()
}

fn push_t(
    tensors: &mut FastMap<String, Tensor>,
    name: &str,
    shape: &[usize],
    seed: usize,
    scale: f32,
    bias: f32,
    dev: &Device,
) -> Result<()> {
    let n: usize = shape.iter().product();
    let t = Tensor::from_slice(&det(n, seed, scale, bias), shape, dev)?.to_dtype(DType::BF16)?;
    tensors.insert(name.to_string(), t);
    Ok(())
}

fn assert_all_finite(t: &Tensor, label: &str) -> Result<()> {
    let vals = t.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "{label} produced non-finite values"
    );
    Ok(())
}

fn push_adaln(
    tensors: &mut FastMap<String, Tensor>,
    prefix: &str,
    d: usize,
    lora_dim: usize,
    n_chunks: usize,
    seed: usize,
    dev: &Device,
) -> Result<()> {
    push_t(
        tensors,
        &format!("{prefix}.1.weight"),
        &[lora_dim, d],
        seed,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.2.weight"),
        &[n_chunks * d, lora_dim],
        seed + 1,
        0.1,
        0.0,
        dev,
    )
}

fn push_anima_attn(
    tensors: &mut FastMap<String, Tensor>,
    prefix: &str,
    q_dim: usize,
    ctx_dim: usize,
    head_dim: usize,
    seed: usize,
    dev: &Device,
) -> Result<()> {
    push_t(
        tensors,
        &format!("{prefix}.q_proj.weight"),
        &[q_dim, q_dim],
        seed,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.k_proj.weight"),
        &[q_dim, ctx_dim],
        seed + 1,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.v_proj.weight"),
        &[q_dim, ctx_dim],
        seed + 2,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.q_norm.weight"),
        &[head_dim],
        seed + 3,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.k_norm.weight"),
        &[head_dim],
        seed + 4,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.output_proj.weight"),
        &[q_dim, q_dim],
        seed + 5,
        0.1,
        0.0,
        dev,
    )
}

fn push_adapter_attn(
    tensors: &mut FastMap<String, Tensor>,
    prefix: &str,
    q_dim: usize,
    ctx_dim: usize,
    head_dim: usize,
    seed: usize,
    dev: &Device,
) -> Result<()> {
    push_t(
        tensors,
        &format!("{prefix}.q_proj.weight"),
        &[q_dim, q_dim],
        seed,
        0.15,
        0.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.k_proj.weight"),
        &[q_dim, ctx_dim],
        seed + 1,
        0.15,
        0.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.v_proj.weight"),
        &[q_dim, ctx_dim],
        seed + 2,
        0.15,
        0.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.q_norm.weight"),
        &[head_dim],
        seed + 3,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.k_norm.weight"),
        &[head_dim],
        seed + 4,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        tensors,
        &format!("{prefix}.o_proj.weight"),
        &[q_dim, q_dim],
        seed + 5,
        0.15,
        0.0,
        dev,
    )
}

fn build_tiny_qwen3(dev: &Device) -> Result<NativeQwen3Backbone> {
    let cfg = Qwen3VariantConfig {
        name: "tiny-qwen3",
        vocab_size: 64,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        is_vl: false,
    };
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let mut t: FastMap<String, Tensor> = FastMap::default();
    push_t(
        &mut t,
        "embed_tokens.weight",
        &[cfg.vocab_size, cfg.hidden_size],
        1,
        0.2,
        0.0,
        dev,
    )?;
    let p = "layers.0";
    push_t(
        &mut t,
        &format!("{p}.input_layernorm.weight"),
        &[cfg.hidden_size],
        2,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.self_attn.q_proj.weight"),
        &[q_dim, cfg.hidden_size],
        3,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.self_attn.k_proj.weight"),
        &[kv_dim, cfg.hidden_size],
        4,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.self_attn.v_proj.weight"),
        &[kv_dim, cfg.hidden_size],
        5,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.self_attn.o_proj.weight"),
        &[cfg.hidden_size, q_dim],
        6,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.self_attn.q_norm.weight"),
        &[cfg.head_dim],
        7,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.self_attn.k_norm.weight"),
        &[cfg.head_dim],
        8,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.post_attention_layernorm.weight"),
        &[cfg.hidden_size],
        9,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.mlp.gate_proj.weight"),
        &[cfg.intermediate_size, cfg.hidden_size],
        10,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.mlp.up_proj.weight"),
        &[cfg.intermediate_size, cfg.hidden_size],
        11,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        &format!("{p}.mlp.down_proj.weight"),
        &[cfg.hidden_size, cfg.intermediate_size],
        12,
        0.1,
        0.0,
        dev,
    )?;
    push_t(&mut t, "norm.weight", &[cfg.hidden_size], 13, 0.2, 1.0, dev)?;

    let store = Arc::new(WeightStore::from_tensors(t, DType::BF16, dev));
    NativeQwen3Backbone::from_var_prefix(
        cfg,
        Qwen3OutputMode::LastHiddenNormed,
        &store.var_prefix(),
    )
}

fn build_tiny_anima_dit(dev: &Device) -> Result<NativeAnimaDiT> {
    let cfg = AnimaConfig {
        in_channels: 16,
        out_channels: 16,
        patch_spatial: 2,
        patch_temporal: 1,
        concat_padding_mask: true,
        model_channels: 128,
        num_blocks: 1,
        num_heads: 2,
        mlp_ratio: 2.0,
        crossattn_emb_channels: 64,
        adaln_lora_dim: 32,
        adapter: LLMAdapterConfig {
            vocab_size: 64,
            source_dim: 64,
            target_dim: 64,
            model_dim: 64,
            num_layers: 1,
            num_heads: 1,
            mlp_ratio: 2.0,
            use_self_attn: true,
            pad_to_len: 8,
        },
        ..AnimaConfig::default()
    };

    let d = cfg.model_channels;
    let hd = d / cfg.num_heads;
    let d_ff = (d as f64 * cfg.mlp_ratio) as usize;
    let in_ch = cfg.in_channels + usize::from(cfg.concat_padding_mask);
    let patch_in = in_ch * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal;
    let patch_out = cfg.out_channels * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal;

    let mut t: FastMap<String, Tensor> = FastMap::default();
    push_t(
        &mut t,
        "x_embedder.proj.1.weight",
        &[d, patch_in],
        1,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "t_embedder.1.linear_1.weight",
        &[d, d],
        2,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "t_embedder.1.linear_2.weight",
        &[3 * d, d],
        3,
        0.1,
        0.0,
        dev,
    )?;
    push_t(&mut t, "t_embedding_norm.weight", &[d], 4, 0.2, 1.0, dev)?;

    push_anima_attn(&mut t, "blocks.0.self_attn", d, d, hd, 10, dev)?;
    push_anima_attn(
        &mut t,
        "blocks.0.cross_attn",
        d,
        cfg.crossattn_emb_channels,
        hd,
        20,
        dev,
    )?;
    push_t(
        &mut t,
        "blocks.0.mlp.layer1.weight",
        &[d_ff, d],
        30,
        0.1,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "blocks.0.mlp.layer2.weight",
        &[d, d_ff],
        31,
        0.1,
        0.0,
        dev,
    )?;
    push_adaln(
        &mut t,
        "blocks.0.adaln_modulation_self_attn",
        d,
        cfg.adaln_lora_dim,
        3,
        40,
        dev,
    )?;
    push_adaln(
        &mut t,
        "blocks.0.adaln_modulation_cross_attn",
        d,
        cfg.adaln_lora_dim,
        3,
        42,
        dev,
    )?;
    push_adaln(
        &mut t,
        "blocks.0.adaln_modulation_mlp",
        d,
        cfg.adaln_lora_dim,
        3,
        44,
        dev,
    )?;
    push_adaln(
        &mut t,
        "final_layer.adaln_modulation",
        d,
        cfg.adaln_lora_dim,
        2,
        50,
        dev,
    )?;
    push_t(
        &mut t,
        "final_layer.linear.weight",
        &[patch_out, d],
        52,
        0.1,
        0.0,
        dev,
    )?;

    let ac = &cfg.adapter;
    let ahd = ac.model_dim / ac.num_heads;
    let amlp = (ac.model_dim as f64 * ac.mlp_ratio) as usize;
    push_t(
        &mut t,
        "llm_adapter.embed.weight",
        &[ac.vocab_size, ac.target_dim],
        60,
        0.5,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.blocks.0.norm_self_attn.weight",
        &[ac.model_dim],
        61,
        0.2,
        1.0,
        dev,
    )?;
    push_adapter_attn(
        &mut t,
        "llm_adapter.blocks.0.self_attn",
        ac.model_dim,
        ac.model_dim,
        ahd,
        62,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.blocks.0.norm_cross_attn.weight",
        &[ac.model_dim],
        70,
        0.2,
        1.0,
        dev,
    )?;
    push_adapter_attn(
        &mut t,
        "llm_adapter.blocks.0.cross_attn",
        ac.model_dim,
        ac.source_dim,
        ahd,
        71,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.blocks.0.norm_mlp.weight",
        &[ac.model_dim],
        80,
        0.2,
        1.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.blocks.0.mlp.0.weight",
        &[amlp, ac.model_dim],
        81,
        0.15,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.blocks.0.mlp.0.bias",
        &[amlp],
        82,
        0.05,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.blocks.0.mlp.2.weight",
        &[ac.model_dim, amlp],
        83,
        0.15,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.blocks.0.mlp.2.bias",
        &[ac.model_dim],
        84,
        0.05,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.out_proj.weight",
        &[ac.target_dim, ac.model_dim],
        85,
        0.15,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.out_proj.bias",
        &[ac.target_dim],
        86,
        0.05,
        0.0,
        dev,
    )?;
    push_t(
        &mut t,
        "llm_adapter.norm.weight",
        &[ac.target_dim],
        87,
        0.2,
        1.0,
        dev,
    )?;

    let store = Arc::new(WeightStore::from_tensors(t, DType::BF16, dev));
    NativeAnimaDiT::from_var_prefix(cfg, &store.var_prefix())
}

fn push_gn(
    t: &mut FastMap<String, Tensor>,
    p: &str,
    c: usize,
    seed: usize,
    dev: &Device,
) -> Result<()> {
    push_t(t, &format!("{p}.weight"), &[c], seed, 0.2, 1.0, dev)?;
    push_t(t, &format!("{p}.bias"), &[c], seed + 1, 0.05, 0.0, dev)
}

fn push_conv(
    t: &mut FastMap<String, Tensor>,
    p: &str,
    out_c: usize,
    in_c: usize,
    kh: usize,
    seed: usize,
    dev: &Device,
) -> Result<()> {
    push_t(
        t,
        &format!("{p}.weight"),
        &[out_c, in_c, kh, kh],
        seed,
        0.1,
        0.0,
        dev,
    )?;
    push_t(t, &format!("{p}.bias"), &[out_c], seed + 1, 0.05, 0.0, dev)
}

#[test]
fn cpu_e2e_qwen3_anima_sampler_and_vae_blocks() -> Result<()> {
    let dev = Device::Cpu;

    // 1. Qwen3 text encoder backbone forward
    let qwen = build_tiny_qwen3(&dev)?;
    let pos_embeds = qwen.forward_tokens(&[1, 5, 12, 7], &[1, 1, 1, 1], &[0, 1, 2, 3], &dev)?;
    let neg_embeds = qwen.forward_tokens(&[2, 3, 4, 8], &[1, 1, 1, 1], &[0, 1, 2, 3], &dev)?;
    assert_eq!(pos_embeds.dims(), &[1, 4, 64]);
    assert_all_finite(&pos_embeds, "qwen3 pos")?;
    assert_all_finite(&neg_embeds, "qwen3 neg")?;

    // 2. Anima DiT + LLMAdapter + 2-step CFG Flow-Matching sampler
    let mut pos = NativeConditioningEntry::new(pos_embeds);
    pos.t5xxl_ids = Some(Tensor::from_slice(&[1u32, 2, 3, 4], (4,), &dev)?);
    pos.t5xxl_weights = Some(Tensor::from_slice(&[1.0f32, 1.2, 0.8, 1.0], (4,), &dev)?);
    let mut neg = NativeConditioningEntry::new(neg_embeds);
    neg.t5xxl_ids = Some(Tensor::from_slice(&[5u32, 6, 7, 8], (4,), &dev)?);
    neg.t5xxl_weights = Some(Tensor::from_slice(&[1.0f32, 1.0, 1.0, 1.0], (4,), &dev)?);

    let dit = build_tiny_anima_dit(&dev)?;
    let opts = NativeSamplerOptions {
        width: 32,
        height: 32,
        steps: 2,
        cfg: 4.5,
        shift: 3.0,
        seed: 7,
        sampler: NativeSamplerKind::DpmPlusPlus2M,
        scheduler: SchedulerKind::Simple,
        denoise: 1.0,
        ..Default::default()
    };
    let mut steps_seen = 0usize;
    let latent = sample_anima_flow(&dit, &pos, Some(&neg), &opts, &dev, |_, _, _, _| {
        steps_seen += 1;
        true
    })?;
    assert_eq!(steps_seen, 2);
    assert_eq!(latent.dims(), &[1, 16, 4, 4]);
    assert_all_finite(&latent, "anima sampled latent")?;

    // 3. NHWC VAE decode block chain (16ch latent -> 32ch resblock -> mid attn -> 2x upsample -> 3ch RGB)
    let mut vt: FastMap<String, Tensor> = FastMap::default();
    push_conv(&mut vt, "conv_in", 32, 16, 3, 100, &dev)?;
    push_gn(&mut vt, "res.norm1", 32, 102, &dev)?;
    push_conv(&mut vt, "res.conv1", 32, 32, 3, 104, &dev)?;
    push_gn(&mut vt, "res.norm2", 32, 106, &dev)?;
    push_conv(&mut vt, "res.conv2", 32, 32, 3, 108, &dev)?;
    push_gn(&mut vt, "attn.norm", 32, 110, &dev)?;
    push_conv(&mut vt, "attn.q", 32, 32, 1, 112, &dev)?;
    push_conv(&mut vt, "attn.k", 32, 32, 1, 114, &dev)?;
    push_conv(&mut vt, "attn.v", 32, 32, 1, 116, &dev)?;
    push_conv(&mut vt, "attn.proj_out", 32, 32, 1, 118, &dev)?;
    push_conv(&mut vt, "conv_out", 3, 32, 3, 120, &dev)?;
    let vstore = Arc::new(WeightStore::from_tensors(vt, DType::BF16, &dev));
    let vb = vstore.var_prefix();

    let conv_in = NativeVaeConv2d::load(&vb.pp("conv_in"), 32, 16, 3, 1)?;
    let res = NativeVaeResnetBlock::load(&vb.pp("res"), 32, 32)?;
    let attn = NativeVaeAttnBlock::load(&vb.pp("attn"), 32)?;
    let conv_out = NativeVaeConv2d::load(&vb.pp("conv_out"), 3, 32, 3, 1)?;

    let lat_nhwc = latent
        .to_dtype(DType::BF16)?
        .permute(&[0, 2, 3, 1])?
        .contiguous()?;
    let h = conv_in.forward(&lat_nhwc, None)?;
    let h = res.forward(&h)?;
    let h = attn.forward(&h)?;
    let h = native_upsample_2x_nhwc(&h)?;
    let rgb = conv_out.forward(&h, None)?;
    assert_eq!(rgb.dims(), &[1, 8, 8, 3]);
    assert_all_finite(&rgb, "vae rgb")?;

    Ok(())
}

#[test]
fn cpu_native_linear_nvfp4_svd_and_mxfp8() -> Result<()> {
    use anima_models::common::native::NativeLinearLayer;
    use anima_models::common::quant::to_blocked;

    let dev = Device::Cpu;
    let (m, n, k, rank) = (4usize, 128usize, 64usize, 4usize);
    let x = Tensor::from_slice(&det(m * k, 1, 1.0, 0.0), (m, k), &dev)?.to_dtype(DType::BF16)?;

    // NVFP4 + SVD low-rank branch
    let scale_cols_f4 = k / 16;
    let w_fp4 = Tensor::from_slice(&vec![0x2Au8; n * (k / 2)], (n, k / 2), &dev)?;
    let s_f4_blk = to_blocked(&vec![0x38u8; n * scale_cols_f4], n, scale_cols_f4);
    let s_f4 = Tensor::from_slice(
        &s_f4_blk,
        (n.div_ceil(128) * 128, scale_cols_f4.div_ceil(4) * 4),
        &dev,
    )?;
    let base_f4 = NativeLinearLayer::Nvfp4 {
        weight: w_fp4,
        scale: s_f4,
        scale_2: 0.25,
    };
    let down_t =
        Tensor::from_slice(&det(k * rank, 2, 0.2, 0.0), (k, rank), &dev)?.to_dtype(DType::BF16)?;
    let up_t =
        Tensor::from_slice(&det(rank * n, 3, 0.2, 0.0), (rank, n), &dev)?.to_dtype(DType::BF16)?;
    let svd_layer = NativeLinearLayer::SvdBranch {
        base: Box::new(base_f4),
        down_t,
        up_t,
    };
    let y_svd = svd_layer.forward(&x)?;
    assert_eq!(y_svd.dims(), &[m, n]);
    assert_all_finite(&y_svd, "nvfp4 svd cpu")?;

    // MXFP8
    let scale_cols_f8 = k / 32;
    let w_fp8 = Tensor::from_slice(&vec![0x38u8; n * k], (n, k), &dev)?;
    let s_f8_blk = to_blocked(&vec![125u8; n * scale_cols_f8], n, scale_cols_f8);
    let s_f8 = Tensor::from_slice(
        &s_f8_blk,
        (n.div_ceil(128) * 128, scale_cols_f8.div_ceil(4) * 4),
        &dev,
    )?;
    let mxfp8_layer = NativeLinearLayer::Mxfp8 {
        weight: w_fp8,
        scale: s_f8,
    };
    let y_f8 = mxfp8_layer.forward(&x)?;
    assert_eq!(y_f8.dims(), &[m, n]);
    assert_all_finite(&y_f8, "mxfp8 cpu")?;
    Ok(())
}
