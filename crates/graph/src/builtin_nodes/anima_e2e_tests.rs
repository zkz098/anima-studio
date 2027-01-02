use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use anima_core::{
    ConditioningEntry, LatentTensor, NodeSchema, ParsedPrompt, ServerEvent, TextEncoder, Value,
};
use anima_models::anima::dit::native_dit::NativeAnimaDiT;
use anima_models::anima::{AnimaConfig, LLMAdapterConfig};
use anima_models::common::native::default_cuda_device;
use anima_tensor::{DType, Device, Tensor, WeightStore};
use anima_weights::ModelPatcher;
use anyhow::Result;
use foldhash::HashMap as FastMap;
use tokio_util::sync::CancellationToken;

use super::native_nodes::LoadedNativeDit;
use super::nodes::{KSamplerNode, TextEncodeNode};
use super::pool::ModelPool;
use crate::registry::{ExecutionContext, NodeExecutor};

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

fn build_tiny_anima_dit(dev: &Device) -> Result<NativeAnimaDiT> {
    // Deliberately match `source_dim == target_dim == crossattn_emb_channels == 64`
    // to reproduce the real 1024 == 1024 shape-compatibility hazard.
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

    // LLMAdapter weights under `llm_adapter.*`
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
    let dit = NativeAnimaDiT::from_var_prefix(cfg, &store.var_prefix())?;
    assert!(dit.has_llm_adapter());
    Ok(dit)
}

struct MockAnimaTextEncoder {
    embeds: Vec<f32>,
    t5_ids: Option<Vec<u32>>,
    t5_weights: Option<Vec<f32>>,
}

impl TextEncoder for MockAnimaTextEncoder {
    fn name(&self) -> &str {
        "mock-anima-te"
    }

    fn encode(&self, _prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>> {
        let embeds = Tensor::from_slice(&self.embeds, (1, 4, 64), device)?.to_dtype(DType::BF16)?;
        let mut entry = ConditioningEntry::new(embeds);
        if let Some(ids) = &self.t5_ids {
            entry.t5xxl_ids = Some(Tensor::from_slice(ids, (ids.len(),), &Device::Cpu)?);
        }
        if let Some(w) = &self.t5_weights {
            entry.t5xxl_weights = Some(Tensor::from_slice(w, (w.len(),), &Device::Cpu)?);
        }
        Ok(vec![entry])
    }
}

fn stub_schema(id: &str, name: &str, category: &str) -> NodeSchema {
    NodeSchema {
        id: id.into(),
        display_name: name.into(),
        category: category.into(),
        description: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        custom_ui: None,
    }
}

#[test]
fn native_anima_graph_ksampler_enforces_adapter_and_changes_output_gpu() -> Result<()> {
    let dev = default_cuda_device()?;
    let dit = build_tiny_anima_dit(&dev)?;
    let fake_dit_path = PathBuf::from("synthetic_tiny_anima_dit.safetensors");

    let pool = Arc::new(ModelPool::default());
    *pool.native_dit.lock().unwrap_or_else(|e| e.into_inner()) = Some((
        fake_dit_path.clone(),
        LoadedNativeDit::Anima(Arc::new(RwLock::new(dit))),
    ));

    let text_node = TextEncodeNode {
        schema: stub_schema("anima.TextEncode", "Text Encode", "conditioning"),
        device: dev.clone(),
    };
    let ksampler = KSamplerNode {
        schema: stub_schema("anima.KSampler", "KSampler", "sampling"),
        device: dev.clone(),
        dtype: DType::BF16,
        pool,
    };

    let cancel = CancellationToken::new();
    let noop_emit = |_: ServerEvent| {};
    let ctx = ExecutionContext {
        job_id: "test-job",
        node_id: "test-node",
        workflow_json: None,
        cancel: &cancel,
        emit: &noop_emit,
    };
    let model_val = Value::Model(Arc::new(ModelPatcher::new("anima", &fake_dit_path)));
    let latent_val = Value::Latent(Arc::new(LatentTensor::new(
        Tensor::zeros((1, 16, 4, 4), DType::F32, &dev)?,
        16,
        8,
    )));
    let base_qwen = det(4 * 64, 100, 0.4, 0.0);
    let neg_qwen = det(4 * 64, 200, 0.4, 0.0);

    let ksampler_params = HashMap::from([
        ("steps".to_string(), serde_json::json!(2)),
        ("cfg".to_string(), serde_json::json!(4.5)),
        ("shift".to_string(), serde_json::json!(3.0)),
        ("seed".to_string(), serde_json::json!(42)),
        ("sampler_name".to_string(), serde_json::json!("euler")),
        ("scheduler".to_string(), serde_json::json!("simple")),
    ]);

    // 1. Fail-fast check: ConditioningEntry without `t5xxl_ids` must error when LLMAdapter exists.
    let broken_te: Arc<dyn TextEncoder> = Arc::new(MockAnimaTextEncoder {
        embeds: base_qwen.clone(),
        t5_ids: None,
        t5_weights: None,
    });
    let broken_cond = text_node
        .execute(
            &ctx,
            &HashMap::from([("text_encoder".into(), Value::TextEncoder(broken_te))]),
            &HashMap::from([("text".into(), serde_json::json!("1girl, silver hair"))]),
        )?
        .remove("conditioning")
        .expect("conditioning output");

    let err = ksampler
        .execute(
            &ctx,
            &HashMap::from([
                ("model".into(), model_val.clone()),
                ("positive".into(), broken_cond),
                ("latent_image".into(), latent_val.clone()),
            ]),
            &ksampler_params,
        )
        .expect_err("KSampler must reject Anima conditioning missing t5xxl_ids");
    assert!(
        err.to_string().contains("t5xxl_ids"),
        "expected fail-fast error mentioning t5xxl_ids, got: {err}"
    );

    // 2. Valid TextEncode -> KSampler run with T5 IDs & emphasis weights.
    let run_with_t5 = |t5_ids: Vec<u32>, t5_weights: Vec<f32>| -> Result<Vec<f32>> {
        let pos_te: Arc<dyn TextEncoder> = Arc::new(MockAnimaTextEncoder {
            embeds: base_qwen.clone(),
            t5_ids: Some(t5_ids),
            t5_weights: Some(t5_weights),
        });
        let neg_te: Arc<dyn TextEncoder> = Arc::new(MockAnimaTextEncoder {
            embeds: neg_qwen.clone(),
            t5_ids: Some(vec![10, 11, 12, 13]),
            t5_weights: Some(vec![1.0, 1.0, 1.0, 1.0]),
        });
        let pos_cond = text_node
            .execute(
                &ctx,
                &HashMap::from([("text_encoder".into(), Value::TextEncoder(pos_te))]),
                &HashMap::from([("text".into(), serde_json::json!("1girl, (silver hair:1.2)"))]),
            )?
            .remove("conditioning")
            .expect("pos conditioning");
        let neg_cond = text_node
            .execute(
                &ctx,
                &HashMap::from([("text_encoder".into(), Value::TextEncoder(neg_te))]),
                &HashMap::from([("text".into(), serde_json::json!("lowres, blurry"))]),
            )?
            .remove("conditioning")
            .expect("neg conditioning");

        let mut out = ksampler.execute(
            &ctx,
            &HashMap::from([
                ("model".into(), model_val.clone()),
                ("positive".into(), pos_cond),
                ("negative".into(), neg_cond),
                ("latent_image".into(), latent_val.clone()),
            ]),
            &ksampler_params,
        )?;
        let Some(Value::Latent(lat)) = out.remove("latent") else {
            anyhow::bail!("expected Latent output from KSampler");
        };
        assert_eq!(lat.tensor.dims(), &[1, 16, 1, 4, 4]);
        let vals = lat
            .tensor
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "sampled Anima latent contains NaN/Inf"
        );
        Ok(vals)
    };

    let lat_a = run_with_t5(vec![1, 2, 3, 4], vec![1.0, 1.0, 1.0, 1.0])?;
    let lat_b = run_with_t5(vec![20, 21, 22, 23], vec![1.0, 1.0, 1.0, 1.0])?;
    let lat_c = run_with_t5(vec![1, 2, 3, 4], vec![1.0, 2.5, 1.0, 1.0])?;

    let max_diff_ids = lat_a
        .iter()
        .zip(lat_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_ids > 1e-4,
        "changing t5xxl_ids with identical Qwen embeds must change KSampler output (max_diff={max_diff_ids})"
    );

    let max_diff_weights = lat_a
        .iter()
        .zip(lat_c.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_weights > 1e-4,
        "changing t5xxl_weights with identical Qwen embeds and t5xxl_ids must change KSampler output (max_diff={max_diff_weights})"
    );
    Ok(())
}
