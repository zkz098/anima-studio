import type { WorkflowGraph } from "./types";

export function createDefaultWorkflow(): WorkflowGraph {
  return {
    nodes: [
      {
        id: "n_dit",
        node_type: "anima.LoadDiffusionModel",
        title: null,
        x: 60,
        y: 60,
        params: { model_name: "miaomiaoRealskin_anima13.safetensors" },
      },
      {
        id: "n_te",
        node_type: "anima.LoadTextEncoder",
        title: null,
        x: 60,
        y: 200,
        params: { te_name: "qwen_3_06b_base.safetensors" },
      },
      {
        id: "n_vae",
        node_type: "anima.LoadVAE",
        title: null,
        x: 60,
        y: 340,
        params: { vae_name: "qwen_image_vae.safetensors" },
      },
      {
        id: "n_pos",
        node_type: "anima.TextEncode",
        title: "Positive Prompt",
        x: 360,
        y: 120,
        params: {
          text: "masterpiece, best quality, 1girl, silver hair, soft rim light, detailed eyes",
        },
      },
      {
        id: "n_neg",
        node_type: "anima.TextEncode",
        title: "Negative Prompt",
        x: 360,
        y: 320,
        params: {
          text: "lowres, bad anatomy, blurry, text, watermark",
        },
      },
      {
        id: "n_latent",
        node_type: "anima.EmptyLatentImage",
        title: null,
        x: 360,
        y: 520,
        params: { width: 1024, height: 1024 },
      },
      {
        id: "n_sampler",
        node_type: "anima.KSampler",
        title: null,
        x: 700,
        y: 160,
        params: { sampler_name: "dpmpp_2m", seed: 42, steps: 24, cfg: 4.5, shift: 3.0 },
      },
      {
        id: "n_decode",
        node_type: "anima.VAEDecode",
        title: null,
        x: 1010,
        y: 220,
        params: { tiled: true },
      },
      {
        id: "n_preview",
        node_type: "anima.PreviewImage",
        title: null,
        x: 1290,
        y: 220,
        params: {},
      },
    ],
    edges: [
      { id: "e1", from_node: "n_te", from_port: "text_encoder", to_node: "n_pos", to_port: "text_encoder" },
      { id: "e2", from_node: "n_te", from_port: "text_encoder", to_node: "n_neg", to_port: "text_encoder" },
      { id: "e3", from_node: "n_dit", from_port: "model", to_node: "n_sampler", to_port: "model" },
      { id: "e4", from_node: "n_pos", from_port: "conditioning", to_node: "n_sampler", to_port: "positive" },
      { id: "e5", from_node: "n_neg", from_port: "conditioning", to_node: "n_sampler", to_port: "negative" },
      { id: "e6", from_node: "n_latent", from_port: "latent", to_node: "n_sampler", to_port: "latent_image" },
      { id: "e7", from_node: "n_sampler", from_port: "latent", to_node: "n_decode", to_port: "latent" },
      { id: "e8", from_node: "n_vae", from_port: "vae", to_node: "n_decode", to_port: "vae" },
      { id: "e9", from_node: "n_decode", from_port: "image", to_node: "n_preview", to_port: "image" },
    ],
  };
}
