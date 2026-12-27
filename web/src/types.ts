import type { PortType } from "./generated/PortType";
import type { PortSchema } from "./generated/PortSchema";
import type { NodeSchema } from "./generated/NodeSchema";
import type { NodeInstance } from "./generated/NodeInstance";
import type { EdgeBinding } from "./generated/EdgeBinding";
import type { WorkflowGraph } from "./generated/WorkflowGraph";
import type { ServerEvent } from "./generated/ServerEvent";
import type { ModelInfo } from "./generated/ModelInfo";

export type {
  PortType,
  PortSchema,
  NodeSchema,
  NodeInstance,
  EdgeBinding,
  WorkflowGraph,
  ServerEvent,
  ModelInfo,
};

export const PORT_COLORS: Record<PortType, string> = {
  Model: "#60a5fa",
  TextEncoder: "#f59e0b",
  Vae: "#ec4899",
  Conditioning: "#fbbf24",
  Latent: "#a78bfa",
  Image: "#34d399",
  Mask: "#e5e7eb",
  Int: "#38bdf8",
  Float: "#2dd4bf",
  String: "#fb923c",
  Bool: "#f472b6",
};

export type NodeRunState = "idle" | "running" | "cached" | "done" | "error";
