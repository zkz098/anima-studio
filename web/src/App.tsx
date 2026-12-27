import { For, Show, createMemo, createSignal, onCleanup, onMount } from "solid-js";
import { createStore } from "solid-js/store";
import { createDefaultWorkflow } from "./defaultWorkflow";
import {
  PORT_COLORS,
  type EdgeBinding,
  type ModelInfo,
  type NodeInstance,
  type NodeRunState,
  type NodeSchema,
  type PortSchema,
  type ServerEvent,
} from "./types";

const NODE_WIDTH = 248;

interface WireDrag {
  fromNode: string;
  fromPort: string;
  portColor: string;
  cursorX: number;
  cursorY: number;
}

export default function App() {
  const [schemas, setSchemas] = createSignal<NodeSchema[]>([]);
  const [models, setModels] = createSignal<ModelInfo[]>([]);
  const [connected, setConnected] = createSignal(false);
  const [statusText, setStatusText] = createSignal("Connecting...");
  const [pan, setPan] = createSignal({ x: 20, y: 20 });
  const [zoom, setZoom] = createSignal(0.95);
  const [isPanning, setIsPanning] = createSignal(false);
  const [wireDrag, setWireDrag] = createSignal<WireDrag | null>(null);

  const [graph, setGraph] = createStore(createDefaultWorkflow());
  const [runStates, setRunStates] = createStore<Record<string, NodeRunState>>({});
  const [progress, setProgress] = createStore<Record<string, { step: number; total: number; ips: number }>>({});
  const [previews, setPreviews] = createStore<Record<string, string>>({});

  let canvasEl: HTMLDivElement | undefined;
  let ws: WebSocket | undefined;
  let dragState:
    | { kind: "pan"; startX: number; startY: number; origX: number; origY: number }
    | { kind: "node"; nodeId: string; startX: number; startY: number; origX: number; origY: number }
    | null = null;

  const schemaMap = createMemo(() => {
    const map = new Map<string, NodeSchema>();
    for (const s of schemas()) map.set(s.id, s);
    return map;
  });

  const screenToCanvas = (clientX: number, clientY: number) => {
    const rect = canvasEl?.getBoundingClientRect();
    const ox = rect ? rect.left : 0;
    const oy = rect ? rect.top : 0;
    return {
      x: (clientX - ox - pan().x) / zoom(),
      y: (clientY - oy - pan().y) / zoom(),
    };
  };

  const portPosition = (node: NodeInstance, kind: "input" | "output", portName: string) => {
    const schema = schemaMap().get(node.node_type);
    const list = schema ? (kind === "input" ? schema.inputs : schema.outputs) : [];
    const idx = Math.max(0, list.findIndex((p) => p.name === portName));
    const x = kind === "output" ? node.x + NODE_WIDTH : node.x;
    const y = node.y + 46 + idx * 28;
    return { x, y };
  };

  const bezierPath = (x1: number, y1: number, x2: number, y2: number) => {
    const dx = Math.max(60, Math.abs(x2 - x1) * 0.5);
    return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
  };

  const loadMetadata = async () => {
    try {
      const [defsRes, modelsRes] = await Promise.all([
        fetch("/api/node_defs"),
        fetch("/api/models"),
      ]);
      if (defsRes.ok) {
        const defs = (await defsRes.json()) as NodeSchema[];
        setSchemas(defs);
      }
      if (modelsRes.ok) {
        const list = (await modelsRes.json()) as ModelInfo[];
        setModels(list);
      }
    } catch {
      setStatusText("Backend offline (start anima-server)");
    }
  };

  const connectWs = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => {
      setConnected(true);
      setStatusText("Ready");
    };
    ws.onclose = () => {
      setConnected(false);
      setStatusText("Disconnected");
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(String(ev.data)) as ServerEvent;
        handleServerEvent(msg);
      } catch {
        // Ignore non-JSON frames for now
      }
    };
  };

  const handleServerEvent = (msg: ServerEvent) => {
    switch (msg.event) {
      case "JobQueued":
        setStatusText(`Queued ${msg.job_id.slice(0, 8)}`);
        break;
      case "NodeStarted":
        setRunStates(msg.node_id, "running");
        setStatusText(`Running ${msg.node_type}`);
        break;
      case "NodeCached":
        setRunStates(msg.node_id, "cached");
        break;
      case "StepProgress":
        setProgress(msg.node_id, { step: msg.step, total: msg.total_steps, ips: msg.it_per_sec });
        setStatusText(`Sampling ${msg.step}/${msg.total_steps} (${msg.it_per_sec.toFixed(2)} it/s)`);
        break;
      case "ImagePreview":
        setPreviews(msg.node_id, msg.data_url);
        break;
      case "NodeFinished":
        setRunStates(msg.node_id, "done");
        break;
      case "WorkflowFinished":
        setStatusText(`Done in ${msg.elapsed_ms} ms`);
        break;
      case "WorkflowCancelled":
        setStatusText("Cancelled");
        break;
      case "Error":
        if (msg.node_id) setRunStates(msg.node_id, "error");
        setStatusText(`Error: ${msg.message}`);
        break;
    }
  };

  onMount(() => {
    void loadMetadata();
    connectWs();
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
  });

  onCleanup(() => {
    ws?.close();
    window.removeEventListener("pointermove", onPointerMove);
    window.removeEventListener("pointerup", onPointerUp);
  });

  const onPointerMove = (e: PointerEvent) => {
    if (wireDrag()) {
      const pt = screenToCanvas(e.clientX, e.clientY);
      setWireDrag((prev) => (prev ? { ...prev, cursorX: pt.x, cursorY: pt.y } : null));
      return;
    }
    if (!dragState) return;
    if (dragState.kind === "pan") {
      setPan({
        x: dragState.origX + (e.clientX - dragState.startX),
        y: dragState.origY + (e.clientY - dragState.startY),
      });
    } else if (dragState.kind === "node") {
      const nodeId = dragState.nodeId;
      const nx = dragState.origX + (e.clientX - dragState.startX) / zoom();
      const ny = dragState.origY + (e.clientY - dragState.startY) / zoom();
      setGraph("nodes", (n) => n.id === nodeId, { x: nx, y: ny });
    }
  };

  const onPointerUp = () => {
    dragState = null;
    setIsPanning(false);
    setWireDrag(null);
  };

  const onCanvasPointerDown = (e: PointerEvent) => {
    if (e.target !== canvasEl && !(e.target as HTMLElement).classList.contains("viewport")) return;
    dragState = {
      kind: "pan",
      startX: e.clientX,
      startY: e.clientY,
      origX: pan().x,
      origY: pan().y,
    };
    setIsPanning(true);
  };

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.08 : 0.92;
    setZoom((z) => Math.min(2.0, Math.max(0.35, z * factor)));
  };

  const startNodeDrag = (node: NodeInstance, e: PointerEvent) => {
    if ((e.target as HTMLElement).tagName === "BUTTON") return;
    e.stopPropagation();
    dragState = {
      kind: "node",
      nodeId: node.id,
      startX: e.clientX,
      startY: e.clientY,
      origX: node.x,
      origY: node.y,
    };
  };

  const addNodeFromSchema = (schema: NodeSchema) => {
    const params: Record<string, unknown> = {};
    for (const inp of schema.inputs) {
      if (inp.widget) {
        params[inp.name] = inp.widget.default;
      }
    }
    const id = `n_${Date.now().toString(36)}`;
    const pt = screenToCanvas(window.innerWidth * 0.55, window.innerHeight * 0.4);
    setGraph("nodes", (nodes) => [
      ...nodes,
      { id, node_type: schema.id, title: null, x: pt.x, y: pt.y, params },
    ]);
  };

  const removeNode = (nodeId: string) => {
    setGraph("nodes", (nodes) => nodes.filter((n) => n.id !== nodeId));
    setGraph("edges", (edges) =>
      edges.filter((ed) => ed.from_node !== nodeId && ed.to_node !== nodeId),
    );
  };

  const removeEdge = (edgeId: string) => {
    setGraph("edges", (edges) => edges.filter((ed) => ed.id !== edgeId));
  };

  const startWire = (nodeId: string, port: PortSchema, e: PointerEvent) => {
    e.stopPropagation();
    const pt = screenToCanvas(e.clientX, e.clientY);
    setWireDrag({
      fromNode: nodeId,
      fromPort: port.name,
      portColor: PORT_COLORS[port.port_type],
      cursorX: pt.x,
      cursorY: pt.y,
    });
  };

  const finishWire = (toNode: string, toPort: string, e: PointerEvent) => {
    e.stopPropagation();
    const w = wireDrag();
    if (!w || w.fromNode === toNode) {
      setWireDrag(null);
      return;
    }
    const edge: EdgeBinding = {
      id: `e_${Date.now().toString(36)}`,
      from_node: w.fromNode,
      from_port: w.fromPort,
      to_node: toNode,
      to_port: toPort,
    };
    setGraph("edges", (edges) => [
      ...edges.filter((ed) => !(ed.to_node === toNode && ed.to_port === toPort)),
      edge,
    ]);
    setWireDrag(null);
  };

  const updateParam = (nodeId: string, key: string, value: unknown) => {
    setGraph("nodes", (n) => n.id === nodeId, "params", key, value);
  };

  const runWorkflow = async () => {
    for (const n of graph.nodes) {
      setRunStates(n.id, "idle");
      setProgress(n.id, { step: 0, total: 1, ips: 0 });
    }
    try {
      const res = await fetch("/api/workflow/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          nodes: graph.nodes,
          edges: graph.edges,
        }),
      });
      if (!res.ok) {
        const text = await res.text();
        setStatusText(`Submit failed: ${text}`);
      }
    } catch (err) {
      setStatusText(`Submit error: ${String(err)}`);
    }
  };

  const cancelWorkflow = async () => {
    await fetch("/api/workflow/cancel", { method: "POST" });
  };

  const renderWidget = (node: NodeInstance, port: PortSchema) => {
    const w = port.widget;
    if (!w) return null;
    const currentVal = () => node.params[port.name] ?? w.default;

    switch (w.type) {
      case "Combo":
        return (
          <div class="widget-box">
            <label>{port.name}</label>
            <select
              value={String(currentVal())}
              onChange={(e) => updateParam(node.id, port.name, e.currentTarget.value)}
            >
              <For each={w.options.length > 0 ? w.options : [String(w.default)]}>
                {(opt) => <option value={opt}>{opt}</option>}
              </For>
            </select>
          </div>
        );
      case "MultilineText":
        return (
          <div class="widget-box">
            <label>{port.name}</label>
            <textarea
              value={String(currentVal())}
              placeholder={w.placeholder ?? ""}
              onInput={(e) => updateParam(node.id, port.name, e.currentTarget.value)}
            />
          </div>
        );
      case "Text":
        return (
          <div class="widget-box">
            <label>{port.name}</label>
            <input
              type="text"
              value={String(currentVal())}
              placeholder={w.placeholder ?? ""}
              onInput={(e) => updateParam(node.id, port.name, e.currentTarget.value)}
            />
          </div>
        );
      case "IntSlider":
      case "FloatSlider":
        return (
          <div class="widget-box">
            <label>
              <span>{port.name}</span>
              <span>{String(currentVal())}</span>
            </label>
            <input
              type="range"
              min={w.min}
              max={w.max}
              step={w.step}
              value={Number(currentVal())}
              onInput={(e) =>
                updateParam(
                  node.id,
                  port.name,
                  w.type === "IntSlider"
                    ? parseInt(e.currentTarget.value, 10)
                    : parseFloat(e.currentTarget.value),
                )
              }
            />
          </div>
        );
      case "Seed":
        return (
          <div class="widget-box">
            <label>{port.name}</label>
            <input
              type="number"
              value={Number(currentVal())}
              onInput={(e) =>
                updateParam(node.id, port.name, parseInt(e.currentTarget.value || "0", 10))
              }
            />
          </div>
        );
      case "Toggle":
        return (
          <div class="widget-box">
            <label>
              <span>{port.name}</span>
              <input
                type="checkbox"
                checked={Boolean(currentVal())}
                style={{ width: "auto" }}
                onChange={(e) => updateParam(node.id, port.name, e.currentTarget.checked)}
              />
            </label>
          </div>
        );
    }
  };

  return (
    <div class="app">
      <header class="topbar">
        <div class="brand">
          <span class="brand-dot" classList={{ online: connected() }} />
          <span>Anima Studio</span>
          <span class="status-pill">{statusText()}</span>
        </div>
        <div class="topbar-actions">
          <button onClick={() => setGraph(createDefaultWorkflow())}>Reset</button>
          <button class="danger" onClick={cancelWorkflow}>
            Cancel
          </button>
          <button class="primary" onClick={runWorkflow}>
            Run Workflow
          </button>
        </div>
      </header>

      <div class="workspace">
        <aside class="sidebar">
          <div>
            <h3>Nodes ({schemas().length})</h3>
            <For each={schemas()}>
              {(s) => (
                <button class="palette-item" onClick={() => addNodeFromSchema(s)}>
                  <strong>{s.display_name}</strong>
                  <span class="cat">
                    {s.category} · {s.id}
                  </span>
                </button>
              )}
            </For>
          </div>

          <div>
            <h3>Detected Models ({models().length})</h3>
            <div class="model-list">
              <For each={models()}>
                {(m) => (
                  <div class="model-item">
                    <div class="name">{m.filename}</div>
                    <div class="meta">
                      {m.architecture} · {m.dtype}
                      <Show when={m.anima_meta}>
                        {(meta) => (
                          <>
                            {" "}
                            · {meta().num_blocks}b{meta().is_quantized ? " · quant" : ""}
                          </>
                        )}
                      </Show>
                    </div>
                  </div>
                )}
              </For>
            </div>
          </div>
        </aside>

        <main
          ref={canvasEl}
          class="canvas-root"
          classList={{ panning: isPanning() }}
          onPointerDown={onCanvasPointerDown}
          onWheel={onWheel}
        >
          <div
            class="viewport"
            style={{
              transform: `translate3d(${pan().x}px, ${pan().y}px, 0) scale(${zoom()})`,
            }}
          >
            <svg class="edges-layer">
              <For each={graph.edges}>
                {(edge) => {
                  const pathD = () => {
                    const src = graph.nodes.find((n) => n.id === edge.from_node);
                    const dst = graph.nodes.find((n) => n.id === edge.to_node);
                    if (!src || !dst) return "";
                    const p1 = portPosition(src, "output", edge.from_port);
                    const p2 = portPosition(dst, "input", edge.to_port);
                    return bezierPath(p1.x, p1.y, p2.x, p2.y);
                  };
                  const color = () => {
                    const src = graph.nodes.find((n) => n.id === edge.from_node);
                    const schema = src ? schemaMap().get(src.node_type) : undefined;
                    const port = schema?.outputs.find((p) => p.name === edge.from_port);
                    return port ? PORT_COLORS[port.port_type] : "#64748b";
                  };
                  return (
                    <path
                      class="edge-path"
                      d={pathD()}
                      stroke={color()}
                      onClick={() => removeEdge(edge.id)}
                    >
                      <title>Click to disconnect</title>
                    </path>
                  );
                }}
              </For>
              <Show when={wireDrag()}>
                {(w) => {
                  const src = graph.nodes.find((n) => n.id === w().fromNode);
                  if (!src) return null;
                  const p1 = portPosition(src, "output", w().fromPort);
                  return (
                    <path
                      class="edge-path"
                      d={bezierPath(p1.x, p1.y, w().cursorX, w().cursorY)}
                      stroke={w().portColor}
                      stroke-dasharray="6 4"
                    />
                  );
                }}
              </Show>
            </svg>

            <For each={graph.nodes}>
              {(node) => {
                const schema = () => schemaMap().get(node.node_type);
                const state = () => runStates[node.id] ?? "idle";
                const prog = () => progress[node.id];

                return (
                  <div
                    class={`node-card state-${state()}`}
                    style={{ left: `${node.x}px`, top: `${node.y}px` }}
                  >
                    <div
                      class="node-header"
                      onPointerDown={(e) => startNodeDrag(node, e)}
                    >
                      <span>{node.title ?? schema()?.display_name ?? node.node_type}</span>
                      <button class="delete" onClick={() => removeNode(node.id)}>
                        ×
                      </button>
                    </div>

                    <div class="node-body">
                      <For each={schema()?.outputs ?? []}>
                        {(port) => (
                          <div class="port-row" style={{ "justify-content": "flex-end" }}>
                            <span class="port-label">{port.name}</span>
                            <span
                              class="port-dot output"
                              style={{ background: PORT_COLORS[port.port_type] }}
                              onPointerDown={(e) => startWire(node.id, port, e)}
                            />
                          </div>
                        )}
                      </For>

                      <For each={schema()?.inputs ?? []}>
                        {(port) => (
                          <>
                            <div class="port-row">
                              <span
                                class="port-dot input"
                                style={{ background: PORT_COLORS[port.port_type] }}
                                onPointerUp={(e) => finishWire(node.id, port.name, e)}
                              />
                              <span class="port-label">{port.name}</span>
                            </div>
                            {renderWidget(node, port)}
                          </>
                        )}
                      </For>

                      <Show when={prog() && prog()!.total > 0 && state() === "running"}>
                        <div class="progress-bar">
                          <div
                            style={{
                              width: `${Math.round((prog()!.step / prog()!.total) * 100)}%`,
                            }}
                          />
                        </div>
                      </Show>

                      <Show when={previews[node.id] && schema()?.custom_ui !== "image_preview"}>
                        <div class="preview-box" style={{ height: "auto", padding: "4px" }}>
                          <img
                            src={previews[node.id]}
                            alt="live latent preview"
                            style={{ width: "100%", "border-radius": "4px", display: "block" }}
                          />
                        </div>
                      </Show>

                      <Show when={schema()?.custom_ui === "image_preview"}>
                        <div class="preview-box" style={{ height: previews[node.id] ? "auto" : "128px", padding: "4px" }}>
                          <Show when={previews[node.id]} fallback={<span>Run workflow to preview</span>}>
                            <img
                              src={previews[node.id]}
                              alt="generated preview"
                              style={{ width: "100%", "border-radius": "4px", display: "block" }}
                            />
                          </Show>
                        </div>
                      </Show>
                    </div>
                  </div>
                );
              }}
            </For>
          </div>
        </main>
      </div>
    </div>
  );
}
