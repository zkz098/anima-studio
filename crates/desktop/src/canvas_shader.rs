use std::time::Duration;

use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, ScreenDescriptor};
use eframe::wgpu;
use egui::{Color32, PaintCallbackInfo, Rect, Ui};

use crate::theme::Palette;

const UNIFORM_BYTES: usize = 48;

const BACKDROP_WGSL: &str = r#"
struct BackdropUniforms {
    bg_color: vec4<f32>,
    accent_color: vec4<f32>,
    params: vec4<f32>, // width_px, height_px, time, running_intensity
};

@group(0) @binding(0)
var<uniform> u: BackdropUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    let p = positions[idx];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn ign_dither(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715)))) - 0.5;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dark_mode = u.accent_color.w;
    let res = max(u.params.xy, vec2<f32>(1.0, 1.0));
    let time = u.params.z;
    let running = u.params.w;

    let breathe = 1.0 + running * (0.35 * sin(time * 2.2) + 0.15);
    var color = u.bg_color.rgb;

    // Soft dual studio ambient corner glows.
    let d1 = length((in.uv - vec2<f32>(0.16, 0.12)) * vec2<f32>(res.x / res.y, 1.0));
    let g1 = exp(-d1 * d1 * 2.6) * mix(0.032, 0.075, dark_mode) * breathe;
    color += u.accent_color.rgb * g1;

    let cool = vec3<f32>(0.36, 0.28, 0.72);
    let d2 = length((in.uv - vec2<f32>(0.88, 0.86)) * vec2<f32>(res.x / res.y, 1.0));
    let g2 = exp(-d2 * d2 * 2.8) * mix(0.02, 0.055, dark_mode) * breathe;
    color += cool * g2;

    // Gentle radial vignette.
    let centered = (in.uv - vec2<f32>(0.5, 0.5)) * 1.4;
    let vig = clamp(1.0 - dot(centered, centered) * mix(0.04, 0.18, dark_mode), 0.75, 1.0);
    color *= vig;

    // Crisp procedural dot matrix spaced at 24px.
    let spacing = 24.0;
    let cell = fract(in.pos.xy / spacing) - vec2<f32>(0.5, 0.5);
    let dist = length(cell) * spacing;
    let dot_alpha = (1.0 - smoothstep(0.8, 1.7, dist)) * mix(0.11, 0.085, dark_mode);
    let dot_col = mix(vec3<f32>(0.42, 0.48, 0.58), vec3<f32>(0.52, 0.62, 0.78), dark_mode);
    color = mix(color, dot_col, dot_alpha);

    // Subtle 1/255 interleaved gradient noise dither to prevent banding.
    color += ign_dither(in.pos.xy) * (1.0 / 255.0);
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

fn srgb_to_linear(c: u8) -> f32 {
    let s = f32::from(c) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

pub fn pack_uniforms(
    bg: Color32,
    accent: Color32,
    dark_mode: bool,
    width_px: f32,
    height_px: f32,
    time: f32,
    running_intensity: f32,
) -> [u8; UNIFORM_BYTES] {
    let floats: [f32; 12] = [
        srgb_to_linear(bg.r()),
        srgb_to_linear(bg.g()),
        srgb_to_linear(bg.b()),
        1.0,
        srgb_to_linear(accent.r()),
        srgb_to_linear(accent.g()),
        srgb_to_linear(accent.b()),
        if dark_mode { 1.0 } else { 0.0 },
        width_px.max(1.0),
        height_px.max(1.0),
        time,
        running_intensity.clamp(0.0, 1.0),
    ];
    let mut bytes = [0u8; UNIFORM_BYTES];
    for (i, val) in floats.iter().enumerate() {
        bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_ne_bytes());
    }
    bytes
}

struct CanvasBackdropResources {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
}

/// Initializes the WGSL studio backdrop pipeline on the active `wgpu` render state.
pub fn init_canvas_shader(cc: &eframe::CreationContext<'_>) -> bool {
    let Some(render_state) = cc.wgpu_render_state.as_ref() else {
        return false;
    };
    let device = &render_state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("anima-canvas-backdrop-shader"),
        source: wgpu::ShaderSource::Wgsl(BACKDROP_WGSL.into()),
    });

    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("anima-canvas-backdrop-uniforms"),
        size: UNIFORM_BYTES as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("anima-canvas-backdrop-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(UNIFORM_BYTES as u64),
            },
            count: None,
        }],
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("anima-canvas-backdrop-bg"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buffer.as_entire_binding(),
        }],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("anima-canvas-backdrop-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("anima-canvas-backdrop-pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: render_state.target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    render_state
        .renderer
        .write()
        .callback_resources
        .insert(CanvasBackdropResources {
            pipeline,
            bind_group,
            uniform_buffer,
        });
    true
}

struct CanvasBackdropCallback {
    bg: Color32,
    accent: Color32,
    dark_mode: bool,
    width_px: f32,
    height_px: f32,
    time: f32,
    running_intensity: f32,
}

impl CallbackTrait for CanvasBackdropCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = callback_resources.get::<CanvasBackdropResources>() {
            let data = pack_uniforms(
                self.bg,
                self.accent,
                self.dark_mode,
                self.width_px,
                self.height_px,
                self.time,
                self.running_intensity,
            );
            queue.write_buffer(&res.uniform_buffer, 0, &data);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        if let Some(res) = callback_resources.get::<CanvasBackdropResources>() {
            render_pass.set_pipeline(&res.pipeline);
            render_pass.set_bind_group(0, &res.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }
}

/// Schedules the custom WGSL backdrop shader behind the workflow canvas.
/// Repaints continuously only while `running` is true.
pub fn paint_canvas_backdrop(ui: &mut Ui, rect: Rect, dark_mode: bool, running: bool) {
    let p = Palette::for_mode(dark_mode);
    let ppp = ui.ctx().pixels_per_point();
    let time = ui.ctx().input(|i| i.time) as f32;
    let cb = CanvasBackdropCallback {
        bg: p.canvas_bg,
        accent: p.accent,
        dark_mode,
        width_px: rect.width() * ppp,
        height_px: rect.height() * ppp,
        time,
        running_intensity: if running { 1.0 } else { 0.0 },
    };
    ui.painter()
        .add(egui_wgpu::Callback::new_paint_callback(rect, cb));
    if running {
        ui.ctx().request_repaint_after(Duration::from_millis(33));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_uniforms_produces_48_bytes_with_valid_channels() {
        let bytes = pack_uniforms(
            Color32::from_rgb(0x10, 0x20, 0x40),
            Color32::from_rgb(0x4f, 0x8c, 0xff),
            true,
            1280.0,
            720.0,
            1.5,
            0.5,
        );
        assert_eq!(bytes.len(), UNIFORM_BYTES);
        let r = f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert!((0.0..=1.0).contains(&r));
        let dark_flag = f32::from_ne_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        assert!((dark_flag - 1.0).abs() < 1e-6);
        let width = f32::from_ne_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        assert!((width - 1280.0).abs() < 1e-3);
    }
}
