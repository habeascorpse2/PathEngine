//! GPU compute path-tracer (Disney Principled BSDF + ReSTIR-DI + ReSTIR-PT + SVGF)
//! powered by `wgpu`.

pub mod atlas;
pub mod bvh;
pub mod gpu_types;
mod optix_denoiser;
pub mod pipelines;

pub use engine_core;
pub use scene;

use std::collections::HashSet;
use std::mem::size_of;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use engine_core::{
    Aabb, CameraState, DenoiserMode, DisneyMaterial, EntityId, IntegratorMode, LightKind, MeshId,
    RenderConfig, ToneMapMode, ViewportRenderMode,
};
use glam::Vec3;
use log::{info, warn};
use scene::SceneGraph;

use crate::atlas::TextureAtlas;
use crate::bvh::{BlasData, build_blas, build_emissive_table, build_tlas, refit_blas};
use crate::gpu_types::{
    AtrousParams, DIReservoir, FrameUniforms, GpuBvhNode, GpuEmissiveTri, GpuInstance, GpuLight,
    GpuMaterial, GpuTexRect, GpuVertex, PathReservoir, PrimaryHit, RasterSelectionUniform,
    RestirPairParams,
};
use crate::pipelines::RendererPipelines;

const MAX_ATROUS_ITERS: usize = 8;

/// High-level scene and accumulation statistics reported by [`PathTracerRenderer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RendererStats {
    pub triangles: u32,
    pub instances: u32,
    pub lights: u32,
    pub emissive_tris: u32,
    pub accum_frames: u32,
}

#[derive(Clone, Debug)]
struct CachedMeshMeta {
    vert_offset: u32,
    vert_count: u32,
    tri_offset: u32,
    tri_count: u32,
    blas_node_offset: u32,
    blas_node_count: u32,
    bvh_tri_vec4_offset: u32,
}

struct GrowableBuffer {
    buffer: wgpu::Buffer,
    capacity_bytes: u64,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl GrowableBuffer {
    fn new<T: Pod>(
        device: &wgpu::Device,
        label: &'static str,
        usage: wgpu::BufferUsages,
        initial: &[T],
    ) -> Self {
        let min_bytes = size_of::<T>().max(16) as u64;
        let data_bytes = std::mem::size_of_val(initial) as u64;
        let capacity_bytes = data_bytes.max(min_bytes).next_power_of_two();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity_bytes,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            capacity_bytes,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            label,
        }
    }

    /// Writes `data` (or a single zeroed element if empty) and returns `true` if reallocated.
    fn upload<T: Pod + Zeroable>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[T],
    ) -> bool {
        let fallback = [T::zeroed()];
        let slice = if data.is_empty() { &fallback } else { data };
        let needed = std::mem::size_of_val(slice) as u64;
        let mut reallocated = false;
        if needed > self.capacity_bytes {
            self.capacity_bytes = needed.next_power_of_two();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: self.capacity_bytes,
                usage: self.usage,
                mapped_at_creation: false,
            });
            reallocated = true;
        }
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(slice));
        reallocated
    }
}

struct RenderTargets {
    width: u32,
    height: u32,
    _primary_hits: wgpu::Buffer,
    _di_curr: wgpu::Buffer,
    _di_prev: wgpu::Buffer,
    _pt_curr: wgpu::Buffer,
    _pt_prev: wgpu::Buffer,
    _pt_duplication_map: wgpu::Buffer,
    _pt_replay_queue: wgpu::Buffer,
    _pt_replay_indirect_args: wgpu::Buffer,

    _gb_pos_depth: wgpu::Texture,
    gb_norm_rough: wgpu::Texture,
    gb_albedo_metal: wgpu::Texture,
    _gb_motion_inst: wgpu::Texture,
    prev_gb_pos_depth: wgpu::Texture,
    prev_gb_norm_rough: wgpu::Texture,
    _raw_radiance: wgpu::Texture,
    _accum_a: wgpu::Texture,
    _accum_b: wgpu::Texture,
    _moments_a: wgpu::Texture,
    _moments_b: wgpu::Texture,
    hdr_a: wgpu::Texture,
    hdr_b: wgpu::Texture,
    _taa_a: wgpu::Texture,
    _taa_b: wgpu::Texture,
    _raster_msaa_tex: wgpu::Texture,
    raster_msaa_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    display_tex: wgpu::Texture,
    display_view: wgpu::TextureView,

    gbuffer_bg: wgpu::BindGroup,
    pathtrace_bg: wgpu::BindGroup,
    restir_di_bg: wgpu::BindGroup,
    restir_pt_bg: wgpu::BindGroup,
    restir_pt_pair_bg_forward: wgpu::BindGroup,
    restir_pt_pair_bg_reverse: wgpu::BindGroup,
    accum_bg_0: wgpu::BindGroup,
    accum_bg_1: wgpu::BindGroup,
    atrous_bg_ab: Vec<wgpu::BindGroup>,
    atrous_bg_ba: Vec<wgpu::BindGroup>,
    taa_bg_a_to_a: wgpu::BindGroup,
    taa_bg_b_to_a: wgpu::BindGroup,
    taa_bg_a_to_b: wgpu::BindGroup,
    taa_bg_b_to_b: wgpu::BindGroup,
    tonemap_bg_a: wgpu::BindGroup,
    tonemap_bg_b: wgpu::BindGroup,
    tonemap_bg_taa_a: wgpu::BindGroup,
    tonemap_bg_taa_b: wgpu::BindGroup,
}

fn pairing_maps() -> &'static [u32] {
    static MAPS: OnceLock<Vec<u32>> = OnceLock::new();
    MAPS.get_or_init(|| {
        const SIDE: i32 = 254;
        const COUNT: usize = 12;
        const PIXELS: usize = (SIDE * SIDE) as usize;
        let mut packed = Vec::with_capacity(PIXELS * COUNT);
        for map_id in 0..COUNT {
            let mut seed = 0x9e37_79b9u32 ^ (map_id as u32).wrapping_mul(0x85eb_ca6b);
            let mut order: Vec<usize> = (0..PIXELS).collect();
            for i in (1..PIXELS).rev() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                order.swap(i, (seed as usize) % (i + 1));
            }
            let mut partner = vec![usize::MAX; PIXELS];
            let mut unmatched: Vec<usize> = (0..PIXELS).collect();
            let mut unmatched_slot: Vec<usize> = (0..PIXELS).collect();
            for &p in &order {
                if partner[p] != usize::MAX { continue; }
                let x = (p % SIDE as usize) as i32;
                let y = (p / SIDE as usize) as i32;
                let mut selected = None;
                for _ in 0..96 {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let dx = (seed % 49) as i32 - 24;
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let dy = (seed % 49) as i32 - 24;
                    if dx == 0 && dy == 0 { continue; }
                    let qx = (x + dx).rem_euclid(SIDE);
                    let qy = (y + dy).rem_euclid(SIDE);
                    let q = (qy * SIDE + qx) as usize;
                    if partner[q] == usize::MAX { selected = Some(q); break; }
                }
                let q = selected.unwrap_or_else(|| {
                    let start = (seed as usize) % unmatched.len();
                    for offset in 0..unmatched.len().min(64) {
                        let candidate = unmatched[(start + offset) % unmatched.len()];
                        if candidate == p {
                            continue;
                        }
                        let cx = (candidate % SIDE as usize) as i32;
                        let cy = (candidate / SIDE as usize) as i32;
                        let dx = (cx - x).rem_euclid(SIDE);
                        let dy = (cy - y).rem_euclid(SIDE);
                        let dx = if dx > SIDE / 2 { dx - SIDE } else { dx };
                        let dy = if dy > SIDE / 2 { dy - SIDE } else { dy };
                        if dx.abs() < SIDE / 2 && dy.abs() < SIDE / 2 {
                            return candidate;
                        }
                    }
                    // Self-pair keeps strict involution if no non-antipodal unmatched pixel remains.
                    p
                });
                partner[p] = q;
                partner[q] = p;
                remove_unmatched_pair(p, &mut unmatched, &mut unmatched_slot);
                remove_unmatched_pair(q, &mut unmatched, &mut unmatched_slot);
            }
            for (p, &q) in partner.iter().enumerate() {
                let x = (p % SIDE as usize) as i32;
                let y = (p / SIDE as usize) as i32;
                let qx = (q % SIDE as usize) as i32;
                let qy = (q / SIDE as usize) as i32;
                let dx = (qx - x).rem_euclid(SIDE);
                let dy = (qy - y).rem_euclid(SIDE);
                let dx = if dx > SIDE / 2 { dx - SIDE } else { dx };
                let dy = if dy > SIDE / 2 { dy - SIDE } else { dy };
                debug_assert!(dx.abs() < SIDE / 2 && dy.abs() < SIDE / 2);
                let dx = dx as i16;
                let dy = dy as i16;
                packed.push((dx as u16 as u32) | ((dy as u16 as u32) << 16));
            }
        }
        packed
    })
}

fn remove_unmatched_pair(pixel: usize, unmatched: &mut Vec<usize>, slots: &mut [usize]) {
    let slot = slots[pixel];
    if slot == usize::MAX { return; }
    let last = unmatched.pop().expect("paired pixel must be in unmatched list");
    if slot < unmatched.len() {
        unmatched[slot] = last;
        slots[last] = slot;
    }
    slots[pixel] = usize::MAX;
}

impl RenderTargets {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        pipelines: &RendererPipelines,
        frame_uniform_buf: &wgpu::Buffer,
        queue: &wgpu::Queue,
        atrous_step_bufs: &[wgpu::Buffer],
        restir_pair_params_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> Self {
        let pixel_count = (width as u64) * (height as u64);
        let primary_hits = create_rw_storage_buf(
            device,
            "primary_hits",
            pixel_count * size_of::<PrimaryHit>() as u64,
        );
        let di_curr = create_rw_storage_buf(
            device,
            "di_curr",
            pixel_count * size_of::<DIReservoir>() as u64,
        );
        let di_prev = create_rw_storage_buf(
            device,
            "di_prev",
            pixel_count * size_of::<DIReservoir>() as u64,
        );
        let pt_curr = create_rw_storage_buf(
            device,
            "pt_curr",
            pixel_count * size_of::<PathReservoir>() as u64,
        );
        let pt_prev = create_rw_storage_buf(
            device,
            "pt_prev",
            pixel_count * size_of::<PathReservoir>() as u64,
        );
        const PAIR_MAP_SIZE: u64 = 254;
        const PAIR_MAP_COUNT: u64 = 12;
        let pt_duplication_map = create_rw_storage_buf(
            device,
            "pt_duplication_map",
            (pixel_count + PAIR_MAP_SIZE * PAIR_MAP_SIZE * PAIR_MAP_COUNT) * size_of::<u32>() as u64,
        );
        queue.write_buffer(
            &pt_duplication_map,
            pixel_count * size_of::<u32>() as u64,
            bytemuck::cast_slice(pairing_maps()),
        );
        let pt_replay_queue = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt_replay_queue"),
            size: (16 + pixel_count * 4 * size_of::<u32>() as u64).max(64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pt_replay_indirect_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt_replay_indirect_args"),
            size: 12,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (gb_pos_depth, gb_pos_view) = create_rgba32f_tex(device, "gb_pos_depth", width, height);
        let (gb_norm_rough, gb_norm_view) = create_rgba32f_tex(device, "gb_norm_rough", width, height);
        let (gb_albedo_metal, gb_albedo_view) =
            create_rgba32f_tex(device, "gb_albedo_metal", width, height);
        let (gb_motion_inst, gb_motion_view) =
            create_rgba32f_tex(device, "gb_motion_inst", width, height);
        let (prev_gb_pos_depth, prev_gb_pos_view) =
            create_rgba32f_tex(device, "prev_gb_pos_depth", width, height);
        let (prev_gb_norm_rough, prev_gb_norm_view) =
            create_rgba32f_tex(device, "prev_gb_norm_rough", width, height);
        let (raw_radiance, raw_view) = create_rgba32f_tex(device, "raw_radiance", width, height);
        let (accum_a, accum_a_view) = create_rgba32f_tex(device, "accum_a", width, height);
        let (accum_b, accum_b_view) = create_rgba32f_tex(device, "accum_b", width, height);
        let (moments_a, moments_a_view) = create_rgba32f_tex(device, "moments_a", width, height);
        let (moments_b, moments_b_view) = create_rgba32f_tex(device, "moments_b", width, height);
        let (hdr_a, hdr_a_view) = create_rgba32f_tex(device, "hdr_a", width, height);
        let (hdr_b, hdr_b_view) = create_rgba32f_tex(device, "hdr_b", width, height);
        let (taa_a, taa_a_view) = create_rgba32f_tex(device, "taa_a", width, height);
        let (taa_b, taa_b_view) = create_rgba32f_tex(device, "taa_b", width, height);

        let raster_msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raster_msaa_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let raster_msaa_view = raster_msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raster_depth_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let display_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("display_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let display_view = display_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let gbuffer_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gbuffer_bg"),
            layout: &pipelines.gbuffer_bgl,
            entries: &[
                buf_entry(0, &primary_hits),
                tex_entry(1, &gb_pos_view),
                tex_entry(2, &gb_norm_view),
                tex_entry(3, &gb_albedo_view),
                tex_entry(4, &gb_motion_view),
            ],
        });

        let pathtrace_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pathtrace_bg"),
            layout: &pipelines.pathtrace_bgl,
            entries: &[
                buf_entry(0, &primary_hits),
                tex_entry(1, &gb_pos_view),
                tex_entry(2, &gb_norm_view),
                tex_entry(3, &gb_albedo_view),
                tex_entry(4, &gb_motion_view),
                tex_entry(5, &raw_view),
            ],
        });

        let pair_params_entry = wgpu::BindGroupEntry {
            binding: 11,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: restir_pair_params_buf,
                offset: 0,
                size: wgpu::BufferSize::new(size_of::<RestirPairParams>() as u64),
            }),
        };

        let restir_di_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("restir_di_bg"),
            layout: &pipelines.restir_bgl,
            entries: &[
                buf_entry(0, &primary_hits),
                buf_entry(1, &di_curr),
                buf_entry(2, &di_prev),
                tex_entry(3, &gb_pos_view),
                tex_entry(4, &gb_norm_view),
                tex_entry(5, &gb_albedo_view),
                tex_entry(6, &gb_motion_view),
                tex_entry(7, &raw_view),
                tex_entry(8, &prev_gb_pos_view),
                tex_entry(9, &prev_gb_norm_view),
                buf_entry(10, &pt_duplication_map),
                pair_params_entry.clone(),
                buf_entry(12, &pt_replay_queue),
            ],
        });

        let restir_pt_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("restir_pt_bg"),
            layout: &pipelines.restir_bgl,
            entries: &[
                buf_entry(0, &primary_hits),
                buf_entry(1, &pt_curr),
                buf_entry(2, &pt_prev),
                tex_entry(3, &gb_pos_view),
                tex_entry(4, &gb_norm_view),
                tex_entry(5, &gb_albedo_view),
                tex_entry(6, &gb_motion_view),
                tex_entry(7, &raw_view),
                tex_entry(8, &prev_gb_pos_view),
                tex_entry(9, &prev_gb_norm_view),
                buf_entry(10, &pt_duplication_map),
                pair_params_entry.clone(),
                buf_entry(12, &pt_replay_queue),
            ],
        });

        let make_restir_pt_pair_bg = |label: &str, input: &wgpu::Buffer, output: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.restir_bgl,
                entries: &[
                    buf_entry(0, &primary_hits),
                    buf_entry(1, input),
                    buf_entry(2, output),
                    tex_entry(3, &gb_pos_view),
                    tex_entry(4, &gb_norm_view),
                    tex_entry(5, &gb_albedo_view),
                    tex_entry(6, &gb_motion_view),
                    tex_entry(7, &raw_view),
                    tex_entry(8, &prev_gb_pos_view),
                    tex_entry(9, &prev_gb_norm_view),
                    buf_entry(10, &pt_duplication_map),
                    pair_params_entry.clone(),
                    buf_entry(12, &pt_replay_queue),
                ],
            })
        };
        let restir_pt_pair_bg_forward = make_restir_pt_pair_bg("restir_pt_pair_bg_forward", &pt_curr, &pt_prev);
        let restir_pt_pair_bg_reverse = make_restir_pt_pair_bg("restir_pt_pair_bg_reverse", &pt_prev, &pt_curr);

        let make_denoise_bg = |label: &str,
                               step_buf: &wgpu::Buffer,
                               in_view: &wgpu::TextureView,
                               moments_in: &wgpu::TextureView,
                               accum_out: &wgpu::TextureView,
                               moments_out: &wgpu::TextureView,
                               hdr_out: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.denoise_bgl,
                entries: &[
                    buf_entry(0, frame_uniform_buf),
                    buf_entry(1, step_buf),
                    tex_entry(2, &gb_pos_view),
                    tex_entry(3, &gb_norm_view),
                    tex_entry(4, &gb_albedo_view),
                    tex_entry(5, &gb_motion_view),
                    tex_entry(6, &prev_gb_pos_view),
                    tex_entry(7, &prev_gb_norm_view),
                    tex_entry(8, &raw_view),
                    tex_entry(9, in_view),
                    tex_entry(10, moments_in),
                    tex_entry(11, accum_out),
                    tex_entry(12, moments_out),
                    tex_entry(13, hdr_out),
                ],
            })
        };

        let accum_bg_0 = make_denoise_bg(
            "accum_bg_0",
            &atrous_step_bufs[0],
            &accum_a_view,
            &moments_a_view,
            &accum_b_view,
            &moments_b_view,
            &hdr_a_view,
        );
        let accum_bg_1 = make_denoise_bg(
            "accum_bg_1",
            &atrous_step_bufs[0],
            &accum_b_view,
            &moments_b_view,
            &accum_a_view,
            &moments_a_view,
            &hdr_a_view,
        );

        let mut atrous_bg_ab = Vec::with_capacity(MAX_ATROUS_ITERS);
        let mut atrous_bg_ba = Vec::with_capacity(MAX_ATROUS_ITERS);
        for (i, step_buf) in atrous_step_bufs.iter().enumerate() {
            let accum_dummy = if i % 2 == 0 {
                &accum_a_view
            } else {
                &accum_b_view
            };
            atrous_bg_ab.push(make_denoise_bg(
                "atrous_ab",
                step_buf,
                &hdr_a_view,
                &moments_a_view,
                accum_dummy,
                &moments_b_view,
                &hdr_b_view,
            ));
            atrous_bg_ba.push(make_denoise_bg(
                "atrous_ba",
                step_buf,
                &hdr_b_view,
                &moments_a_view,
                accum_dummy,
                &moments_b_view,
                &hdr_a_view,
            ));
        }

        let make_taa_bg = |label: &str,
                           curr_view: &wgpu::TextureView,
                           prev_view: &wgpu::TextureView,
                           out_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.taa_bgl,
                entries: &[
                    buf_entry(0, frame_uniform_buf),
                    tex_entry(1, &gb_motion_view),
                    tex_entry(2, curr_view),
                    tex_entry(3, prev_view),
                    tex_entry(4, out_view),
                ],
            })
        };
        let taa_bg_a_to_a = make_taa_bg("taa_a_to_a", &hdr_a_view, &taa_b_view, &taa_a_view);
        let taa_bg_b_to_a = make_taa_bg("taa_b_to_a", &hdr_b_view, &taa_b_view, &taa_a_view);
        let taa_bg_a_to_b = make_taa_bg("taa_a_to_b", &hdr_a_view, &taa_a_view, &taa_b_view);
        let taa_bg_b_to_b = make_taa_bg("taa_b_to_b", &hdr_b_view, &taa_a_view, &taa_b_view);

        let tonemap_bg_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap_bg_a"),
            layout: &pipelines.tonemap_bgl,
            entries: &[
                buf_entry(0, frame_uniform_buf),
                tex_entry(1, &hdr_a_view),
                tex_entry(2, &display_view),
            ],
        });
        let tonemap_bg_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap_bg_b"),
            layout: &pipelines.tonemap_bgl,
            entries: &[
                buf_entry(0, frame_uniform_buf),
                tex_entry(1, &hdr_b_view),
                tex_entry(2, &display_view),
            ],
        });
        let tonemap_bg_taa_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap_bg_taa_a"),
            layout: &pipelines.tonemap_bgl,
            entries: &[
                buf_entry(0, frame_uniform_buf),
                tex_entry(1, &taa_a_view),
                tex_entry(2, &display_view),
            ],
        });
        let tonemap_bg_taa_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap_bg_taa_b"),
            layout: &pipelines.tonemap_bgl,
            entries: &[
                buf_entry(0, frame_uniform_buf),
                tex_entry(1, &taa_b_view),
                tex_entry(2, &display_view),
            ],
        });

        Self {
            width,
            height,
            _primary_hits: primary_hits,
            _di_curr: di_curr,
            _di_prev: di_prev,
            _pt_curr: pt_curr,
            _pt_prev: pt_prev,
            _pt_duplication_map: pt_duplication_map,
            _pt_replay_queue: pt_replay_queue,
            _pt_replay_indirect_args: pt_replay_indirect_args,
            _gb_pos_depth: gb_pos_depth,
            gb_norm_rough,
            gb_albedo_metal,
            _gb_motion_inst: gb_motion_inst,
            prev_gb_pos_depth,
            prev_gb_norm_rough,
            _raw_radiance: raw_radiance,
            _accum_a: accum_a,
            _accum_b: accum_b,
            _moments_a: moments_a,
            _moments_b: moments_b,
            hdr_a,
            hdr_b,
            _taa_a: taa_a,
            _taa_b: taa_b,
            _raster_msaa_tex: raster_msaa_tex,
            raster_msaa_view,
            _depth_tex: depth_tex,
            depth_view,
            display_tex,
            display_view,
            gbuffer_bg,
            pathtrace_bg,
            restir_di_bg,
            restir_pt_bg,
            restir_pt_pair_bg_forward,
            restir_pt_pair_bg_reverse,
            accum_bg_0,
            accum_bg_1,
            atrous_bg_ab,
            atrous_bg_ba,
            taa_bg_a_to_a,
            taa_bg_b_to_a,
            taa_bg_a_to_b,
            taa_bg_b_to_b,
            tonemap_bg_a,
            tonemap_bg_b,
            tonemap_bg_taa_a,
            tonemap_bg_taa_b,
        }
    }
}

/// GPU compute path tracer supporting Disney Principled BSDF, ReSTIR-DI, ReSTIR-PT,
/// SVGF spatiotemporal denoising, and AgX/ACES/Reinhard tone mapping.
pub struct PathTracerRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    pipelines: RendererPipelines,

    frame_uniform_buf: wgpu::Buffer,
    raster_selection_buf: wgpu::Buffer,
    atrous_step_bufs: Vec<wgpu::Buffer>,
    restir_pair_params_buf: wgpu::Buffer,
    restir_pair_params_stride: u32,

    vertices_buf: GrowableBuffer,
    tri_indices_buf: GrowableBuffer,
    blas_nodes_buf: GrowableBuffer,
    tlas_nodes_buf: GrowableBuffer,
    instances_buf: GrowableBuffer,
    materials_buf: GrowableBuffer,
    lights_buf: GrowableBuffer,
    emissive_tris_buf: GrowableBuffer,
    tex_rects_buf: GrowableBuffer,

    atlas_tex: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    scene_bg: wgpu::BindGroup,
    raster_bg: wgpu::BindGroup,

    targets: RenderTargets,

    // Cached CPU scene geometry for incremental BLAS refitting & TLAS updates
    cached_meshes: Vec<CachedMeshMeta>,
    blases: Vec<Option<BlasData>>,
    global_vertices: Vec<GpuVertex>,
    global_tri_indices: Vec<u32>,
    global_blas_data: Vec<[f32; 4]>,
    cached_materials: Vec<DisneyMaterial>,
    cached_tex_count: usize,
    raster_opaque_draws: Vec<(u32, u32)>,
    raster_transparent_draws: Vec<(u32, u32)>,
    selected_entity: Option<EntityId>,
    hidden_entities: HashSet<EntityId>,
    hidden_dirty: bool,

    // Counts & frame tracking
    tlas_root_count: u32,
    stats: RendererStats,
    frame_index: u32,
    accum_frames: u32,
    accum_ping_pong: bool,
    taa_ping_pong: bool,
    history_valid: bool,
    last_camera: Option<CameraState>,
    last_config: Option<RenderConfig>,

    // Optional NVIDIA OptiX AI Denoiser bridge + staging readback buffers
    optix_denoiser: Option<optix_denoiser::OptixDenoiserBackend>,
    optix_staging: Option<OptixStaging>,
    optix_init_failed: bool,

    // Optional GPU timestamp profiler (enabled when PATHENGINE_PROFILE=1)
    profiler: Option<GpuProfiler>,
}

struct GpuProfiler {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    timestamp_period_ns: f64,
    labels: Vec<String>,
}

impl GpuProfiler {
    const MAX_QUERIES: u32 = 32;

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        std::env::var_os("PATHENGINE_PROFILE")?;
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu_profiler_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: Self::MAX_QUERIES,
        });
        let buf_size = (Self::MAX_QUERIES as u64) * 8;
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_profiler_resolve"),
            size: buf_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_profiler_readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some(Self {
            query_set,
            resolve_buf,
            readback_buf,
            timestamp_period_ns: queue.get_timestamp_period() as f64,
            labels: Vec::new(),
        })
    }

    fn begin_frame(&mut self) {
        self.labels.clear();
    }

    fn alloc_pass(&mut self, label: impl Into<String>) -> Option<(u32, u32)> {
        let idx = (self.labels.len() as u32) * 2;
        if idx + 1 >= Self::MAX_QUERIES {
            return None;
        }
        self.labels.push(label.into());
        Some((idx, idx + 1))
    }

    fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let count = ((self.labels.len() as u32) * 2).min(Self::MAX_QUERIES);
        if count == 0 {
            return;
        }
        encoder.resolve_query_set(&self.query_set, 0..count, &self.resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.readback_buf, 0, (count as u64) * 8);
    }

    fn dump(&self, device: &wgpu::Device) {
        if self.labels.is_empty() {
            return;
        }
        let count = self.labels.len() * 2;
        let slice = self.readback_buf.slice(..((count * 8) as u64));
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if rx.recv().ok().and_then(|r| r.ok()).is_none() {
            return;
        }
        {
            let data = slice.get_mapped_range().unwrap();
            let timestamps: &[u64] = bytemuck::cast_slice(&data);
            let mut total_ms = 0.0;
            let mut parts = Vec::with_capacity(self.labels.len());
            for (i, label) in self.labels.iter().enumerate() {
                let t0 = timestamps[i * 2];
                let t1 = timestamps[i * 2 + 1];
                let ms = (t1.saturating_sub(t0) as f64) * self.timestamp_period_ns * 1e-6;
                total_ms += ms;
                parts.push(format!("{label}: {ms:.2}ms"));
            }
            eprintln!("[GPU Profile] total={total_ms:.2}ms | {}", parts.join(" | "));
        }
        self.readback_buf.unmap();
    }
}

struct OptixStaging {
    width: u32,
    height: u32,
    padded_bpr: u32,
    beauty_buf: wgpu::Buffer,
    albedo_buf: wgpu::Buffer,
    normal_buf: wgpu::Buffer,
    host_out: Vec<u8>,
}

impl OptixStaging {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = (width * 16).div_ceil(align) * align;
        let size = (padded_bpr as u64) * (height as u64);
        let mk = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        Self {
            width,
            height,
            padded_bpr,
            beauty_buf: mk("optix_beauty_staging"),
            albedo_buf: mk("optix_albedo_staging"),
            normal_buf: mk("optix_normal_staging"),
            host_out: vec![0u8; size as usize],
        }
    }
}

impl PathTracerRenderer {
    /// Initializes a headless `wgpu` device (preferring discrete high-performance Vulkan GPUs)
    /// and constructs a [`PathTracerRenderer`] targeting `(width, height)`.
    pub fn new_headless(width: u32, height: u32) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("Failed to request GPU adapter: {e}"))?;

        let info = adapter.get_info();
        info!(
            "PathTracerRenderer adapter: {} ({:?})",
            info.name, info.backend
        );

        let limits = adapter.limits();
        let mut features = wgpu::Features::empty();
        if std::env::var_os("PATHENGINE_PROFILE").is_some()
            && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("PathTracerDevice"),
            required_features: features,
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        Self::new_with_device(Arc::new(device), Arc::new(queue), width, height)
    }

    /// Constructs a [`PathTracerRenderer`] sharing an existing `wgpu` [`Device`] and [`Queue`].
    pub fn new_with_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 14 {
            return Err(format!(
                "Device max_storage_buffers_per_shader_stage ({}) is below required 14 for ReSTIR PT Enhanced",
                limits.max_storage_buffers_per_shader_stage
            ));
        }

        let width = width.max(1);
        let height = height.max(1);
        let info = device.adapter_info();
        let adapter_name = if info.name.is_empty() {
            "External GPU".to_string()
        } else {
            info.name
        };

        let pipelines = RendererPipelines::new(&device);

        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_uniforms"),
            size: size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let raster_selection_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster_selection"),
            size: size_of::<RasterSelectionUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &raster_selection_buf,
            0,
            bytemuck::bytes_of(&RasterSelectionUniform::default()),
        );

        let mut atrous_step_bufs = Vec::with_capacity(MAX_ATROUS_ITERS);
        for i in 0..MAX_ATROUS_ITERS {
            let params = AtrousParams {
                step_size: 1u32 << i,
                iter_idx: i as u32,
                _pad: [0; 2],
            };
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("atrous_params"),
                size: size_of::<AtrousParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytemuck::bytes_of(&params));
            atrous_step_bufs.push(buf);
        }

        let ubo_align = limits.min_uniform_buffer_offset_alignment.max(16);
        let restir_pair_params_stride = (size_of::<RestirPairParams>() as u32).div_ceil(ubo_align) * ubo_align;
        let restir_pair_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir_pair_params_buf"),
            size: (restir_pair_params_stride as u64) * 12,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for i in 0..12u32 {
            let p = RestirPairParams { map_id: i, _pad: [0; 3] };
            queue.write_buffer(
                &restir_pair_params_buf,
                (i * restir_pair_params_stride) as u64,
                bytemuck::bytes_of(&p),
            );
        }

        let vertices_buf = GrowableBuffer::new::<GpuVertex>(
            &device,
            "vertices_buf",
            wgpu::BufferUsages::STORAGE,
            &[GpuVertex::default()],
        );
        let tri_indices_buf = GrowableBuffer::new::<u32>(
            &device,
            "tri_indices_buf",
            wgpu::BufferUsages::STORAGE,
            &[0u32],
        );
        let blas_nodes_buf = GrowableBuffer::new::<[f32; 4]>(
            &device,
            "blas_nodes_buf",
            wgpu::BufferUsages::STORAGE,
            &[[0.0_f32; 4]; 2],
        );
        let tlas_nodes_buf = GrowableBuffer::new::<GpuBvhNode>(
            &device,
            "tlas_nodes_buf",
            wgpu::BufferUsages::STORAGE,
            &[GpuBvhNode::default()],
        );
        let instances_buf = GrowableBuffer::new::<GpuInstance>(
            &device,
            "instances_buf",
            wgpu::BufferUsages::STORAGE,
            &[GpuInstance::default()],
        );
        let materials_buf = GrowableBuffer::new::<GpuMaterial>(
            &device,
            "materials_buf",
            wgpu::BufferUsages::STORAGE,
            &[GpuMaterial::default()],
        );
        let lights_buf = GrowableBuffer::new::<GpuLight>(
            &device,
            "lights_buf",
            wgpu::BufferUsages::STORAGE,
            &[GpuLight::default()],
        );
        let emissive_tris_buf = GrowableBuffer::new::<GpuEmissiveTri>(
            &device,
            "emissive_tris_buf",
            wgpu::BufferUsages::STORAGE,
            &[GpuEmissiveTri::default()],
        );
        let tex_rects_buf = GrowableBuffer::new::<GpuTexRect>(
            &device,
            "tex_rects_buf",
            wgpu::BufferUsages::STORAGE,
            &[GpuTexRect {
                uv_rect: [0.0, 0.0, 1.0, 1.0],
            }],
        );

        let fallback_atlas = TextureAtlas::build(&[]);
        let (atlas_tex, atlas_view) = upload_atlas_texture(&device, &queue, &fallback_atlas);
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let scene_bg = create_scene_bind_group(
            &device,
            &pipelines.scene_bgl,
            &frame_uniform_buf,
            &vertices_buf.buffer,
            &tri_indices_buf.buffer,
            &blas_nodes_buf.buffer,
            &tlas_nodes_buf.buffer,
            &instances_buf.buffer,
            &materials_buf.buffer,
            &lights_buf.buffer,
            &emissive_tris_buf.buffer,
            &tex_rects_buf.buffer,
            &atlas_view,
            &atlas_sampler,
        );
        let raster_bg = create_raster_bind_group(
            &device,
            &pipelines.raster_bgl,
            &frame_uniform_buf,
            &vertices_buf.buffer,
            &tri_indices_buf.buffer,
            &instances_buf.buffer,
            &materials_buf.buffer,
            &lights_buf.buffer,
            &tex_rects_buf.buffer,
            &atlas_view,
            &atlas_sampler,
            &raster_selection_buf,
        );

        let targets = RenderTargets::new(
            &device,
            &pipelines,
            &frame_uniform_buf,
            &queue,
            &atrous_step_bufs,
            &restir_pair_params_buf,
            width,
            height,
        );

        let profiler = GpuProfiler::new(&device, &queue);
        Ok(Self {
            device,
            queue,
            adapter_name,
            pipelines,
            frame_uniform_buf,
            raster_selection_buf,
            atrous_step_bufs,
            restir_pair_params_buf,
            restir_pair_params_stride,
            vertices_buf,
            tri_indices_buf,
            blas_nodes_buf,
            tlas_nodes_buf,
            instances_buf,
            materials_buf,
            lights_buf,
            emissive_tris_buf,
            tex_rects_buf,
            atlas_tex,
            atlas_view,
            atlas_sampler,
            scene_bg,
            raster_bg,
            targets,
            cached_meshes: Vec::new(),
            blases: Vec::new(),
            global_vertices: Vec::new(),
            global_tri_indices: Vec::new(),
            global_blas_data: Vec::new(),
            cached_materials: Vec::new(),
            cached_tex_count: 0,
            raster_opaque_draws: Vec::new(),
            raster_transparent_draws: Vec::new(),
            selected_entity: None,
            hidden_entities: HashSet::new(),
            hidden_dirty: false,
            tlas_root_count: 0,
            stats: RendererStats::default(),
            frame_index: 0,
            accum_frames: 0,
            accum_ping_pong: false,
            taa_ping_pong: false,
            history_valid: false,
            last_camera: None,
            last_config: None,
            optix_denoiser: None,
            optix_staging: None,
            optix_init_failed: false,
            profiler,
        })
    }

    /// Resizes internal G-buffers, reservoir buffers, and display texture, resetting accumulation.
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.targets.width == width && self.targets.height == height {
            return;
        }
        self.targets = RenderTargets::new(
            &self.device,
            &self.pipelines,
            &self.frame_uniform_buf,
            &self.queue,
            &self.atrous_step_bufs,
            &self.restir_pair_params_buf,
            width,
            height,
        );
        self.history_valid = false;
        self.reset_accumulation();
    }

    /// Resets progressive accumulation and temporal history index.
    pub fn reset_accumulation(&mut self) {
        self.accum_frames = 0;
    }

    /// Sets the selected entity highlighted in Editor Rasterization mode.
    pub fn set_selected_entity(&mut self, entity: Option<EntityId>) {
        self.selected_entity = entity;
    }

    /// Sets entities temporarily hidden from camera primary rays and rasterization
    /// while remaining visible to shadow rays and indirect bounces.
    pub fn set_hidden_entities(&mut self, hidden: &HashSet<EntityId>) {
        if &self.hidden_entities != hidden {
            self.hidden_entities = hidden.clone();
            self.hidden_dirty = true;
        }
    }

    /// Synchronizes CPU [`SceneGraph`] meshes, materials, textures, lights, and BVHs with the GPU.
    pub fn sync_scene(&mut self, scene: &SceneGraph, dirty_meshes: &[MeshId], full_rebuild: bool) {
        let mut need_rebind = false;
        let mut scene_changed = full_rebuild || self.hidden_dirty;
        self.hidden_dirty = false;

        // Detect whether topology changed on any dirty mesh or mesh count changed.
        let mut need_full_meshes = full_rebuild || self.cached_meshes.len() != scene.meshes.len();
        if !need_full_meshes {
            for &mid in dirty_meshes {
                let idx = mid.0 as usize;
                let Some(mesh) = scene.meshes.get(idx) else {
                    continue;
                };
                let Some(meta) = self.cached_meshes.get(idx) else {
                    need_full_meshes = true;
                    break;
                };
                if mesh.vertices.len() as u32 != meta.vert_count
                    || (mesh.indices.len() / 3) as u32 != meta.tri_count
                {
                    need_full_meshes = true;
                    break;
                }
            }
        }

        if need_full_meshes {
            scene_changed = true;

            // Rebuild texture atlas if full_rebuild or texture count changed.
            if full_rebuild || self.cached_tex_count != scene.textures.len() {
                let atlas = TextureAtlas::build(&scene.textures);
                let (tex, view) = upload_atlas_texture(&self.device, &self.queue, &atlas);
                self.atlas_tex = tex;
                self.atlas_view = view;
                let _ = self.tex_rects_buf.upload(&self.device, &self.queue, &atlas.rects);
                need_rebind = true;
                self.cached_tex_count = scene.textures.len();
            }

            // Build BLAS per mesh and flatten into global vertex/index/node+tri buffers.
            self.cached_meshes.clear();
            self.blases.clear();
            self.global_vertices.clear();
            self.global_tri_indices.clear();
            self.global_blas_data.clear();

            let mut total_blas_nodes = 0_u32;
            for mesh in &scene.meshes {
                let vert_offset = self.global_vertices.len() as u32;
                let vert_count = mesh.vertices.len() as u32;
                let tri_offset = (self.global_tri_indices.len() / 3) as u32;
                let blas_node_offset = total_blas_nodes;

                for v in &mesh.vertices {
                    self.global_vertices.push(GpuVertex {
                        pos_u: [v.position[0], v.position[1], v.position[2], v.uv[0]],
                        norm_v: [v.normal[0], v.normal[1], v.normal[2], v.uv[1]],
                        tangent: v.tangent,
                    });
                }

                let blas = build_blas(mesh);
                let tri_count = blas.num_tris as u32;
                let blas_node_count = blas.nodes.len() as u32;

                for &local_idx in &blas.tri_indices {
                    self.global_tri_indices.push(vert_offset + local_idx);
                }
                for n in &blas.nodes {
                    self.global_blas_data.push([
                        n.aabb_min[0],
                        n.aabb_min[1],
                        n.aabb_min[2],
                        f32::from_bits(n.left_first),
                    ]);
                    self.global_blas_data.push([
                        n.aabb_max[0],
                        n.aabb_max[1],
                        n.aabb_max[2],
                        f32::from_bits(n.tri_count),
                    ]);
                }
                total_blas_nodes += blas_node_count;

                self.cached_meshes.push(CachedMeshMeta {
                    vert_offset,
                    vert_count,
                    tri_offset,
                    tri_count,
                    blas_node_offset,
                    blas_node_count,
                    bvh_tri_vec4_offset: 0,
                });
                self.blases.push(Some(blas));
            }

            // Append contiguous local-space triangle packets (v0, e1, e2) in BLAS leaf order.
            for meta in &mut self.cached_meshes {
                meta.bvh_tri_vec4_offset = self.global_blas_data.len() as u32;
                let t_start = meta.tri_offset as usize;
                let t_end = t_start + meta.tri_count as usize;
                for t in t_start..t_end {
                    let base = t * 3;
                    let p0 = self.global_vertices[self.global_tri_indices[base] as usize].pos_u;
                    let p1 = self.global_vertices[self.global_tri_indices[base + 1] as usize].pos_u;
                    let p2 = self.global_vertices[self.global_tri_indices[base + 2] as usize].pos_u;
                    self.global_blas_data.push([p0[0], p0[1], p0[2], 0.0]);
                    self.global_blas_data.push([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2], 0.0]);
                    self.global_blas_data.push([p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2], 0.0]);
                }
            }

            need_rebind |= self
                .vertices_buf
                .upload(&self.device, &self.queue, &self.global_vertices);
            need_rebind |=
                self.tri_indices_buf
                    .upload(&self.device, &self.queue, &self.global_tri_indices);
            need_rebind |=
                self.blas_nodes_buf
                    .upload(&self.device, &self.queue, &self.global_blas_data);
        } else if !dirty_meshes.is_empty() {
            scene_changed = true;
            for &mid in dirty_meshes {
                let idx = mid.0 as usize;
                let (Some(mesh), Some(meta), Some(Some(blas))) = (
                    scene.meshes.get(idx),
                    self.cached_meshes.get(idx),
                    self.blases.get_mut(idx),
                ) else {
                    continue;
                };

                refit_blas(blas, mesh);

                let v_start = meta.vert_offset as usize;
                let v_end = v_start + meta.vert_count as usize;
                for (local_i, v) in mesh.vertices.iter().enumerate() {
                    self.global_vertices[v_start + local_i] = GpuVertex {
                        pos_u: [v.position[0], v.position[1], v.position[2], v.uv[0]],
                        norm_v: [v.normal[0], v.normal[1], v.normal[2], v.uv[1]],
                        tangent: v.tangent,
                    };
                }
                self.queue.write_buffer(
                    &self.vertices_buf.buffer,
                    (v_start * size_of::<GpuVertex>()) as u64,
                    bytemuck::cast_slice(&self.global_vertices[v_start..v_end]),
                );

                let n_start_vec4 = (meta.blas_node_offset as usize) * 2;
                let n_end_vec4 = n_start_vec4 + (meta.blas_node_count as usize) * 2;
                for (ni, n) in blas.nodes.iter().enumerate() {
                    self.global_blas_data[n_start_vec4 + ni * 2] = [
                        n.aabb_min[0],
                        n.aabb_min[1],
                        n.aabb_min[2],
                        f32::from_bits(n.left_first),
                    ];
                    self.global_blas_data[n_start_vec4 + ni * 2 + 1] = [
                        n.aabb_max[0],
                        n.aabb_max[1],
                        n.aabb_max[2],
                        f32::from_bits(n.tri_count),
                    ];
                }
                self.queue.write_buffer(
                    &self.blas_nodes_buf.buffer,
                    (n_start_vec4 * size_of::<[f32; 4]>()) as u64,
                    bytemuck::cast_slice(&self.global_blas_data[n_start_vec4..n_end_vec4]),
                );

                let tri_v4_start = meta.bvh_tri_vec4_offset as usize;
                let tri_v4_end = tri_v4_start + (meta.tri_count as usize) * 3;
                let t_start = meta.tri_offset as usize;
                for local_t in 0..(meta.tri_count as usize) {
                    let base = (t_start + local_t) * 3;
                    let p0 = self.global_vertices[self.global_tri_indices[base] as usize].pos_u;
                    let p1 = self.global_vertices[self.global_tri_indices[base + 1] as usize].pos_u;
                    let p2 = self.global_vertices[self.global_tri_indices[base + 2] as usize].pos_u;
                    let dst = tri_v4_start + local_t * 3;
                    self.global_blas_data[dst] = [p0[0], p0[1], p0[2], 0.0];
                    self.global_blas_data[dst + 1] = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2], 0.0];
                    self.global_blas_data[dst + 2] = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2], 0.0];
                }
                if tri_v4_end > tri_v4_start {
                    self.queue.write_buffer(
                        &self.blas_nodes_buf.buffer,
                        (tri_v4_start * size_of::<[f32; 4]>()) as u64,
                        bytemuck::cast_slice(&self.global_blas_data[tri_v4_start..tri_v4_end]),
                    );
                }
            }
        }

        // Update materials whenever changed.
        if full_rebuild || self.cached_materials != scene.materials {
            let gpu_mats: Vec<GpuMaterial> = if scene.materials.is_empty() {
                vec![GpuMaterial::default()]
            } else {
                scene.materials.iter().map(pack_material).collect()
            };
            need_rebind |= self.materials_buf.upload(&self.device, &self.queue, &gpu_mats);
            self.cached_materials = scene.materials.clone();
            scene_changed = true;
        }

        // Collect active mesh instances & lights deterministically by EntityId.
        let mut node_ids: Vec<_> = scene.nodes().keys().copied().collect();
        node_ids.sort_unstable();

        let mut gpu_instances = Vec::new();
        let mut world_aabbs = Vec::new();
        let mut gpu_lights = Vec::new();
        let mut total_tris = 0_u32;

        for eid in node_ids {
            if !scene.is_effectively_enabled(eid) {
                continue;
            }
            let Some(node) = scene.get(eid) else {
                continue;
            };

            if let Some(mr) = node.mesh_renderer {
                let mesh_idx = mr.dynamic_mesh.unwrap_or(mr.mesh_id).0 as usize;
                if let (Some(meta), Some(Some(blas))) =
                    (self.cached_meshes.get(mesh_idx), self.blases.get(mesh_idx))
                {
                    if meta.tri_count > 0 {
                        let l2w = node.world_matrix;
                        let prev_l2w = node.prev_world_matrix;
                        if l2w != prev_l2w {
                            scene_changed = true;
                        }
                        let w2l = l2w.inverse();
                        let normal_mat = w2l.transpose();

                        let mat_idx = (mr.material_id.0 as usize)
                            .min(scene.materials.len().saturating_sub(1)) as u32;
                        let is_emissive = scene
                            .materials
                            .get(mat_idx as usize)
                            .map(|m| {
                                let l = 0.2126 * m.emission[0]
                                    + 0.7152 * m.emission[1]
                                    + 0.0722 * m.emission[2];
                                u32::from(m.emission_strength > 0.0 && l > 0.0)
                            })
                            .unwrap_or(0);

                        let cam_visible = !self.hidden_entities.contains(&eid);
                        let vis_flags = u32::from(mr.cast_shadows) | (u32::from(cam_visible) << 1);
                        gpu_instances.push(GpuInstance {
                            local_to_world: l2w.to_cols_array_2d(),
                            world_to_local: w2l.to_cols_array_2d(),
                            normal_matrix: normal_mat.to_cols_array_2d(),
                            prev_local_to_world: prev_l2w.to_cols_array_2d(),
                            meta: [
                                meta.blas_node_offset,
                                meta.tri_offset,
                                mat_idx,
                                (eid.0 & 0xFFFF_FFFF) as u32,
                            ],
                            meta2: [
                                (eid.0 >> 32) as u32,
                                vis_flags,
                                is_emissive,
                                mesh_idx as u32,
                            ],
                        });
                        world_aabbs.push(if blas.aabb.is_valid() {
                            blas.aabb.transform(l2w)
                        } else {
                            Aabb::empty()
                        });
                        total_tris = total_tris.saturating_add(meta.tri_count);
                    }
                }
            }

            if let Some(light) = node.light {
                let world_pos = node.world_matrix.w_axis.truncate();
                let world_dir = node
                    .world_matrix
                    .transform_vector3(Vec3::NEG_Z)
                    .normalize_or(Vec3::NEG_Z);

                let (kind_f, extra) = match light.kind {
                    LightKind::Point => (0.0, [0.0; 4]),
                    LightKind::Spot => (
                        1.0,
                        [light.inner_cone.cos(), light.outer_cone.cos(), 0.0, 0.0],
                    ),
                    LightKind::AreaQuad { width, height } => (
                        2.0,
                        [
                            width.max(1e-4),
                            height.max(1e-4),
                            (width * height).max(1e-6),
                            0.0,
                        ],
                    ),
                    LightKind::Directional => (3.0, [0.0; 4]),
                };

                gpu_lights.push(GpuLight {
                    pos_kind: [world_pos.x, world_pos.y, world_pos.z, kind_f],
                    dir_range: [world_dir.x, world_dir.y, world_dir.z, light.range],
                    color_intensity: [
                        light.color[0],
                        light.color[1],
                        light.color[2],
                        light.intensity,
                    ],
                    extra,
                });
            }
        }

        let tlas_nodes = build_tlas(&mut gpu_instances, &world_aabbs);
        let inst_mesh_indices: Vec<usize> =
            gpu_instances.iter().map(|i| i.meta2[3] as usize).collect();

        self.raster_opaque_draws.clear();
        self.raster_transparent_draws.clear();
        for (inst_idx, inst) in gpu_instances.iter().enumerate() {
            if (inst.meta2[1] & 2) == 0 {
                continue;
            }
            let mesh_idx = inst.meta2[3] as usize;
            let mat_idx = inst.meta[2] as usize;
            let is_transparent = scene
                .materials
                .get(mat_idx)
                .is_some_and(|m| m.transmission > 0.05);
            if let Some(meta) = self.cached_meshes.get(mesh_idx) {
                if meta.tri_count > 0 {
                    let item = (inst_idx as u32, meta.tri_count * 3);
                    if is_transparent {
                        self.raster_transparent_draws.push(item);
                    } else {
                        self.raster_opaque_draws.push(item);
                    }
                }
            }
        }

        let emissive_tris = build_emissive_table(
            &gpu_instances,
            &self.blases,
            &inst_mesh_indices,
            &self.global_vertices,
            &self.global_tri_indices,
            &scene.materials,
        );

        // Replace `meta2[3]` (mesh_idx) with packed `bvh_tri_vec4_offset` for GPU ray traversal.
        for (inst, &mesh_idx) in gpu_instances.iter_mut().zip(&inst_mesh_indices) {
            inst.meta2[3] = self.cached_meshes[mesh_idx].bvh_tri_vec4_offset;
        }

        let num_instances = gpu_instances.len() as u32;
        let num_lights = gpu_lights.len() as u32;
        let num_emissive = emissive_tris.len() as u32;
        if self.stats.instances != num_instances || self.stats.lights != num_lights {
            scene_changed = true;
        }

        self.tlas_root_count = if num_instances > 0 { 1 } else { 0 };
        need_rebind |= self
            .tlas_nodes_buf
            .upload(&self.device, &self.queue, &tlas_nodes);
        need_rebind |= self
            .instances_buf
            .upload(&self.device, &self.queue, &gpu_instances);
        need_rebind |= self
            .lights_buf
            .upload(&self.device, &self.queue, &gpu_lights);
        need_rebind |= self
            .emissive_tris_buf
            .upload(&self.device, &self.queue, &emissive_tris);

        if need_rebind {
            self.scene_bg = create_scene_bind_group(
                &self.device,
                &self.pipelines.scene_bgl,
                &self.frame_uniform_buf,
                &self.vertices_buf.buffer,
                &self.tri_indices_buf.buffer,
                &self.blas_nodes_buf.buffer,
                &self.tlas_nodes_buf.buffer,
                &self.instances_buf.buffer,
                &self.materials_buf.buffer,
                &self.lights_buf.buffer,
                &self.emissive_tris_buf.buffer,
                &self.tex_rects_buf.buffer,
                &self.atlas_view,
                &self.atlas_sampler,
            );
            self.raster_bg = create_raster_bind_group(
                &self.device,
                &self.pipelines.raster_bgl,
                &self.frame_uniform_buf,
                &self.vertices_buf.buffer,
                &self.tri_indices_buf.buffer,
                &self.instances_buf.buffer,
                &self.materials_buf.buffer,
                &self.lights_buf.buffer,
                &self.tex_rects_buf.buffer,
                &self.atlas_view,
                &self.atlas_sampler,
                &self.raster_selection_buf,
            );
        }

        self.stats.triangles = total_tris;
        self.stats.instances = num_instances;
        self.stats.lights = num_lights;
        self.stats.emissive_tris = num_emissive;

        if full_rebuild {
            self.history_valid = false;
        }
        if scene_changed {
            self.reset_accumulation();
        }
    }

    /// Encodes a full path-tracing, ReSTIR, denoising, and tone-mapping frame into `encoder`.
    pub fn render_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        camera: &CameraState,
        prev_camera: &CameraState,
        config: &RenderConfig,
    ) {
        if self.last_camera.as_ref() != Some(camera) || camera != prev_camera {
            self.reset_accumulation();
        }
        if let Some(prev_cfg) = &self.last_config {
            if prev_cfg.viewport_mode != config.viewport_mode
                || prev_cfg.integrator != config.integrator
                || prev_cfg.restir_temporal != config.restir_temporal
                || prev_cfg.effective_denoiser() != config.effective_denoiser()
            {
                self.history_valid = false;
            }
            if prev_cfg != config {
                self.reset_accumulation();
            }
        }

        let w = self.targets.width;
        let h = self.targets.height;
        let denoiser_mode = config.effective_denoiser();
        let denoiser_enabled = denoiser_mode != DenoiserMode::Off;

        let (jitter_x, jitter_y) = if denoiser_enabled {
            let j = (self.frame_index % 8) + 1;
            (halton(j, 2) - 0.5, halton(j, 3) - 0.5)
        } else if config.progressive_accumulate {
            (
                halton(self.frame_index + 1, 2) - 0.5,
                halton(self.frame_index + 1, 3) - 0.5,
            )
        } else {
            (0.0, 0.0)
        };

        let elev = config.sun_elevation_deg.to_radians();
        let azim = config.sun_azimuth_deg.to_radians();
        let sun_dir = Vec3::new(
            elev.cos() * azim.cos(),
            elev.sin(),
            elev.cos() * azim.sin(),
        )
        .normalize_or(Vec3::Y);

        let integrator_id = match config.integrator {
            IntegratorMode::ReStirPT => 0u32,
            IntegratorMode::ReStirPTEnhanced => 4u32,
            IntegratorMode::ReStirDI => 1u32,
            IntegratorMode::PathTracingNEE => 2u32,
            IntegratorMode::PurePathTracing => 3u32,
        };
        let tonemap_id = match config.tonemap {
            ToneMapMode::AgX => 0.0,
            ToneMapMode::AcesFilmic => 1.0,
            ToneMapMode::Reinhard => 2.0,
        };

        let cam_fwd = camera.forward();
        let cam_right = camera.right();
        let cam_up = camera.up_vec();
        let view_proj = camera.view_proj_matrix();
        let inv_view_proj = view_proj.inverse();
        let prev_view_proj = prev_camera.view_proj_matrix();

        let uniforms = FrameUniforms {
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, 1.0],
            camera_forward: [cam_fwd.x, cam_fwd.y, cam_fwd.z, 0.0],
            camera_right: [cam_right.x, cam_right.y, cam_right.z, camera.aspect],
            camera_up: [cam_up.x, cam_up.y, cam_up.z, (0.5 * camera.fov_y_rad).tan()],
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            dims_frame: [w, h, self.frame_index, self.accum_frames],
            pt_params: [
                config.max_bounces.max(1),
                config.spp_per_frame.max(1),
                integrator_id,
                config.restir_m_cap.max(1),
            ],
            pt_flags: [
                u32::from(config.restir_temporal),
                u32::from(config.restir_spatial),
                config.restir_spatial_taps,
                if denoiser_mode == DenoiserMode::Reblur {
                    2u32
                } else {
                    config.denoise_iterations.clamp(1, MAX_ATROUS_ITERS as u32)
                },
            ],
            pt_floats: [
                config.restir_spatial_radius,
                config.firefly_clamp,
                config.exposure,
                tonemap_id,
            ],
            sun_dir_elev: [sun_dir.x, sun_dir.y, sun_dir.z, config.sun_intensity],
            sky_dof: [
                config.sky_intensity,
                config.dof_aperture,
                config.dof_focus_dist,
                if config.russian_roulette { 1.0 } else { 0.0 },
            ],
            counts: [
                self.stats.instances,
                self.stats.lights,
                self.stats.emissive_tris,
                self.tlas_root_count,
            ],
            jitter_flags: [
                jitter_x,
                jitter_y,
                if denoiser_enabled { 1.0 } else { 0.0 },
                if config.progressive_accumulate { 1.0 } else { 0.0 },
            ],
            history_flags: [u32::from(self.history_valid), 0, 0, 0],
        };

        self.queue
            .write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if config.viewport_mode == ViewportRenderMode::Raster {
            let sel = match self.selected_entity {
                Some(eid) => RasterSelectionUniform {
                    selected_entity_low: (eid.0 & 0xFFFF_FFFF) as u32,
                    selected_entity_high: (eid.0 >> 32) as u32,
                    has_selection: 1,
                    _pad: 0,
                },
                None => RasterSelectionUniform::default(),
            };
            self.queue
                .write_buffer(&self.raster_selection_buf, 0, bytemuck::bytes_of(&sel));

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("editor_raster_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.raster_msaa_view,
                        depth_slice: None,
                        resolve_target: Some(&self.targets.display_view),
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &self.raster_bg, &[]);
                pass.set_pipeline(&self.pipelines.raster_sky);
                pass.draw(0..3, 0..1);

                pass.set_pipeline(&self.pipelines.raster_mesh);
                for &(inst_idx, vert_count) in &self.raster_opaque_draws {
                    pass.draw(0..vert_count, inst_idx..(inst_idx + 1));
                }
                if !self.raster_transparent_draws.is_empty() {
                    pass.set_pipeline(&self.pipelines.raster_mesh_transparent);
                    for &(inst_idx, vert_count) in &self.raster_transparent_draws {
                        pass.draw(0..vert_count, inst_idx..(inst_idx + 1));
                    }
                }
            }

            self.frame_index = self.frame_index.wrapping_add(1);
            self.accum_frames = 0;
            self.history_valid = false;
            self.stats.accum_frames = 0;
            self.last_camera = Some(*camera);
            self.last_config = Some(config.clone());
            return;
        }

        if let Some(p) = self.profiler.as_mut() {
            p.begin_frame();
        }
        let wg_x = w.div_ceil(8);
        let wg_y = h.div_ceil(8);
        let accum_ping_pong = self.accum_ping_pong;
        let mut final_hdr_is_b = false;

        let try_optix = denoiser_mode == DenoiserMode::OptixAi && !self.optix_init_failed;
        let mut optix_completed = false;

        if try_optix {
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = (w * 16).div_ceil(align) * align;

            let init_res: Result<(), String> = (|| {
                if self.optix_denoiser.is_none() {
                    self.optix_denoiser = Some(optix_denoiser::OptixDenoiserBackend::new(
                        w,
                        h,
                        padded_bpr,
                    )?);
                } else if let Some(ref mut optix) = self.optix_denoiser {
                    optix.resize(w, h, padded_bpr)?;
                }
                Ok(())
            })();

            if let Err(err) = init_res {
                warn!("OptiX AI Denoiser init/resize failed; falling back to SVGF: {err}");
                self.optix_init_failed = true;
                self.optix_denoiser = None;
            } else {
                let need_staging = self
                    .optix_staging
                    .as_ref()
                    .is_none_or(|s| s.width != w || s.height != h);
                if need_staging {
                    self.optix_staging = Some(OptixStaging::new(&self.device, w, h));
                }

                let mut pre_encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("optix_pre_denoise_encoder"),
                        });
                self.encode_gbuffer_and_integrator(&mut pre_encoder, config, wg_x, wg_y);
                {
                    let mut pass = pre_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("accum_progressive_optix"),
                        timestamp_writes: None,
                    });
                    let accum_bg = if accum_ping_pong {
                        &self.targets.accum_bg_1
                    } else {
                        &self.targets.accum_bg_0
                    };
                    pass.set_pipeline(&self.pipelines.accum_progressive);
                    pass.set_bind_group(0, accum_bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }

                let staging = self.optix_staging.as_mut().unwrap();
                let copy_extent = wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                };
                for (tex, dst_buf) in [
                    (&self.targets.hdr_a, &staging.beauty_buf),
                    (&self.targets.gb_albedo_metal, &staging.albedo_buf),
                    (&self.targets.gb_norm_rough, &staging.normal_buf),
                ] {
                    pre_encoder.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture: tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: dst_buf,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(staging.padded_bpr),
                                rows_per_image: Some(h),
                            },
                        },
                        copy_extent,
                    );
                }
                self.queue.submit(Some(pre_encoder.finish()));

                let (tx0, rx0) = std::sync::mpsc::channel();
                let (tx1, rx1) = std::sync::mpsc::channel();
                let (tx2, rx2) = std::sync::mpsc::channel();
                staging
                    .beauty_buf
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        let _ = tx0.send(r);
                    });
                staging
                    .albedo_buf
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        let _ = tx1.send(r);
                    });
                staging
                    .normal_buf
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        let _ = tx2.send(r);
                    });

                let run_res: Result<(), String> = (|| {
                    self.device
                        .poll(wgpu::PollType::wait_indefinitely())
                        .map_err(|e| format!("GPU poll failed during OptiX readback: {e}"))?;
                    rx0.recv()
                        .map_err(|e| format!("OptiX beauty map channel error: {e}"))?
                        .map_err(|e| format!("OptiX beauty map failed: {e}"))?;
                    rx1.recv()
                        .map_err(|e| format!("OptiX albedo map channel error: {e}"))?
                        .map_err(|e| format!("OptiX albedo map failed: {e}"))?;
                    rx2.recv()
                        .map_err(|e| format!("OptiX normal map channel error: {e}"))?
                        .map_err(|e| format!("OptiX normal map failed: {e}"))?;

                    let b_view = staging
                        .beauty_buf
                        .slice(..)
                        .get_mapped_range()
                        .map_err(|e| format!("beauty range: {e}"))?;
                    let a_view = staging
                        .albedo_buf
                        .slice(..)
                        .get_mapped_range()
                        .map_err(|e| format!("albedo range: {e}"))?;
                    let n_view = staging
                        .normal_buf
                        .slice(..)
                        .get_mapped_range()
                        .map_err(|e| format!("normal range: {e}"))?;

                    let optix = self.optix_denoiser.as_mut().unwrap();
                    optix.denoise_rgba32f(
                        &b_view,
                        &a_view,
                        &n_view,
                        cam_right,
                        cam_up,
                        cam_fwd,
                        &mut staging.host_out,
                    )
                })();

                staging.beauty_buf.unmap();
                staging.albedo_buf.unmap();
                staging.normal_buf.unmap();

                match run_res {
                    Ok(()) => {
                        self.queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &self.targets.hdr_b,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            &staging.host_out,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(staging.padded_bpr),
                                rows_per_image: Some(h),
                            },
                            wgpu::Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                        );
                        final_hdr_is_b = true;
                        optix_completed = true;
                    }
                    Err(err) => {
                        warn!("OptiX AI Denoiser execution failed; falling back to SVGF: {err}");
                        self.optix_init_failed = true;
                        self.optix_denoiser = None;
                    }
                }
            }
        }

        if !optix_completed {
            self.encode_gbuffer_and_integrator(encoder, config, wg_x, wg_y);

            if denoiser_mode != DenoiserMode::Off {
                {
                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("denoise_temporal"));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("denoise_temporal"),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    let accum_bg = if accum_ping_pong {
                        &self.targets.accum_bg_1
                    } else {
                        &self.targets.accum_bg_0
                    };
                    pass.set_pipeline(&self.pipelines.denoise_temporal);
                    pass.set_bind_group(0, accum_bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }

                let iters = if denoiser_mode == DenoiserMode::Reblur {
                    2
                } else {
                    (config.denoise_iterations as usize).clamp(1, MAX_ATROUS_ITERS)
                };
                for i in 0..iters {
                    let bg = if i % 2 == 0 {
                        &self.targets.atrous_bg_ab[i]
                    } else {
                        &self.targets.atrous_bg_ba[i]
                    };
                    let reblur = denoiser_mode == DenoiserMode::Reblur;
                    let pass_label = if reblur { "reblur_blur" } else { "denoise_atrous" };
                    let ts = self.profiler.as_mut().and_then(|p| {
                        p.alloc_pass(if reblur {
                            format!("reblur_{i}")
                        } else {
                            format!("atrous_{i}")
                        })
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(pass_label),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(if reblur { &self.pipelines.reblur_blur } else { &self.pipelines.denoise_atrous });
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                    final_hdr_is_b = !final_hdr_is_b;
                }
            } else {
                let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("accum_progressive"));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("accum_progressive"),
                    timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(e),
                    }),
                });
                let accum_bg = if accum_ping_pong {
                    &self.targets.accum_bg_1
                } else {
                    &self.targets.accum_bg_0
                };
                pass.set_pipeline(&self.pipelines.accum_progressive);
                pass.set_bind_group(0, accum_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        // Always preserve current frame G-buffer for next frame's temporal ReSTIR & denoiser validation.
        {
            let copy_extent = wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            };
            for (src_tex, dst_tex) in [
                (&self.targets._gb_pos_depth, &self.targets.prev_gb_pos_depth),
                (&self.targets.gb_norm_rough, &self.targets.prev_gb_norm_rough),
            ] {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: src_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: dst_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    copy_extent,
                );
            }
        }

        self.accum_ping_pong = !self.accum_ping_pong;

        // 3.5 Temporal Anti-Aliasing (TAA) resolve after denoiser remodulation
        let use_taa = denoiser_mode != DenoiserMode::Off;
        let taa_out_is_b = self.taa_ping_pong;
        if use_taa {
            let taa_bg = match (final_hdr_is_b, taa_out_is_b) {
                (false, false) => &self.targets.taa_bg_a_to_a,
                (true, false) => &self.targets.taa_bg_b_to_a,
                (false, true) => &self.targets.taa_bg_a_to_b,
                (true, true) => &self.targets.taa_bg_b_to_b,
            };
            let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("taa"));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("taa_pass"),
                timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                    query_set: &p.query_set,
                    beginning_of_pass_write_index: Some(b),
                    end_of_pass_write_index: Some(e),
                }),
            });
            pass.set_pipeline(&self.pipelines.taa_resolve);
            pass.set_bind_group(0, taa_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
            self.taa_ping_pong = !self.taa_ping_pong;
        }

        // 4. Tone mapping pass
        let tonemap_bg = if use_taa {
            if taa_out_is_b {
                &self.targets.tonemap_bg_taa_b
            } else {
                &self.targets.tonemap_bg_taa_a
            }
        } else if final_hdr_is_b {
            &self.targets.tonemap_bg_b
        } else {
            &self.targets.tonemap_bg_a
        };
        {
            let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("tonemap"));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tonemap_pass"),
                timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                    query_set: &p.query_set,
                    beginning_of_pass_write_index: Some(b),
                    end_of_pass_write_index: Some(e),
                }),
            });
            pass.set_pipeline(&self.pipelines.tonemap);
            pass.set_bind_group(0, tonemap_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if let Some(p) = self.profiler.as_ref() {
            p.resolve(encoder);
        }

        self.frame_index = self.frame_index.wrapping_add(1);
        self.accum_frames = self.accum_frames.saturating_add(1);
        self.history_valid = true;
        self.stats.accum_frames = self.accum_frames;
        self.last_camera = Some(*camera);
        self.last_config = Some(config.clone());
    }

    /// Returns `true` if NVIDIA CUDA + OptiX AI Denoiser libraries are loadable on this host.
    pub fn is_optix_available() -> bool {
        optix_denoiser::is_optix_runtime_available()
    }

    /// Returns `true` if this renderer currently has an active OptiX AI Denoiser instance.
    pub fn is_optix_active(&self) -> bool {
        self.optix_denoiser.is_some() && !self.optix_init_failed
    }

    /// Prints GPU pass timestamp timings when `PATHENGINE_PROFILE` is enabled.
    pub fn dump_profile(&self) {
        if let Some(p) = self.profiler.as_ref() {
            p.dump(&self.device);
        }
    }

    fn encode_gbuffer_and_integrator(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        config: &RenderConfig,
        wg_x: u32,
        wg_y: u32,
    ) {
        {
            let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("gbuffer"));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gbuffer_pass"),
                timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                    query_set: &p.query_set,
                    beginning_of_pass_write_index: Some(b),
                    end_of_pass_write_index: Some(e),
                }),
            });
            pass.set_pipeline(&self.pipelines.gbuffer);
            pass.set_bind_group(0, &self.scene_bg, &[]);
            pass.set_bind_group(1, &self.targets.gbuffer_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        match config.integrator {
            IntegratorMode::PurePathTracing => {
                let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("pt_pure"));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pt_pure_pass"),
                    timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(e),
                    }),
                });
                pass.set_pipeline(&self.pipelines.pt_pure);
                pass.set_bind_group(0, &self.scene_bg, &[]);
                pass.set_bind_group(1, &self.targets.pathtrace_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            IntegratorMode::PathTracingNEE => {
                let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("pt_nee"));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pt_nee_pass"),
                    timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                        query_set: &p.query_set,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(e),
                    }),
                });
                pass.set_pipeline(&self.pipelines.pt_nee);
                pass.set_bind_group(0, &self.scene_bg, &[]);
                pass.set_bind_group(1, &self.targets.pathtrace_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            IntegratorMode::ReStirDI => {
                for (label, pipeline) in [
                    ("restir_di_initial", &self.pipelines.restir_di_initial),
                    ("restir_di_temporal", &self.pipelines.restir_di_temporal),
                    ("restir_di_spatial_shade", &self.pipelines.restir_di_spatial_shade),
                ] {
                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass(label));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &self.scene_bg, &[]);
                    pass.set_bind_group(1, &self.targets.restir_di_bg, &[0]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
            }
            IntegratorMode::ReStirPT | IntegratorMode::ReStirPTEnhanced => {
                let is_enhanced = config.integrator == IntegratorMode::ReStirPTEnhanced;
                let taps = if is_enhanced && config.restir_spatial {
                    config.restir_spatial_taps.min(12)
                } else {
                    0
                };
                if is_enhanced {
                    encoder.clear_buffer(&self.targets._pt_replay_queue, 0, Some(4));
                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("restir_pt_duplication_map"));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir_pt_duplication_map"),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(&self.pipelines.restir_pt_duplication_map);
                    pass.set_bind_group(0, &self.scene_bg, &[]);
                    pass.set_bind_group(1, &self.targets.restir_pt_bg, &[0]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                for (label, pipeline) in [
                    ("restir_pt_initial", &self.pipelines.restir_pt_initial),
                    ("restir_pt_temporal", &self.pipelines.restir_pt_temporal),
                ] {
                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass(label));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &self.scene_bg, &[]);
                    pass.set_bind_group(1, &self.targets.restir_pt_bg, &[0]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                if is_enhanced && taps > 0 {
                    // Temporal reuse has consumed the duplication confidence.
                    // Reuse its prefix as a per-pixel enqueue guard for the
                    // serialized spatial pair passes.
                    encoder.clear_buffer(
                        &self.targets._pt_duplication_map,
                        0,
                        Some(
                            (self.targets.width as u64)
                                * (self.targets.height as u64)
                                * size_of::<u32>() as u64,
                        ),
                    );
                }
                if is_enhanced {
                    for pair_pass in 0..taps {
                        let bind_group = if pair_pass % 2 == 0 {
                            &self.targets.restir_pt_pair_bg_forward
                        } else {
                            &self.targets.restir_pt_pair_bg_reverse
                        };
                        let label = format!("restir_pt_spatial_pair_{pair_pass}");
                        let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass(&label));
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(&label),
                            timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                                query_set: &p.query_set,
                                beginning_of_pass_write_index: Some(b),
                                end_of_pass_write_index: Some(e),
                            }),
                        });
                        pass.set_pipeline(&self.pipelines.restir_pt_spatial_pair);
                        pass.set_bind_group(0, &self.scene_bg, &[]);
                        let offset = pair_pass * self.restir_pair_params_stride;
                        pass.set_bind_group(1, bind_group, &[offset]);
                        pass.dispatch_workgroups(wg_x, wg_y, 1);
                    }
                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("restir_pt_finalize_replay_queue"));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir_pt_finalize_replay_queue"),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(&self.pipelines.restir_pt_finalize_replay_queue);
                    pass.set_bind_group(0, &self.scene_bg, &[]);
                    pass.set_bind_group(1, &self.targets.restir_pt_bg, &[0]);
                    pass.dispatch_workgroups(1, 1, 1);
                    drop(pass);
                    encoder.copy_buffer_to_buffer(
                        &self.targets._pt_replay_queue,
                        4,
                        &self.targets._pt_replay_indirect_args,
                        0,
                        12,
                    );

                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("restir_pt_random_replay"));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir_pt_random_replay"),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(&self.pipelines.restir_pt_random_replay);
                    pass.set_bind_group(0, &self.scene_bg, &[]);
                    let replay_bg = if taps % 2 == 1 {
                        &self.targets.restir_pt_pair_bg_forward
                    } else {
                        &self.targets.restir_pt_pair_bg_reverse
                    };
                    pass.set_bind_group(1, replay_bg, &[0]);
                    pass.dispatch_workgroups_indirect(&self.targets._pt_replay_indirect_args, 0);
                }
                if is_enhanced && taps % 2 == 1 {
                    let label = "restir_pt_spatial_pair_copy";
                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass(label));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(&self.pipelines.restir_pt_spatial_pair_copy);
                    pass.set_bind_group(0, &self.scene_bg, &[]);
                    pass.set_bind_group(1, &self.targets.restir_pt_pair_bg_reverse, &[0]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                {
                    let ts = self.profiler.as_mut().and_then(|p| p.alloc_pass("restir_pt_spatial_shade"));
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("restir_pt_spatial_shade"),
                        timestamp_writes: ts.zip(self.profiler.as_ref()).map(|((b, e), p)| wgpu::ComputePassTimestampWrites {
                            query_set: &p.query_set,
                            beginning_of_pass_write_index: Some(b),
                            end_of_pass_write_index: Some(e),
                        }),
                    });
                    pass.set_pipeline(&self.pipelines.restir_pt_spatial_shade);
                    pass.set_bind_group(0, &self.scene_bg, &[]);
                    pass.set_bind_group(1, &self.targets.restir_pt_bg, &[0]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
            }
        }
    }

    /// Returns a view of the final tone-mapped `Rgba8Unorm` display texture.
    pub fn output_texture_view(&self) -> &wgpu::TextureView {
        &self.targets.display_view
    }

    /// Returns the final tone-mapped `Rgba8Unorm` display texture.
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.targets.display_tex
    }

    /// Reads back the current `Rgba8Unorm` output texture synchronously into CPU memory.
    pub fn readback_rgba8(&self) -> Result<(u32, u32, Vec<u8>), String> {
        let w = self.targets.width;
        let h = self.targets.height;
        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = (padded_bpr as u64) * (h as u64);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_staging"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.display_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed during readback: {e}"))?;
        rx.recv()
            .map_err(|e| format!("Failed to receive map_async callback: {e}"))?
            .map_err(|e| format!("Staging buffer map failed: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Failed to map staging buffer range: {e}"))?;
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for row in 0..h as usize {
            let src_off = row * padded_bpr as usize;
            let dst_off = row * unpadded_bpr as usize;
            pixels[dst_off..dst_off + unpadded_bpr as usize]
                .copy_from_slice(&mapped[src_off..src_off + unpadded_bpr as usize]);
        }
        drop(mapped);
        staging.unmap();

        Ok((w, h, pixels))
    }

    /// Reads back the current output image and saves it as a PNG file to `path`.
    pub fn readback_png(&self, path: &Path) -> Result<(), String> {
        let (w, h, rgba) = self.readback_rgba8()?;
        image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8)
            .map_err(|e| format!("Failed to save PNG to {}: {e}", path.display()))
    }

    /// Returns the name of the active GPU adapter.
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns current scene and accumulation statistics.
    pub fn stats(&self) -> RendererStats {
        self.stats
    }

    /// Returns the underlying `wgpu::Device`.
    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Returns the underlying `wgpu::Queue`.
    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Returns the current render target dimensions `(width, height)`.
    pub fn size(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }
}

fn pack_material(m: &DisneyMaterial) -> GpuMaterial {
    GpuMaterial {
        base_color_metallic: [m.base_color[0], m.base_color[1], m.base_color[2], m.metallic],
        rough_sub_spec_spectint: [m.roughness, m.subsurface, m.specular, m.specular_tint],
        aniso_sheen_sheentint_coat: [m.anisotropic, m.sheen, m.sheen_tint, m.clearcoat],
        coatrough_ior_trans_normscale: [
            m.clearcoat_roughness,
            m.ior,
            m.transmission,
            m.normal_scale,
        ],
        emission_strength: [m.emission[0], m.emission[1], m.emission[2], m.emission_strength],
        tex_indices: [
            m.base_color_tex.map(|t| t.0 as i32).unwrap_or(-1),
            m.normal_tex.map(|t| t.0 as i32).unwrap_or(-1),
            m.metallic_roughness_tex.map(|t| t.0 as i32).unwrap_or(-1),
            m.emissive_tex.map(|t| t.0 as i32).unwrap_or(-1),
        ],
    }
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    while index > 0 {
        f /= base as f32;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

fn create_rw_storage_buf(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(64),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_rgba32f_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn upload_atlas_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &TextureAtlas,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("atlas_tex"),
        size: wgpu::Extent3d {
            width: atlas.width,
            height: atlas.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &atlas.rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(atlas.width * 4),
            rows_per_image: Some(atlas.height),
        },
        wgpu::Extent3d {
            width: atlas.width,
            height: atlas.height,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn buf_entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

fn tex_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

#[allow(clippy::too_many_arguments)]
fn create_scene_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_uniforms: &wgpu::Buffer,
    vertices: &wgpu::Buffer,
    tri_indices: &wgpu::Buffer,
    blas_nodes: &wgpu::Buffer,
    tlas_nodes: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    emissive_tris: &wgpu::Buffer,
    tex_rects: &wgpu::Buffer,
    atlas_view: &wgpu::TextureView,
    atlas_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene_bg"),
        layout,
        entries: &[
            buf_entry(0, frame_uniforms),
            buf_entry(1, vertices),
            buf_entry(2, tri_indices),
            buf_entry(3, blas_nodes),
            buf_entry(4, tlas_nodes),
            buf_entry(5, instances),
            buf_entry(6, materials),
            buf_entry(7, lights),
            buf_entry(8, emissive_tris),
            buf_entry(9, tex_rects),
            tex_entry(10, atlas_view),
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::Sampler(atlas_sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_raster_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_uniforms: &wgpu::Buffer,
    vertices: &wgpu::Buffer,
    tri_indices: &wgpu::Buffer,
    instances: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    tex_rects: &wgpu::Buffer,
    atlas_view: &wgpu::TextureView,
    atlas_sampler: &wgpu::Sampler,
    selection: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raster_bg"),
        layout,
        entries: &[
            buf_entry(0, frame_uniforms),
            buf_entry(1, vertices),
            buf_entry(2, tri_indices),
            buf_entry(3, instances),
            buf_entry(4, materials),
            buf_entry(5, lights),
            buf_entry(6, tex_rects),
            tex_entry(7, atlas_view),
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(atlas_sampler),
            },
            buf_entry(9, selection),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{LightData, Transform};
    use scene::{create_cube, create_plane, create_uv_sphere};

    fn build_test_cornell_scene() -> SceneGraph {
        let mut scene = SceneGraph::new();
        let floor_mesh = scene.add_mesh(create_plane(10.0, 10.0, 2));
        let sphere_mesh = scene.add_mesh(create_uv_sphere(0.8, 24, 16));
        let cube_mesh = scene.add_mesh(create_cube(1.2));
        let lamp_mesh = scene.add_mesh(create_plane(1.5, 1.5, 1));

        let floor_mat = scene.add_material(DisneyMaterial {
            name: "Floor".into(),
            base_color: [0.75, 0.72, 0.68],
            roughness: 0.75,
            ..Default::default()
        });
        let glass_mat = scene.add_material(DisneyMaterial::crystal_glass());
        let gold_mat = scene.add_material(DisneyMaterial::gold());
        let lamp_mat = scene.add_material(DisneyMaterial::emissive_lantern([1.0, 0.9, 0.75], 12.0));

        let floor = scene.create_node("Floor", None);
        scene.get_mut(floor).unwrap().mesh_renderer = Some(scene::MeshRendererComp {
            mesh_id: floor_mesh,
            material_id: floor_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });

        let glass = scene.create_node("GlassSphere", None);
        {
            let n = scene.get_mut(glass).unwrap();
            n.local_transform = Transform::from_position(Vec3::new(-1.1, 0.85, 0.0));
            n.mesh_renderer = Some(scene::MeshRendererComp {
                mesh_id: sphere_mesh,
                material_id: glass_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }

        let gold = scene.create_node("GoldCube", None);
        {
            let n = scene.get_mut(gold).unwrap();
            n.local_transform = Transform::from_position(Vec3::new(1.1, 0.6, -0.3));
            n.mesh_renderer = Some(scene::MeshRendererComp {
                mesh_id: cube_mesh,
                material_id: gold_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }

        let lamp = scene.create_node("CeilingLamp", None);
        {
            let n = scene.get_mut(lamp).unwrap();
            n.local_transform = Transform::from_trs(
                Vec3::new(0.0, 3.8, 0.0),
                glam::Quat::from_rotation_x(std::f32::consts::PI),
                Vec3::ONE,
            );
            n.mesh_renderer = Some(scene::MeshRendererComp {
                mesh_id: lamp_mesh,
                material_id: lamp_mat,
                cast_shadows: false,
                dynamic_mesh: None,
            });
        }

        let point_light = scene.create_node("FillLight", None);
        {
            let n = scene.get_mut(point_light).unwrap();
            n.local_transform = Transform::from_position(Vec3::new(0.0, 3.0, 2.0));
            n.light = Some(LightData {
                kind: LightKind::Point,
                color: [1.0, 0.95, 0.9],
                intensity: 15.0,
                range: 20.0,
                ..Default::default()
            });
        }

        scene.propagate_transforms();
        scene.sync_prev_transforms();
        scene
    }

    #[test]
    fn shaders_compile_and_headless_gpu_smoke_all_integrators() {
        let mut renderer = PathTracerRenderer::new_headless(128, 128)
            .expect("Headless Vulkan/GPU adapter should initialize");
        assert!(!renderer.adapter_name().is_empty());

        let scene = build_test_cornell_scene();
        renderer.sync_scene(&scene, &[], true);
        let stats = renderer.stats();
        assert!(stats.triangles > 100);
        assert_eq!(stats.instances, 4);
        assert_eq!(stats.lights, 1);
        assert!(stats.emissive_tris >= 2);

        let camera = CameraState {
            position: Vec3::new(0.0, 1.8, 5.0),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            aspect: 1.0,
            near: 0.05,
            far: 200.0,
        };

        let mut mean_lumas = Vec::new();
        for mode in [
            IntegratorMode::PathTracingNEE,
            IntegratorMode::ReStirDI,
            IntegratorMode::ReStirPT,
            IntegratorMode::ReStirPTEnhanced,
            IntegratorMode::PurePathTracing,
        ] {
            renderer.reset_accumulation();
            let config = RenderConfig {
                integrator: mode,
                max_bounces: 4,
                spp_per_frame: 1,
                enable_denoiser: mode != IntegratorMode::PurePathTracing,
                denoise_iterations: 2,
                ..Default::default()
            };

            for _ in 0..4 {
                let mut encoder = renderer
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("test_frame"),
                    });
                renderer.render_frame(&mut encoder, &camera, &camera, &config);
                renderer.queue().submit(Some(encoder.finish()));
            }

            let (w, h, rgba) = renderer.readback_rgba8().expect("readback_rgba8");
            assert_eq!(w, 128);
            assert_eq!(h, 128);
            assert_eq!(rgba.len(), 128 * 128 * 4);

            let mut non_black = 0usize;
            let mut min_luma = 255u8;
            let mut max_luma = 0u8;
            let mut sum_luma = 0u64;
            for px in rgba.as_chunks::<4>().0 {
                let luma = ((px[0] as u32 + px[1] as u32 + px[2] as u32) / 3) as u8;
                if luma > 5 {
                    non_black += 1;
                }
                sum_luma += luma as u64;
                min_luma = min_luma.min(luma);
                max_luma = max_luma.max(luma);
                assert_eq!(px[3], 255);
            }

            let mean = sum_luma as f64 / (128.0 * 128.0);
            mean_lumas.push((mode, mean));
            assert!(
                non_black > (128 * 128) / 2,
                "{mode:?}: expected >50% non-black pixels, got {non_black}"
            );
            assert!(
                max_luma.saturating_sub(min_luma) > 25,
                "{mode:?}: expected varied pixel brightness, got range {min_luma}..{max_luma}"
            );
        }

        // Verify PathTracingNEE, ReSTIRDI, ReSTIRPT, and ReStirPTEnhanced agree in average brightness.
        let nee_mean = mean_lumas[0].1;
        let di_mean = mean_lumas[1].1;
        let pt_mean = mean_lumas[2].1;
        let pte_mean = mean_lumas[3].1;
        assert!(
            (di_mean - nee_mean).abs() / nee_mean.max(1.0) < 0.45,
            "ReSTIR-DI mean ({di_mean:.2}) diverged from PathTracingNEE ({nee_mean:.2})"
        );
        assert!(
            (pt_mean - nee_mean).abs() / nee_mean.max(1.0) < 0.45,
            "ReSTIR-PT mean ({pt_mean:.2}) diverged from PathTracingNEE ({nee_mean:.2})"
        );
        assert!(
            pte_mean >= nee_mean * 0.45 && pte_mean <= nee_mean * 2.2,
            "ReSTIR-PT Enhanced mean ({pte_mean:.2}) diverged from PathTracingNEE ({nee_mean:.2})"
        );

        // Also smoke-test ReSTIR-PT Enhanced with the REBLUR-inspired denoiser.
        renderer.reset_accumulation();
        let reblur_cfg = RenderConfig {
            integrator: IntegratorMode::ReStirPTEnhanced,
            max_bounces: 4,
            spp_per_frame: 1,
            enable_denoiser: true,
            denoiser_mode: DenoiserMode::Reblur,
            ..Default::default()
        };
        for _ in 0..4 {
            let mut encoder = renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("test_reblur_frame"),
                });
            renderer.render_frame(&mut encoder, &camera, &camera, &reblur_cfg);
            renderer.queue().submit(Some(encoder.finish()));
        }
        let (_, _, rgba_reblur) = renderer.readback_rgba8().expect("readback reblur");
        let sum_reblur: u64 = rgba_reblur
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| (px[0] as u64 + px[1] as u64 + px[2] as u64) / 3)
            .sum();
        let reblur_mean = sum_reblur as f64 / (128.0 * 128.0);
        assert!(
            reblur_mean >= nee_mean * 0.45 && reblur_mean <= nee_mean * 2.2,
            "ReSTIR-PT Enhanced + REBLUR mean ({reblur_mean:.2}) diverged from PathTracingNEE ({nee_mean:.2})"
        );
    }

    #[test]
    fn pairing_maps_are_strict_involutions() {
        const SIDE: i32 = 254;
        const PIXELS: usize = (SIDE * SIDE) as usize;
        let maps = pairing_maps();
        assert_eq!(maps.len(), 12 * PIXELS);
        for map_id in 0..12 {
            let base = map_id * PIXELS;
            for p in 0..PIXELS {
                let packed = maps[base + p];
                let dx = (packed as u16) as i16 as i32;
                let dy = ((packed >> 16) as u16) as i16 as i32;
                assert!(
                    dx.abs() < SIDE / 2 && dy.abs() < SIDE / 2,
                    "map {map_id} pixel {p} has antipodal offset ({dx}, {dy})"
                );
                let x = (p as i32) % SIDE;
                let y = (p as i32) / SIDE;
                let qx = (x + dx).rem_euclid(SIDE);
                let qy = (y + dy).rem_euclid(SIDE);
                let q = (qy * SIDE + qx) as usize;
                let q_packed = maps[base + q];
                let qdx = (q_packed as u16) as i16 as i32;
                let qdy = ((q_packed >> 16) as u16) as i16 as i32;
                assert_eq!(
                    (qdx, qdy),
                    (-dx, -dy),
                    "map {map_id} pixel {p} ({x},{y}) -> {q} ({qx},{qy}) broke involution: ({dx},{dy}) vs ({qdx},{qdy})"
                );
            }
        }
    }

    #[test]
    fn gpu_resize_refit_textures_tonemappers_and_png() {
        let mut renderer = PathTracerRenderer::new_headless(96, 96).expect("headless init");
        let mut scene = build_test_cornell_scene();

        // Attach procedural base_color + normal textures to floor material
        let checker_tex = scene.add_texture(engine_core::TextureData {
            name: "Checker".into(),
            width: 8,
            height: 8,
            rgba8: (0..64)
                .flat_map(|i| {
                    let c = if ((i / 8) + (i % 8)) % 2 == 0 { 220 } else { 80 };
                    [c, c, c, 255]
                })
                .collect(),
            srgb: true,
        });
        let flat_normal = scene.add_texture(engine_core::TextureData {
            name: "FlatNormal".into(),
            width: 4,
            height: 4,
            rgba8: [128, 128, 255, 255].repeat(16),
            srgb: false,
        });
        {
            let floor_mat = scene.get_material_mut(engine_core::MaterialId(0)).unwrap();
            floor_mat.base_color_tex = Some(checker_tex);
            floor_mat.normal_tex = Some(flat_normal);
        }

        renderer.sync_scene(&scene, &[], true);
        renderer.resize(64, 64);
        assert_eq!(renderer.size(), (64, 64));

        // Deform sphere vertices & test incremental dirty_meshes refit
        let sphere_id = engine_core::MeshId(1);
        for v in &mut scene.get_mesh_mut(sphere_id).unwrap().vertices {
            v.position[1] *= 1.15;
        }
        renderer.sync_scene(&scene, &[sphere_id], false);

        let camera = CameraState {
            position: Vec3::new(0.0, 1.8, 5.0),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            aspect: 1.0,
            near: 0.05,
            far: 200.0,
        };

        for tm in [ToneMapMode::AgX, ToneMapMode::AcesFilmic, ToneMapMode::Reinhard] {
            let cfg = RenderConfig {
                integrator: IntegratorMode::ReStirPT,
                tonemap: tm,
                enable_denoiser: false,
                progressive_accumulate: true,
                ..Default::default()
            };
            let mut enc = renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            renderer.render_frame(&mut enc, &camera, &camera, &cfg);
            renderer.queue().submit(Some(enc.finish()));
            let (w, h, data) = renderer.readback_rgba8().unwrap();
            assert_eq!((w, h), (64, 64));
            assert!(data.iter().any(|&b| b > 10));
        }

        let tmp_png = std::env::temp_dir().join(format!("pathgame_test_{}.png", std::process::id()));
        renderer.readback_png(&tmp_png).expect("readback_png");
        let meta = std::fs::metadata(&tmp_png).unwrap();
        assert!(meta.len() > 100);
        let _ = std::fs::remove_file(&tmp_png);
    }

    #[test]
    fn gpu_raster_mode_renders_varied_non_black_pixels() {
        let mut renderer = PathTracerRenderer::new_headless(128, 128).expect("headless init");
        let scene = build_test_cornell_scene();
        renderer.sync_scene(&scene, &[], true);
        let first_id = scene.roots().first().copied();
        renderer.set_selected_entity(first_id);

        let camera = CameraState {
            position: Vec3::new(0.0, 2.0, 5.5),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            aspect: 1.0,
            near: 0.05,
            far: 200.0,
        };
        let cfg = RenderConfig {
            viewport_mode: ViewportRenderMode::Raster,
            ..Default::default()
        };

        let mut enc = renderer
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        renderer.render_frame(&mut enc, &camera, &camera, &cfg);
        renderer.queue().submit(Some(enc.finish()));

        let (w, h, rgba) = renderer.readback_rgba8().expect("readback raster");
        assert_eq!((w, h), (128, 128));
        assert_eq!(renderer.stats().accum_frames, 0);

        let mut non_black = 0usize;
        let mut min_luma = 255u8;
        let mut max_luma = 0u8;
        for px in rgba.as_chunks::<4>().0 {
            let luma = ((px[0] as u32 + px[1] as u32 + px[2] as u32) / 3) as u8;
            if luma > 5 {
                non_black += 1;
            }
            min_luma = min_luma.min(luma);
            max_luma = max_luma.max(luma);
            assert_eq!(px[3], 255);
        }
        assert!(non_black > (128 * 128) / 2, "expected >50% non-black, got {non_black}");
        assert!(max_luma.saturating_sub(min_luma) > 25, "expected varied luma {min_luma}..{max_luma}");

        let tmp_png = std::env::temp_dir().join(format!("pathgame_raster_test_{}.png", std::process::id()));
        renderer.readback_png(&tmp_png).expect("readback_png raster");
        assert!(std::fs::metadata(&tmp_png).unwrap().len() > 100);
        let _ = std::fs::remove_file(&tmp_png);
    }

    #[test]
    fn gpu_optix_ai_denoiser_runs_or_falls_back_cleanly() {
        let mut renderer = PathTracerRenderer::new_headless(128, 128).expect("headless init");
        let scene = build_test_cornell_scene();
        renderer.sync_scene(&scene, &[], true);

        let camera = CameraState {
            position: Vec3::new(0.0, 2.0, 5.5),
            target: Vec3::new(0.0, 0.8, 0.0),
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            aspect: 1.0,
            near: 0.05,
            far: 200.0,
        };
        let cfg = RenderConfig {
            integrator: IntegratorMode::PurePathTracing,
            enable_denoiser: true,
            denoiser_mode: DenoiserMode::OptixAi,
            max_bounces: 4,
            spp_per_frame: 1,
            ..Default::default()
        };

        for _ in 0..3 {
            let mut enc = renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            renderer.render_frame(&mut enc, &camera, &camera, &cfg);
            renderer.queue().submit(Some(enc.finish()));
        }

        if PathTracerRenderer::is_optix_available() {
            assert!(
                renderer.is_optix_active(),
                "Expected OptiX AI Denoiser to be active when runtime is available"
            );
        }

        let (w, h, rgba) = renderer.readback_rgba8().expect("readback optix");
        assert_eq!((w, h), (128, 128));
        let mut non_black = 0usize;
        let mut min_luma = 255u8;
        let mut max_luma = 0u8;
        for px in rgba.as_chunks::<4>().0 {
            let luma = ((px[0] as u32 + px[1] as u32 + px[2] as u32) / 3) as u8;
            if luma > 5 {
                non_black += 1;
            }
            min_luma = min_luma.min(luma);
            max_luma = max_luma.max(luma);
            assert_eq!(px[3], 255);
        }
        assert!(non_black > (128 * 128) / 2, "expected >50% non-black, got {non_black}");
        assert!(
            max_luma.saturating_sub(min_luma) > 25,
            "expected varied luma {min_luma}..{max_luma}"
        );
    }
}
