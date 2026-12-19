//! 16-byte aligned GPU data structures shared with WGSL compute shaders.

use bytemuck::{Pod, Zeroable};

/// Compact 32-byte BVH2 node shared between BLAS and TLAS buffers.
///
/// In WGSL this is read as two `vec4<f32>` fields (`min_left`, `max_count`) with
/// `bitcast<u32>(.w)` so there is zero `vec3<f32>` alignment ambiguity.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub left_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

/// 48-byte packed vertex attribute layout (`pos_u`, `norm_v`, `tangent`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuVertex {
    pub pos_u: [f32; 4],
    pub norm_v: [f32; 4],
    pub tangent: [f32; 4],
}

/// 96-byte Disney Principled BSDF material parameters and atlas texture indices.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base_color_metallic: [f32; 4],
    pub rough_sub_spec_spectint: [f32; 4],
    pub aniso_sheen_sheentint_coat: [f32; 4],
    pub coatrough_ior_trans_normscale: [f32; 4],
    pub emission_strength: [f32; 4],
    pub tex_indices: [i32; 4],
}

impl Default for GpuMaterial {
    fn default() -> Self {
        Self {
            base_color_metallic: [0.8, 0.8, 0.8, 0.0],
            rough_sub_spec_spectint: [0.5, 0.0, 0.5, 0.0],
            aniso_sheen_sheentint_coat: [0.0, 0.0, 0.0, 0.0],
            coatrough_ior_trans_normscale: [0.03, 1.5, 0.0, 1.0],
            emission_strength: [0.0, 0.0, 0.0, 0.0],
            tex_indices: [-1, -1, -1, -1],
        }
    }
}

/// 288-byte mesh instance transform and BLAS/material metadata.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuInstance {
    pub local_to_world: [[f32; 4]; 4],
    pub world_to_local: [[f32; 4]; 4],
    pub normal_matrix: [[f32; 4]; 4],
    pub prev_local_to_world: [[f32; 4]; 4],
    /// `(blas_node_offset, tri_offset, material_id, entity_id_low)`
    pub meta: [u32; 4],
    /// `(entity_id_high, cast_shadows, is_emissive, _pad)`
    pub meta2: [u32; 4],
}

/// 64-byte analytic light source record.
///
/// `pos_kind.w` encodes kind: `0.0`=Point, `1.0`=Spot, `2.0`=AreaQuad, `3.0`=Directional.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuLight {
    pub pos_kind: [f32; 4],
    pub dir_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub extra: [f32; 4],
}

/// 64-byte emissive triangle entry with area, normalized CDF, and emitted radiance.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuEmissiveTri {
    pub v0_area: [f32; 4],
    pub v1_cdf: [f32; 4],
    pub v2_pad: [f32; 4],
    pub emission_pad: [f32; 4],
}

/// 16-byte atlas sub-rectangle `(u0, v0, du, dv)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuTexRect {
    pub uv_rect: [f32; 4],
}

/// 80-byte cached primary ray intersection record written by the G-buffer pass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PrimaryHit {
    pub world_pos_t: [f32; 4],
    pub geom_norm_u: [f32; 4],
    pub shad_norm_v: [f32; 4],
    pub tangent: [f32; 4],
    /// `(material_id, instance_id, tri_id, front_face)`
    pub meta: [u32; 4],
}

/// 64-byte ReSTIR Direct Illumination reservoir.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DIReservoir {
    /// `xyz` = sampled light world position (or unit direction if infinite), `w` = sample kind
    pub sample_pos_kind: [f32; 4],
    /// `xyz` = light normal / direction, `w` = source PDF (area or solid angle)
    pub sample_norm_pdf: [f32; 4],
    /// `(weight_sum, m_count, target_p, W)`
    pub weight_m_target: [f32; 4],
    /// `(light_or_tri_index, valid, seed, _pad)`
    pub meta: [u32; 4],
}

/// ReSTIR Path Tracing reservoir with selected sample and RCV predecessor.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PathReservoir {
    /// `xyz` = reconnection vertex position, `w` > 0 if valid RCV
    pub rc_pos_valid: [f32; 4],
    /// `xyz` = reconnection vertex normal, `w` = distance from RCV to predecessor
    pub rc_norm_dist: [f32; 4],
    /// `xyz` = suffix radiance gathered at RCV, `w` = `abs(dot(rc_norm, dir_to_primary))`
    pub rc_radiance_cos: [f32; 4],
    /// `xyz` = prefix radiance at primary hit, `w` = target_p
    pub prefix_rad_target: [f32; 4],
    /// `(weight_sum, m_count_f32, rc_roughness, W)`
    pub meta: [f32; 4],
    /// `(seed, forward footprint, inverse footprint, origin pixel + 1)`.
    /// The seed drives replay/duplication tracking; the encoded origin tracks
    /// the source surface through reciprocal spatial reuse (zero means unset).
    pub sample_identity: [u32; 4],
    /// Vector-valued resampling contribution sum used to reduce chroma noise.
    pub vector_weighted_sum: [f32; 4],
    /// Reconnection vertex depth.
    pub rc_depth: [u32; 4],
    /// Sampled outgoing direction at the RCV, used to recompute inverse footprints.
    pub rc_suffix_dir: [f32; 4],
    /// RCV shading normal.
    pub rc_shad_tangent: [f32; 4],
    /// RCV tangent.
    pub rc_tangent: [f32; 4],
    /// RCV material id, front-face bit, and packed UV coordinates.
    pub rc_material: [u32; 4],
}


/// Per-frame uniform buffer shared across all compute passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FrameUniforms {
    pub camera_pos: [f32; 4],
    pub camera_forward: [f32; 4],
    pub camera_right: [f32; 4],
    pub camera_up: [f32; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// `(width, height, frame_index, accum_index)`
    pub dims_frame: [u32; 4],
    /// `(max_bounces, spp, integrator_mode, restir_m_cap)`
    pub pt_params: [u32; 4],
    /// `(restir_temporal, restir_spatial, restir_spatial_taps, denoise_iter)`
    pub pt_flags: [u32; 4],
    /// `(restir_spatial_radius, firefly_clamp, exposure, tonemap_mode)`
    pub pt_floats: [f32; 4],
    /// `(sun_dir.xyz, sun_intensity)`
    pub sun_dir_elev: [f32; 4],
    /// `(sky_intensity, dof_aperture, dof_focus_dist, russian_roulette)`
    pub sky_dof: [f32; 4],
    /// `(num_instances, num_lights, num_emissive_tris, tlas_root_count)`
    pub counts: [u32; 4],
    /// `(jitter_x, jitter_y, enable_denoiser, progressive_accum)`
    pub jitter_flags: [f32; 4],
    /// `(history_valid, 0, 0, 0)`
    pub history_flags: [u32; 4],
}

/// 16-byte uniform buffer specifying the current À-Trous wavelet step size and pass index.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct AtrousParams {
    pub step_size: u32,
    pub iter_idx: u32,
    pub _pad: [u32; 2],
}

/// 16-byte uniform buffer identifying the selected entity for Editor Raster highlight.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RasterSelectionUniform {
    pub selected_entity_low: u32,
    pub selected_entity_high: u32,
    pub has_selection: u32,
    pub _pad: u32,
}

/// 16-byte uniform buffer specifying the active pairing map index for ReSTIR-PT Enhanced.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RestirPairParams {
    pub map_id: u32,
    pub _pad: [u32; 3],
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn gpu_structs_16_byte_aligned() {
        assert_eq!(size_of::<GpuBvhNode>(), 32);
        assert_eq!(size_of::<GpuBvhNode>() % 16, 0);

        assert_eq!(size_of::<GpuVertex>(), 48);
        assert_eq!(size_of::<GpuVertex>() % 16, 0);

        assert_eq!(size_of::<GpuMaterial>(), 96);
        assert_eq!(size_of::<GpuMaterial>() % 16, 0);

        assert_eq!(size_of::<GpuInstance>() % 16, 0);
        assert_eq!(size_of::<GpuLight>(), 64);
        assert_eq!(size_of::<GpuLight>() % 16, 0);

        assert_eq!(size_of::<GpuEmissiveTri>(), 64);
        assert_eq!(size_of::<GpuEmissiveTri>() % 16, 0);

        assert_eq!(size_of::<GpuTexRect>(), 16);
        assert_eq!(size_of::<GpuTexRect>() % 16, 0);

        assert_eq!(size_of::<PrimaryHit>() % 16, 0);
        assert_eq!(size_of::<DIReservoir>(), 64);
        assert_eq!(size_of::<DIReservoir>() % 16, 0);

        assert_eq!(size_of::<PathReservoir>(), 192);
        assert_eq!(size_of::<PathReservoir>() % 16, 0);

        assert_eq!(size_of::<FrameUniforms>() % 16, 0);
        assert_eq!(size_of::<AtrousParams>(), 16);
        assert_eq!(size_of::<AtrousParams>() % 16, 0);

        assert_eq!(size_of::<RasterSelectionUniform>(), 16);
        assert_eq!(size_of::<RasterSelectionUniform>() % 16, 0);

        assert_eq!(size_of::<RestirPairParams>(), 16);
        assert_eq!(size_of::<RestirPairParams>() % 16, 0);

        assert!(align_of::<FrameUniforms>() >= 4);
    }
}
