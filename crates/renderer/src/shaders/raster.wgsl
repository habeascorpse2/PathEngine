// Fast hardware rasterization shader for responsive Studio editing.

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const COS_SUN_ANGLE: f32 = 0.99992;
const SUN_SOLID_ANGLE: f32 = 0.00050265;

struct FrameUniforms {
    camera_pos: vec4<f32>,
    camera_forward: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    dims_frame: vec4<u32>,
    pt_params: vec4<u32>,
    pt_flags: vec4<u32>,
    pt_floats: vec4<f32>,
    sun_dir_elev: vec4<f32>,
    sky_dof: vec4<f32>,
    counts: vec4<u32>,
    jitter_flags: vec4<f32>,
    history_flags: vec4<u32>,
};

struct RasterSelectionUniform {
    selected_entity_low: u32,
    selected_entity_high: u32,
    has_selection: u32,
    _pad: u32,
};

struct GpuVertex {
    pos_u: vec4<f32>,
    norm_v: vec4<f32>,
    tangent: vec4<f32>,
};

struct GpuMaterial {
    base_color_metallic: vec4<f32>,
    rough_sub_spec_spectint: vec4<f32>,
    aniso_sheen_sheentint_coat: vec4<f32>,
    coatrough_ior_trans_normscale: vec4<f32>,
    emission_strength: vec4<f32>,
    tex_indices: vec4<i32>,
};

struct GpuInstance {
    local_to_world: mat4x4<f32>,
    world_to_local: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    prev_local_to_world: mat4x4<f32>,
    meta0: vec4<u32>,
    meta2: vec4<u32>,
};

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    extra: vec4<f32>,
};

struct GpuTexRect {
    uv_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> vertices: array<GpuVertex>;
@group(0) @binding(2) var<storage, read> tri_indices: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(5) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(6) var<storage, read> tex_rects: array<GpuTexRect>;
@group(0) @binding(7) var atlas_tex: texture_2d<f32>;
@group(0) @binding(8) var atlas_sampler: sampler;
@group(0) @binding(9) var<uniform> selection: RasterSelectionUniform;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-12) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn sample_atlas(tex_idx: i32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_idx < 0) {
        return vec4<f32>(1.0);
    }
    let rect = tex_rects[u32(tex_idx)].uv_rect;
    let wrapped = fract(uv);
    let atlas_uv = vec2<f32>(rect.x + wrapped.x * rect.z, rect.y + wrapped.y * rect.w);
    return textureSampleLevel(atlas_tex, atlas_sampler, atlas_uv, 0.0);
}

fn sun_color_from_dir(sun_dir: vec3<f32>) -> vec3<f32> {
    let elev = clamp(sun_dir.y, 0.0, 1.0);
    let warm = vec3<f32>(1.0, 0.56, 0.28);
    let noon = vec3<f32>(1.0, 0.96, 0.90);
    return mix(warm, noon, smoothstep(0.0, 0.45, elev));
}

fn eval_sky(dir: vec3<f32>, include_sun_disc: bool) -> vec3<f32> {
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    let sky_intensity = max(u.sky_dof.x, 0.0);

    let y = clamp(dir.y, -1.0, 1.0);
    let sun_elev = clamp(sun_dir.y, -0.2, 1.0);
    let day_factor = smoothstep(-0.1, 0.25, sun_elev);

    let zenith = mix(vec3<f32>(0.02, 0.03, 0.07), vec3<f32>(0.06, 0.22, 0.64), day_factor);
    let horizon_cool = mix(vec3<f32>(0.08, 0.09, 0.14), vec3<f32>(0.42, 0.62, 0.86), day_factor);
    let sunset_glow = vec3<f32>(0.95, 0.48, 0.22) * smoothstep(0.35, -0.05, sun_elev) * day_factor;

    let cos_sun = max(dot(dir, sun_dir), 0.0);
    let h_t = pow(1.0 - max(y, 0.0), 4.0);
    var sky = mix(zenith, horizon_cool + sunset_glow * pow(cos_sun, 2.0), h_t);

    let mie = (pow(cos_sun, 8.0) * 0.18 + pow(cos_sun, 64.0) * 0.45) * day_factor;
    sky = sky + sun_color_from_dir(sun_dir) * mie;

    if (y < 0.0) {
        let ground = mix(vec3<f32>(0.04, 0.04, 0.05), vec3<f32>(0.22, 0.19, 0.16), day_factor);
        sky = mix(horizon_cool, ground, smoothstep(0.0, -0.25, y));
    }

    sky = sky * sky_intensity;

    if (include_sun_disc && sun_intensity > 0.0 && dot(dir, sun_dir) >= COS_SUN_ANGLE) {
        let sun_radiance = sun_color_from_dir(sun_dir) * (sun_intensity / SUN_SOLID_ANGLE);
        sky = sky + sun_radiance;
    }

    return max(sky, vec3<f32>(0.0));
}

fn agx_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn tonemap_agx(col: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297)
    );
    let outset = mat3x3<f32>(
        vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
        vec3<f32>(-0.09902974, -0.09896118,  1.15107368)
    );
    var v = inset * max(col, vec3<f32>(1e-10));
    v = clamp((log2(v) + vec3<f32>(12.47393)) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    v = agx_contrast_approx(v);
    v = clamp(outset * v, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(v, vec3<f32>(2.2));
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_reinhard(x: vec3<f32>) -> vec3<f32> {
    return clamp(x / (vec3<f32>(1.0) + x), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = cl * 12.92;
    let hi = 1.055 * pow(cl, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(lo, hi, cl > vec3<f32>(0.0031308));
}

fn encode_display_color(hdr_in: vec3<f32>, clip_xy: vec2<f32>) -> vec4<f32> {
    let ok = all(hdr_in > vec3<f32>(-1e25)) && all(hdr_in < vec3<f32>(1e25));
    var hdr = select(vec3<f32>(0.0), max(hdr_in, vec3<f32>(0.0)), ok);
    let exposure = max(u.pt_floats.z, 0.0);
    hdr = hdr * exposure;

    let w = max(f32(u.dims_frame.x), 1.0);
    let h = max(f32(u.dims_frame.y), 1.0);
    let uv = clip_xy / vec2<f32>(w, h);
    let centered = uv - vec2<f32>(0.5);
    let vignette = 1.0 - 0.12 * dot(centered, centered);
    hdr = hdr * vignette;

    let mode = u32(u.pt_floats.w + 0.5);
    var ldr: vec3<f32>;
    if (mode == 0u) {
        ldr = tonemap_agx(hdr);
    } else if (mode == 1u) {
        ldr = tonemap_aces(hdr);
    } else {
        ldr = tonemap_reinhard(hdr);
    }
    return vec4<f32>(linear_to_srgb(ldr), 1.0);
}

// -----------------------------------------------------------------------------
// Sky Pass
// -----------------------------------------------------------------------------

struct SkyVsOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) v_idx: u32) -> SkyVsOut {
    var pos = vec2<f32>(-1.0, -1.0);
    if (v_idx == 1u) {
        pos = vec2<f32>(3.0, -1.0);
    } else if (v_idx == 2u) {
        pos = vec2<f32>(-1.0, 3.0);
    }
    var out: SkyVsOut;
    out.clip_pos = vec4<f32>(pos, 1.0, 1.0);
    return out;
}

@fragment
fn fs_sky(in: SkyVsOut) -> @location(0) vec4<f32> {
    let w = max(f32(u.dims_frame.x), 1.0);
    let h = max(f32(u.dims_frame.y), 1.0);
    let ndc_x = (in.clip_pos.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.clip_pos.y / h) * 2.0;

    let near_clip = u.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let far_clip = u.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    let near_w = near_clip.xyz / max(abs(near_clip.w), 1e-6);
    let far_w = far_clip.xyz / max(abs(far_clip.w), 1e-6);
    let dir = safe_normalize(far_w - near_w, u.camera_forward.xyz);

    let sky = eval_sky(dir, true);
    return encode_display_color(sky, in.clip_pos.xy);
}

// -----------------------------------------------------------------------------
// Scene Mesh Raster Pass
// -----------------------------------------------------------------------------

struct MeshVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_norm: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) inst_idx: u32,
};

@vertex
fn vs_mesh(
    @builtin(vertex_index) v_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> MeshVsOut {
    let inst = instances[inst_idx];
    let tri_off = inst.meta0.y;
    let vert_index = tri_indices[tri_off * 3u + v_idx];
    let v = vertices[vert_index];

    let world_p = (inst.local_to_world * vec4<f32>(v.pos_u.xyz, 1.0)).xyz;
    let world_n = safe_normalize((inst.normal_matrix * vec4<f32>(v.norm_v.xyz, 0.0)).xyz, vec3<f32>(0.0, 1.0, 0.0));
    let world_t = safe_normalize((inst.local_to_world * vec4<f32>(v.tangent.xyz, 0.0)).xyz, vec3<f32>(1.0, 0.0, 0.0));

    var out: MeshVsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_p, 1.0);
    out.world_pos = world_p;
    out.world_norm = world_n;
    out.world_tangent = vec4<f32>(world_t, v.tangent.w);
    out.uv = vec2<f32>(v.pos_u.w, v.norm_v.w);
    out.inst_idx = inst_idx;
    return out;
}

fn ggx_direct_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
    specular: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    transmission: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = safe_normalize(v + l, n);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let alpha = max(roughness * roughness, 0.002);
    let a2 = alpha * alpha;
    let d_denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let d = a2 / max(PI * d_denom * d_denom, 1e-6);

    let k = ((roughness + 1.0) * (roughness + 1.0)) * 0.125;
    let g_v = n_dot_v / (n_dot_v * (1.0 - k) + k);
    let g_l = n_dot_l / (n_dot_l * (1.0 - k) + k);
    let g = g_v * g_l;

    let f0 = mix(vec3<f32>(0.08 * specular), base_color, metallic);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - v_dot_h, 0.0, 1.0), 5.0);

    let spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = (1.0 - metallic) * (1.0 - transmission) * (1.0 - max(f.x, max(f.y, f.z)));
    let diff = kd * base_color * INV_PI;

    var coat = 0.0;
    if (clearcoat > 0.0) {
        let ca = max(clearcoat_roughness * clearcoat_roughness, 0.004);
        let ca2 = ca * ca;
        let cd_denom = n_dot_h * n_dot_h * (ca2 - 1.0) + 1.0;
        let cd = ca2 / max(PI * cd_denom * cd_denom, 1e-6);
        let cf = 0.04 + 0.96 * pow(clamp(1.0 - v_dot_h, 0.0, 1.0), 5.0);
        coat = 0.25 * clearcoat * cd * cf * 0.25;
    }

    return (diff + spec + vec3<f32>(coat)) * n_dot_l;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = cl / 12.92;
    let hi = pow((cl + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(lo, hi, cl > vec3<f32>(0.04045));
}

struct RasterShadeOut {
    color: vec4<f32>,
    transmission: f32,
    roughness: f32,
    fresnel_nv: f32,
};

fn shade_raster_mesh(in: MeshVsOut, front_facing: bool) -> RasterShadeOut {
    let inst = instances[in.inst_idx];
    let m = materials[inst.meta0.z];

    var base_col = m.base_color_metallic.xyz;
    if (m.tex_indices.x >= 0) {
        base_col = base_col * srgb_to_linear(sample_atlas(m.tex_indices.x, in.uv).xyz);
    }
    base_col = clamp(base_col, vec3<f32>(0.0), vec3<f32>(1.0));

    var metallic = m.base_color_metallic.w;
    var roughness = m.rough_sub_spec_spectint.x;
    if (m.tex_indices.z >= 0) {
        let mr = sample_atlas(m.tex_indices.z, in.uv);
        roughness = roughness * mr.y;
        metallic = metallic * mr.z;
    }
    metallic = clamp(metallic, 0.0, 1.0);
    roughness = clamp(roughness, 0.04, 1.0);

    let specular = clamp(m.rough_sub_spec_spectint.z, 0.0, 1.0);
    let sheen = clamp(m.aniso_sheen_sheentint_coat.y, 0.0, 1.0);
    let clearcoat = clamp(m.aniso_sheen_sheentint_coat.w, 0.0, 1.0);
    let clearcoat_rough = clamp(m.coatrough_ior_trans_normscale.x, 0.02, 1.0);
    let transmission = clamp(m.coatrough_ior_trans_normscale.z, 0.0, 1.0);
    let normal_scale = m.coatrough_ior_trans_normscale.w;

    var emission = m.emission_strength.xyz * m.emission_strength.w;
    if (m.tex_indices.w >= 0) {
        emission = emission * srgb_to_linear(sample_atlas(m.tex_indices.w, in.uv).xyz);
    }
    emission = max(emission, vec3<f32>(0.0));

    var n = safe_normalize(in.world_norm, vec3<f32>(0.0, 1.0, 0.0));
    if (!front_facing) {
        n = -n;
    }
    if (m.tex_indices.y >= 0) {
        let t = safe_normalize(in.world_tangent.xyz - n * dot(in.world_tangent.xyz, n), vec3<f32>(1.0, 0.0, 0.0));
        let b = cross(n, t) * select(-1.0, 1.0, in.world_tangent.w >= 0.0);
        let nm = sample_atlas(m.tex_indices.y, in.uv).xyz * 2.0 - vec3<f32>(1.0);
        let mapped = t * (nm.x * normal_scale) + b * (nm.y * normal_scale) + n * nm.z;
        n = safe_normalize(mapped, n);
    }

    let v = safe_normalize(u.camera_pos.xyz - in.world_pos, vec3<f32>(0.0, 0.0, 1.0));
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_rad = sun_color_from_dir(sun_dir) * max(u.sun_dir_elev.w, 0.0) * 0.45;

    // 1. Directional Sun
    var color = ggx_direct_brdf(
        n, v, sun_dir,
        base_col, metallic, roughness, specular, clearcoat, clearcoat_rough, transmission,
    ) * sun_rad;

    // 2. Analytic scene lights (up to 16 for responsive editor preview)
    let light_count = min(u.counts.y, 16u);
    for (var li = 0u; li < light_count; li = li + 1u) {
        let lt = lights[li];
        let kind = u32(lt.pos_kind.w + 0.5);
        let l_col = lt.color_intensity.xyz * max(lt.color_intensity.w, 0.0);
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var atten = 0.0;

        if (kind == 3u) {
            l_dir = safe_normalize(-lt.dir_range.xyz, vec3<f32>(0.0, 1.0, 0.0));
            atten = 1.0;
        } else {
            let to_l = lt.pos_kind.xyz - in.world_pos;
            let dist2 = max(dot(to_l, to_l), 0.04);
            let dist = sqrt(dist2);
            l_dir = to_l / dist;
            let range = max(lt.dir_range.w, 1.0);
            let falloff = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
            atten = (falloff * falloff) / (1.0 + dist2);

            if (kind == 1u) {
                let spot_cos = dot(-l_dir, safe_normalize(lt.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0)));
                atten = atten * smoothstep(lt.extra.y, lt.extra.x, spot_cos);
            } else if (kind == 2u) {
                let area_cos = max(dot(-l_dir, safe_normalize(lt.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0))), 0.15);
                atten = atten * area_cos * 0.35;
            }
        }

        if (atten > 1e-4) {
            color = color + ggx_direct_brdf(
                n, v, l_dir,
                base_col, metallic, roughness, specular, clearcoat, clearcoat_rough, transmission,
            ) * l_col * atten;
        }
    }

    // 3. Hemisphere Sky IBL + Fresnel reflection & glass preview
    let refl_dir = reflect(-v, n);
    let sky_diffuse = eval_sky(n, false);
    let sky_spec = eval_sky(refl_dir, true);
    let n_dot_v = max(dot(n, v), 0.0);
    let fresnel_nv = 0.04 + 0.96 * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 5.0);

    let env_kd = (1.0 - metallic) * (1.0 - transmission);
    color = color + env_kd * base_col * sky_diffuse * 0.62;

    let env_f0 = mix(vec3<f32>(0.08 * specular), base_col, metallic);
    let env_f = env_f0 + (vec3<f32>(1.0) - env_f0) * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 5.0);
    let rough_att = (1.0 - roughness * 0.82);
    color = color + sky_spec * env_f * rough_att * 0.72;

    if (clearcoat > 0.0) {
        let coat_att = 1.0 - clearcoat_rough * 0.75;
        color = color + sky_spec * (0.25 * clearcoat * fresnel_nv * coat_att);
    }

    if (sheen > 0.0) {
        let sheen_f = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.0);
        color = color + base_col * sheen * sheen_f * sky_diffuse * 0.35;
    }

    if (transmission > 0.01) {
        let refract_sky = eval_sky(-v, false);
        color = color + (1.0 - metallic) * transmission * base_col * refract_sky * (1.0 - fresnel_nv) * 0.85;
    }

    color = color + emission;

    // 4. Selected entity subtle cyan rim highlight in Editor
    if (selection.has_selection != 0u
        && inst.meta0.w == selection.selected_entity_low
        && inst.meta2.x == selection.selected_entity_high)
    {
        let rim = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 2.4);
        color = color + vec3<f32>(0.18, 0.86, 1.0) * (0.12 + 0.88 * rim);
    }

    return RasterShadeOut(encode_display_color(color, in.clip_pos.xy), transmission, roughness, fresnel_nv);
}

@fragment
fn fs_mesh(in: MeshVsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    return shade_raster_mesh(in, front_facing).color;
}

@fragment
fn fs_mesh_transparent(in: MeshVsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let s = shade_raster_mesh(in, front_facing);
    let glass_alpha = clamp(0.16 + s.fresnel_nv * 0.68 + s.roughness * 0.24, 0.16, 0.90);
    let alpha = mix(1.0, glass_alpha, clamp(s.transmission, 0.0, 1.0));
    return vec4<f32>(s.color.rgb, alpha);
}
