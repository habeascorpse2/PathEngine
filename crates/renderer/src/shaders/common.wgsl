// Shared GPU structures, bindings, math, PCG32 RNG, BVH2 traversal, and physical sky.

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const INV_PI: f32 = 0.31830988618;
const EPS: f32 = 1e-4;
const COS_SUN_ANGLE: f32 = 0.99992; // ~0.72 deg half-angle for crisp sun & clean speculars
const SUN_SOLID_ANGLE: f32 = 0.00050265; // 2 * PI * (1 - 0.99992)

struct FrameUniforms {
    camera_pos: vec4<f32>,
    camera_forward: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    dims_frame: vec4<u32>,   // width, height, frame_index, accum_index
    pt_params: vec4<u32>,    // max_bounces, spp, integrator_mode, restir_m_cap
    pt_flags: vec4<u32>,     // restir_temporal, restir_spatial, restir_spatial_taps, denoise_iter
    pt_floats: vec4<f32>,    // restir_spatial_radius, firefly_clamp, exposure, tonemap_mode
    sun_dir_elev: vec4<f32>, // sun_dir.xyz, sun_intensity
    sky_dof: vec4<f32>,      // sky_intensity, dof_aperture, dof_focus_dist, russian_roulette
    counts: vec4<u32>,       // num_instances, num_lights, num_emissive_tris, tlas_root_count
    jitter_flags: vec4<f32>, // jitter_x, jitter_y, enable_denoiser, progressive_accum
    history_flags: vec4<u32>,// history_valid, 0, 0, 0
};

struct GpuBvhNode {
    min_left: vec4<f32>,  // xyz = aabb_min, w = bitcast<u32>(left_first)
    max_count: vec4<f32>, // xyz = aabb_max, w = bitcast<u32>(tri_count)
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
    meta0: vec4<u32>,  // blas_node_offset, tri_offset, material_id, entity_id_low
    meta2: vec4<u32>, // entity_id_high, cast_shadows, is_emissive, _pad
};

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    extra: vec4<f32>,
};

struct GpuEmissiveTri {
    v0_area: vec4<f32>,
    v1_cdf: vec4<f32>,
    v2_pad: vec4<f32>,
    emission_pad: vec4<f32>,
};

struct GpuTexRect {
    uv_rect: vec4<f32>,
};

struct PrimaryHit {
    world_pos_t: vec4<f32>,
    geom_norm_u: vec4<f32>,
    shad_norm_v: vec4<f32>,
    tangent: vec4<f32>,
    meta0: vec4<u32>, // material_id, instance_id, tri_id, front_face
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> vertices: array<GpuVertex>;
@group(0) @binding(2) var<storage, read> tri_indices: array<u32>;
@group(0) @binding(3) var<storage, read> blas_data: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tlas_nodes: array<GpuBvhNode>;
@group(0) @binding(5) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(6) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(7) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(8) var<storage, read> emissive_tris: array<GpuEmissiveTri>;
@group(0) @binding(9) var<storage, read> tex_rects: array<GpuTexRect>;
@group(0) @binding(10) var atlas_tex: texture_2d<f32>;
@group(0) @binding(11) var atlas_sampler: sampler;

// -----------------------------------------------------------------------------
// Math, RNG & MIS Helpers
// -----------------------------------------------------------------------------

fn luminance(c: vec3<f32>) -> f32 {
    return max(0.0, dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return all(v > vec3<f32>(-1e25)) && all(v < vec3<f32>(1e25));
}

fn clamp_radiance(c: vec3<f32>, limit: f32) -> vec3<f32> {
    if (!is_finite_vec3(c)) {
        return vec3<f32>(0.0);
    }
    var r = max(c, vec3<f32>(0.0));
    if (limit > 0.0) {
        let m = max(r.x, max(r.y, r.z));
        if (m > limit) {
            r = r * (limit / m);
        }
    }
    return r;
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-12 && l2 < 1e24) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn pcg_next(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn pcg_seed(px: vec2<u32>, frame: u32, salt: u32) -> u32 {
    var s = px.x * 1973u + px.y * 9277u + frame * 26699u + salt * 374761393u + 1u;
    let _discard = pcg_next(&s);
    return s;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    return f32(pcg_next(state) >> 8u) * (1.0 / 16777216.0);
}

fn rand2(state: ptr<function, u32>) -> vec2<f32> {
    return vec2<f32>(rand01(state), rand01(state));
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let sign_z = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign_z + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + sign_z * n.x * n.x * a, sign_z * b, -sign_z * n.x);
    let bt = vec3<f32>(b, sign_z + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if (denom <= 1e-16) {
        return 0.0;
    }
    return a2 / denom;
}

// -----------------------------------------------------------------------------
// Two-level TLAS + BLAS BVH2 Traversal
// -----------------------------------------------------------------------------

fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    let sx = select(-1e-8, 1e-8, d.x >= 0.0);
    let sy = select(-1e-8, 1e-8, d.y >= 0.0);
    let sz = select(-1e-8, 1e-8, d.z >= 0.0);
    let dx = select(d.x, sx, abs(d.x) < 1e-8);
    let dy = select(d.y, sy, abs(d.y) < 1e-8);
    let dz = select(d.z, sz, abs(d.z) < 1e-8);
    return vec3<f32>(1.0 / dx, 1.0 / dy, 1.0 / dz);
}

fn ray_aabb(origin: vec3<f32>, inv_dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, max_t: f32) -> f32 {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let exit = min(min(tmax.x, tmax.y), min(tmax.z, max_t));
    return select(1e30, enter, enter <= exit);
}

fn ray_triangle_pre(origin: vec3<f32>, dir: vec3<f32>, v0: vec3<f32>, e1: vec3<f32>, e2: vec3<f32>, max_t: f32) -> vec3<f32> {
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    if (abs(det) < 1e-8) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u_bary = dot(tvec, pvec) * inv_det;
    if (u_bary < 0.0 || u_bary > 1.0) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let qvec = cross(tvec, e1);
    let v_bary = dot(dir, qvec) * inv_det;
    if (v_bary < 0.0 || (u_bary + v_bary) > 1.0) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let t = dot(e2, qvec) * inv_det;
    if (t > 1e-5 && t < max_t) {
        return vec3<f32>(t, u_bary, v_bary);
    }
    return vec3<f32>(-1.0, 0.0, 0.0);
}

struct HitInfo {
    t: f32,
    u_bary: f32,
    v_bary: f32,
    instance_id: u32,
    tri_id: u32,
    material_id: u32,
    world_pos: vec3<f32>,
    geom_normal: vec3<f32>,
    shad_normal: vec3<f32>,
    tangent: vec4<f32>,
    uv: vec2<f32>,
    front_face: u32,
};

fn sample_atlas(tex_idx: i32, uv: vec2<f32>) -> vec4<f32> {
    if (tex_idx < 0) {
        return vec4<f32>(1.0);
    }
    let rect = tex_rects[u32(tex_idx)].uv_rect;
    let wrapped = fract(uv);
    let atlas_uv = vec2<f32>(rect.x + wrapped.x * rect.z, rect.y + wrapped.y * rect.w);
    return textureSampleLevel(atlas_tex, atlas_sampler, atlas_uv, 0.0);
}

struct RawBvhHit {
    t: f32,
    u_bary: f32,
    v_bary: f32,
    inst_idx: u32,
    tri_id: u32,
};

fn trace_bvh_raw(
    origin: vec3<f32>,
    dir: vec3<f32>,
    max_t_in: f32,
    any_hit: bool,
    skip_cam_hidden: bool,
    out_hit: ptr<function, RawBvhHit>,
) -> bool {
    (*out_hit).t = -1.0;
    if (u.counts.w == 0u || u.counts.x == 0u || max_t_in <= 1e-4) {
        return false;
    }

    var best_t = max_t_in;
    var best_u = 0.0;
    var best_v = 0.0;
    var best_inst = 0u;
    var best_tri = 0u;
    var found = false;

    let inv_dir = safe_inv_dir(dir);
    var tlas_stack: array<u32, 16>;
    var tlas_sp = 0u;

    let root = tlas_nodes[0];
    if (ray_aabb(origin, inv_dir, root.min_left.xyz, root.max_count.xyz, best_t) < 1e29) {
        var t_cur = 0u;
        loop {
            let t_node = tlas_nodes[t_cur];
            let t_left = bitcast<u32>(t_node.min_left.w);
            let t_count = bitcast<u32>(t_node.max_count.w);

            if (t_count > 0u) {
                for (var ii = 0u; ii < t_count; ii = ii + 1u) {
                    let inst_idx = t_left + ii;
                    let inst_flags = instances[inst_idx].meta2.y;
                    if (any_hit && (inst_flags & 1u) == 0u) {
                        continue;
                    }
                    if (skip_cam_hidden && (inst_flags & 2u) == 0u) {
                        continue;
                    }
                    let w2l = instances[inst_idx].world_to_local;
                    let lo = (w2l * vec4<f32>(origin, 1.0)).xyz;
                    let ld = (w2l * vec4<f32>(dir, 0.0)).xyz;
                    let l_inv = safe_inv_dir(ld);

                    let meta0 = instances[inst_idx].meta0;
                    let blas_off = meta0.x * 2u;
                    let tri_off = meta0.y;
                    let btri_base = instances[inst_idx].meta2.w;

                    let br_min = blas_data[blas_off];
                    let br_max = blas_data[blas_off + 1u];
                    if (ray_aabb(lo, l_inv, br_min.xyz, br_max.xyz, best_t) < 1e29) {
                        var blas_stack: array<u32, 24>;
                        var blas_sp = 0u;
                        var b_cur = 0u;
                        loop {
                            let bn_min = blas_data[blas_off + b_cur * 2u];
                            let bn_max = blas_data[blas_off + b_cur * 2u + 1u];
                            let b_left = bitcast<u32>(bn_min.w);
                            let b_count = bitcast<u32>(bn_max.w);

                            if (b_count > 0u) {
                                for (var ti = 0u; ti < b_count; ti = ti + 1u) {
                                    let local_tri = b_left + ti;
                                    let tb = btri_base + local_tri * 3u;
                                    let v0 = blas_data[tb].xyz;
                                    let e1 = blas_data[tb + 1u].xyz;
                                    let e2 = blas_data[tb + 2u].xyz;
                                    let res = ray_triangle_pre(lo, ld, v0, e1, e2, best_t);
                                    if (res.x > 0.0) {
                                        if (any_hit) {
                                            return true;
                                        }
                                        best_t = res.x;
                                        best_u = res.y;
                                        best_v = res.z;
                                        best_inst = inst_idx;
                                        best_tri = tri_off + local_tri;
                                        found = true;
                                    }
                                }
                                if (blas_sp == 0u) { break; }
                                blas_sp = blas_sp - 1u;
                                b_cur = blas_stack[blas_sp];
                            } else {
                                let lc = b_left;
                                let rc = b_left + 1u;
                                let nl_min = blas_data[blas_off + lc * 2u];
                                let nl_max = blas_data[blas_off + lc * 2u + 1u];
                                let nr_min = blas_data[blas_off + rc * 2u];
                                let nr_max = blas_data[blas_off + rc * 2u + 1u];
                                let dl = ray_aabb(lo, l_inv, nl_min.xyz, nl_max.xyz, best_t);
                                let dr = ray_aabb(lo, l_inv, nr_min.xyz, nr_max.xyz, best_t);
                                let hit_l = dl < 1e29;
                                let hit_r = dr < 1e29;
                                if (hit_l && hit_r) {
                                    let c_near = select(rc, lc, dl < dr);
                                    let c_far = select(lc, rc, dl < dr);
                                    if (blas_sp < 24u) {
                                        blas_stack[blas_sp] = c_far;
                                        blas_sp = blas_sp + 1u;
                                    }
                                    b_cur = c_near;
                                } else if (hit_l) {
                                    b_cur = lc;
                                } else if (hit_r) {
                                    b_cur = rc;
                                } else {
                                    if (blas_sp == 0u) { break; }
                                    blas_sp = blas_sp - 1u;
                                    b_cur = blas_stack[blas_sp];
                                }
                            }
                        }
                    }
                }
                if (tlas_sp == 0u) { break; }
                tlas_sp = tlas_sp - 1u;
                t_cur = tlas_stack[tlas_sp];
            } else {
                let lc = t_left;
                let rc = t_left + 1u;
                let nl = tlas_nodes[lc];
                let nr = tlas_nodes[rc];
                let dl = ray_aabb(origin, inv_dir, nl.min_left.xyz, nl.max_count.xyz, best_t);
                let dr = ray_aabb(origin, inv_dir, nr.min_left.xyz, nr.max_count.xyz, best_t);
                let hit_l = dl < 1e29;
                let hit_r = dr < 1e29;
                if (hit_l && hit_r) {
                    let c_near = select(rc, lc, dl < dr);
                    let c_far = select(lc, rc, dl < dr);
                    if (tlas_sp < 16u) {
                        tlas_stack[tlas_sp] = c_far;
                        tlas_sp = tlas_sp + 1u;
                    }
                    t_cur = c_near;
                } else if (hit_l) {
                    t_cur = lc;
                } else if (hit_r) {
                    t_cur = rc;
                } else {
                    if (tlas_sp == 0u) { break; }
                    tlas_sp = tlas_sp - 1u;
                    t_cur = tlas_stack[tlas_sp];
                }
            }
        }
    }

    if (!found) {
        return false;
    }
    (*out_hit).t = best_t;
    (*out_hit).u_bary = best_u;
    (*out_hit).v_bary = best_v;
    (*out_hit).inst_idx = best_inst;
    (*out_hit).tri_id = best_tri;
    return true;
}

fn unpack_bvh_hit(raw: RawBvhHit, dir: vec3<f32>) -> HitInfo {
    var hit: HitInfo;
    let best_t = raw.t;
    let best_u = raw.u_bary;
    let best_v = raw.v_bary;
    let best_inst = raw.inst_idx;
    let best_tri = raw.tri_id;

    let l2w = instances[best_inst].local_to_world;
    let nmat = instances[best_inst].normal_matrix;
    let mat_id = instances[best_inst].meta0.z;
    let base = best_tri * 3u;
    let gv0 = vertices[tri_indices[base]];
    let gv1 = vertices[tri_indices[base + 1u]];
    let gv2 = vertices[tri_indices[base + 2u]];

    let w0 = 1.0 - best_u - best_v;
    let local_pos = gv0.pos_u.xyz * w0 + gv1.pos_u.xyz * best_u + gv2.pos_u.xyz * best_v;
    let local_face_n = cross(gv1.pos_u.xyz - gv0.pos_u.xyz, gv2.pos_u.xyz - gv0.pos_u.xyz);
    let local_shad_n = gv0.norm_v.xyz * w0 + gv1.norm_v.xyz * best_u + gv2.norm_v.xyz * best_v;
    let local_t = gv0.tangent.xyz * w0 + gv1.tangent.xyz * best_u + gv2.tangent.xyz * best_v;
    let uv = vec2<f32>(gv0.pos_u.w, gv0.norm_v.w) * w0
           + vec2<f32>(gv1.pos_u.w, gv1.norm_v.w) * best_u
           + vec2<f32>(gv2.pos_u.w, gv2.norm_v.w) * best_v;

    let world_pos = (l2w * vec4<f32>(local_pos, 1.0)).xyz;
    var geom_n = safe_normalize((nmat * vec4<f32>(local_face_n, 0.0)).xyz, vec3<f32>(0.0, 1.0, 0.0));
    var shad_n = safe_normalize((nmat * vec4<f32>(local_shad_n, 0.0)).xyz, geom_n);
    var world_t = safe_normalize((l2w * vec4<f32>(local_t, 0.0)).xyz, vec3<f32>(1.0, 0.0, 0.0));
    world_t = safe_normalize(world_t - shad_n * dot(shad_n, world_t), build_onb(shad_n)[0]);

    let front = select(0u, 1u, dot(dir, geom_n) < 0.0);
    let mat = materials[mat_id];
    if (mat.tex_indices.y >= 0) {
        let ts_n = sample_atlas(mat.tex_indices.y, uv).xyz * 2.0 - vec3<f32>(1.0);
        let n_scale = mat.coatrough_ior_trans_normscale.w;
        let ts_scaled = normalize(vec3<f32>(ts_n.x * n_scale, ts_n.y * n_scale, max(ts_n.z, 1e-4)));
        let hand = select(-1.0, 1.0, gv0.tangent.w >= 0.0);
        let world_b = cross(shad_n, world_t) * hand;
        shad_n = safe_normalize(world_t * ts_scaled.x + world_b * ts_scaled.y + shad_n * ts_scaled.z, shad_n);
    }

    if (dot(shad_n, geom_n) < 0.0) {
        shad_n = -shad_n;
    }

    hit.t = best_t;
    hit.u_bary = best_u;
    hit.v_bary = best_v;
    hit.instance_id = best_inst;
    hit.tri_id = best_tri;
    hit.material_id = mat_id;
    hit.world_pos = world_pos;
    hit.geom_normal = geom_n;
    hit.shad_normal = shad_n;
    hit.tangent = vec4<f32>(world_t, select(-1.0, 1.0, gv0.tangent.w >= 0.0));
    hit.uv = uv;
    hit.front_face = front;
    return hit;
}

fn trace_closest_ray(origin: vec3<f32>, dir: vec3<f32>, max_t_in: f32) -> HitInfo {
    var raw: RawBvhHit;
    if (!trace_bvh_raw(origin, dir, max_t_in, false, false, &raw)) {
        var miss: HitInfo;
        miss.t = -1.0;
        return miss;
    }
    return unpack_bvh_hit(raw, dir);
}

fn trace_primary_ray(origin: vec3<f32>, dir: vec3<f32>, max_t_in: f32) -> HitInfo {
    var raw: RawBvhHit;
    if (!trace_bvh_raw(origin, dir, max_t_in, false, true, &raw)) {
        var miss: HitInfo;
        miss.t = -1.0;
        return miss;
    }
    return unpack_bvh_hit(raw, dir);
}

// Returns true if occluded before max_t_in.
fn trace_shadow_ray(origin: vec3<f32>, dir: vec3<f32>, max_t_in: f32) -> bool {
    var raw: RawBvhHit;
    return trace_bvh_raw(origin, dir, max_t_in, true, false, &raw);
}

// -----------------------------------------------------------------------------
// Unpacked Material & Atmospheric Sky / Sun
// -----------------------------------------------------------------------------

struct UnpackedMaterial {
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
    subsurface: f32,
    specular: f32,
    specular_tint: f32,
    anisotropic: f32,
    sheen: f32,
    sheen_tint: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    ior: f32,
    transmission: f32,
    emission: vec3<f32>,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = cl / 12.92;
    let hi = pow((cl + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(lo, hi, cl > vec3<f32>(0.04045));
}

fn unpack_material(mat_id: u32, uv: vec2<f32>) -> UnpackedMaterial {
    let m = materials[mat_id];
    var out: UnpackedMaterial;

    var base_col = m.base_color_metallic.xyz;
    if (m.tex_indices.x >= 0) {
        base_col = base_col * srgb_to_linear(sample_atlas(m.tex_indices.x, uv).xyz);
    }

    var metallic = m.base_color_metallic.w;
    var roughness = m.rough_sub_spec_spectint.x;
    if (m.tex_indices.z >= 0) {
        let mr = sample_atlas(m.tex_indices.z, uv);
        roughness = roughness * mr.y;
        metallic = metallic * mr.z;
    }

    var emission = m.emission_strength.xyz * m.emission_strength.w;
    if (m.tex_indices.w >= 0) {
        emission = emission * srgb_to_linear(sample_atlas(m.tex_indices.w, uv).xyz);
    }

    out.base_color = clamp(base_col, vec3<f32>(0.0), vec3<f32>(1.0));
    out.metallic = clamp(metallic, 0.0, 1.0);
    out.roughness = clamp(roughness, 0.02, 1.0);
    out.subsurface = clamp(m.rough_sub_spec_spectint.y, 0.0, 1.0);
    out.specular = clamp(m.rough_sub_spec_spectint.z, 0.0, 1.0);
    out.specular_tint = clamp(m.rough_sub_spec_spectint.w, 0.0, 1.0);
    out.anisotropic = clamp(m.aniso_sheen_sheentint_coat.x, 0.0, 1.0);
    out.sheen = clamp(m.aniso_sheen_sheentint_coat.y, 0.0, 1.0);
    out.sheen_tint = clamp(m.aniso_sheen_sheentint_coat.z, 0.0, 1.0);
    out.clearcoat = clamp(m.aniso_sheen_sheentint_coat.w, 0.0, 1.0);
    out.clearcoat_roughness = clamp(m.coatrough_ior_trans_normscale.x, 0.005, 1.0);
    out.ior = max(m.coatrough_ior_trans_normscale.y, 1.01);
    out.transmission = clamp(m.coatrough_ior_trans_normscale.z, 0.0, 1.0);
    out.emission = max(emission, vec3<f32>(0.0));
    return out;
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

    // Mie forward scattering halo
    let mie = (pow(cos_sun, 8.0) * 0.18 + pow(cos_sun, 64.0) * 0.45) * day_factor;
    sky = sky + sun_color_from_dir(sun_dir) * mie;

    // Ground bounce below horizon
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
