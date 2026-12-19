// ReSTIR Path Tracing (Lin et al., SIGGRAPH 2022) with Reconnection Shift Mapping.

struct PathReservoir {
    rc_pos_valid: vec4<f32>,     // xyz = reconnection vertex pos, w > 0 if valid RCV
    rc_norm_dist: vec4<f32>,     // xyz = reconnection vertex normal, w = dist to predecessor
    rc_radiance_cos: vec4<f32>,  // xyz = incoming radiance at RCV, w = abs(dot(rc_norm, -wi))
    prefix_rad_target: vec4<f32>,// xyz = prefix radiance at primary, w = target_p
    meta0: vec4<f32>,             // weight_sum, m_count_f32, rc_roughness, W
    sample_identity: vec4<u32>,   // identity of the selected initial candidate
    vector_weighted_sum: vec4<f32>, // RGB sum of vector-valued resampling weights
    rc_depth: vec4<u32>, // x = reconnection vertex depth
    rc_suffix_dir: vec4<f32>, // sampled outgoing direction from the RCV into its suffix
    rc_shad_tangent: vec4<f32>, // RCV shading normal
    rc_tangent: vec4<f32>, // RCV tangent
    rc_material: vec4<u32>, // material id, front face, packed UV
};

@group(1) @binding(0) var<storage, read> primary_hits: array<PrimaryHit>;
@group(1) @binding(1) var<storage, read_write> pt_curr: array<PathReservoir>;
@group(1) @binding(2) var<storage, read_write> pt_prev: array<PathReservoir>;
@group(1) @binding(3) var gb_pos_depth: texture_2d<f32>;
@group(1) @binding(4) var gb_norm_rough: texture_2d<f32>;
@group(1) @binding(5) var gb_albedo_metal: texture_2d<f32>;
@group(1) @binding(6) var gb_motion_inst: texture_2d<f32>;
@group(1) @binding(7) var raw_radiance: texture_storage_2d<rgba32float, write>;
@group(1) @binding(8) var prev_gb_pos_depth: texture_2d<f32>;
@group(1) @binding(9) var prev_gb_norm_rough: texture_2d<f32>;
@group(1) @binding(10) var<storage, read_write> enhanced_data: array<u32>;
struct RestirPairParams {
    map_id: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};
@group(1) @binding(11) var<uniform> pair_params: RestirPairParams;
struct ReplayQueue {
    active_count: atomic<u32>,
    dispatch_x: u32,
    dispatch_y: u32,
    dispatch_z: u32,
    replay_data: array<u32>, // pixel index, seed, source M, source W
};
@group(1) @binding(12) var<storage, read_write> replay_queue: ReplayQueue;

fn pt_surface_similar_pre(pd0: vec4<f32>, nr0: vec4<f32>, qx: vec2<i32>) -> bool {
    let pd1 = textureLoad(gb_pos_depth, qx, 0);
    if (pd0.w < 0.0 || pd1.w < 0.0) {
        return false;
    }
    if (abs(pd0.w - pd1.w) / max(pd0.w, 1e-4) > 0.10) {
        return false;
    }
    let nr1 = textureLoad(gb_norm_rough, qx, 0);
    if (dot(nr0.xyz, nr1.xyz) < 0.90) {
        return false;
    }
    if (abs(nr0.w - nr1.w) > 0.25) {
        return false;
    }
    return true;
}

fn pt_surface_similar(px: vec2<i32>, qx: vec2<i32>) -> bool {
    let pd0 = textureLoad(gb_pos_depth, px, 0);
    let nr0 = textureLoad(gb_norm_rough, px, 0);
    return pt_surface_similar_pre(pd0, nr0, qx);
}

fn pt_surface_similar_temporal(px: vec2<i32>, qx: vec2<i32>) -> bool {
    let pd0 = textureLoad(gb_pos_depth, px, 0);
    let pd1 = textureLoad(prev_gb_pos_depth, qx, 0);
    if (pd0.w < 0.0 || pd1.w < 0.0) {
        return false;
    }
    if (abs(pd0.w - pd1.w) / max(pd0.w, 1e-4) > 0.10) {
        return false;
    }
    let nr0 = textureLoad(gb_norm_rough, px, 0);
    let nr1 = textureLoad(prev_gb_norm_rough, qx, 0);
    if (dot(nr0.xyz, nr1.xyz) < 0.90) {
        return false;
    }
    if (abs(nr0.w - nr1.w) > 0.25) {
        return false;
    }
    return true;
}

fn pt_is_delta_primary(mat: UnpackedMaterial) -> bool {
    return mat.transmission > 0.5 || (mat.roughness < 0.06 && (mat.metallic > 0.8 || mat.clearcoat > 0.5));
}

fn pt_primary_ray_footprint(primary_pos: vec3<f32>, primary_normal: vec3<f32>) -> f32 {
    let to_camera = u.camera_pos.xyz - primary_pos;
    let dist2 = max(dot(to_camera, to_camera), 1e-12);
    let n_dot_omega = max(abs(dot(primary_normal, safe_normalize(to_camera, primary_normal))), 1e-6);
    return dist2 / max(n_dot_omega / (4.0 * PI), 1e-6);
}

fn pt_primary_nee_rng(seed: u32) -> u32 {
    var rng = seed ^ 0x8da6b343u;
    let _scramble = pcg_next(&rng);
    return rng;
}

struct PtReplayPrefix {
    parent: PrimaryHit,
    wo: vec3<f32>,
    fcos_prefix: vec3<f32>,
    pdf_prefix: f32,
    valid: bool,
};

fn pt_primary_hit_from_info(hit: HitInfo) -> PrimaryHit {
    var out: PrimaryHit;
    out.world_pos_t = vec4<f32>(hit.world_pos, hit.t);
    out.geom_norm_u = vec4<f32>(hit.geom_normal, hit.uv.x);
    out.shad_norm_v = vec4<f32>(hit.shad_normal, hit.uv.y);
    out.tangent = hit.tangent;
    out.meta0 = vec4<u32>(hit.material_id, hit.instance_id, hit.tri_id, hit.front_face);
    return out;
}

// Replays the sampled prefix to the surface immediately before its selected
// reconnection vertex. Roulette is intentionally deferred until after RCV so
// this prefix exactly matches the initial candidate stream.
fn pt_replay_prefix(ph: PrimaryHit, seed: u32, rcv_depth: u32) -> PtReplayPrefix {
    if (rcv_depth == 0u || ph.world_pos_t.w < 0.0) {
        return PtReplayPrefix(ph, vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
    }
    if (rcv_depth == 1u) {
        let wo = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
        return PtReplayPrefix(ph, wo, vec3<f32>(1.0), 1.0, true);
    }

    var parent = ph;
    var pos = ph.world_pos_t.xyz;
    var geom_n = ph.geom_norm_u.xyz;
    var shad_n = ph.shad_norm_v.xyz;
    var tangent = ph.tangent.xyz;
    var mat = unpack_material(ph.meta0.x, vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w));
    var front_face = ph.meta0.w != 0u;
    var wo = safe_normalize(u.camera_pos.xyz - pos, vec3<f32>(0.0, 0.0, 1.0));
    var fcos_prefix = vec3<f32>(1.0);
    var pdf_prefix = 1.0;
    var rng = seed;
    for (var b = 0u; b < rcv_depth - 1u; b = b + 1u) {
        if (b > 0u && mat.transmission < 0.99) {
            let _nee = eval_nee_suffix_one(pos, geom_n, shad_n, tangent, wo, mat, front_face, &rng);
        }
        let samp = sample_disney_bsdf(mat, shad_n, tangent, wo, front_face, &rng);
        if (samp.pdf <= 1e-6 || max(samp.weight.x, max(samp.weight.y, samp.weight.z)) <= 0.0) {
            return PtReplayPrefix(parent, wo, fcos_prefix, pdf_prefix, false);
        }
        fcos_prefix *= samp.weight * samp.pdf;
        pdf_prefix *= samp.pdf;
        let bn_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
        let osign = select(-1.0, 1.0, dot(samp.wi, bn_eff) >= 0.0);
        let hit = trace_closest_ray(pos + bn_eff * (osign * 1e-3), samp.wi, 1e20);
        if (hit.t < 0.0) {
            return PtReplayPrefix(parent, wo, fcos_prefix, pdf_prefix, false);
        }
        parent = pt_primary_hit_from_info(hit);
        pos = hit.world_pos;
        geom_n = hit.geom_normal;
        shad_n = hit.shad_normal;
        tangent = hit.tangent.xyz;
        mat = unpack_material(hit.material_id, hit.uv);
        front_face = hit.front_face != 0u;
        wo = -samp.wi;
    }
    return PtReplayPrefix(parent, wo, fcos_prefix, pdf_prefix, true);
}

// Replays the indirect sample stream at a new primary vertex. Primary NEE has
// its own RNG stream, so replay can start at the first BSDF dimension without
// evaluating and discarding the initial eight-candidate RIS pass.
fn pt_replay_indirect(ph: PrimaryHit, seed: u32) -> PathReservoir {
    var out: PathReservoir;
    out.rc_pos_valid = vec4<f32>(0.0);
    out.rc_norm_dist = vec4<f32>(0.0);
    out.rc_radiance_cos = vec4<f32>(0.0);
    out.prefix_rad_target = vec4<f32>(0.0);
    out.meta0 = vec4<f32>(0.0);
    out.sample_identity = vec4<u32>(seed, 0u, 0u, 0u);
    out.vector_weighted_sum = vec4<f32>(0.0);
    out.rc_depth = vec4<u32>(0u);
    out.rc_suffix_dir = vec4<f32>(0.0);
    out.rc_shad_tangent = vec4<f32>(0.0);
    out.rc_tangent = vec4<f32>(0.0);
    out.rc_material = vec4<u32>(0u);
    if (ph.world_pos_t.w < 0.0) { return out; }

    var rng = seed;
    var rr_rng = seed ^ 0xd1b54a35u;
    let uv = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let primary_mat = unpack_material(ph.meta0.x, uv);
    let wo_primary = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let is_delta_or_1b = pt_is_delta_primary(primary_mat) || u.pt_params.x <= 1u;
    let primary_nee_probabilities = suffix_nee_probs();
    let p_sun_primary = primary_nee_probabilities.x;
    let p_em_primary = primary_nee_probabilities.z;

    var pos = ph.world_pos_t.xyz;
    var geom_n = ph.geom_norm_u.xyz;
    var shad_n = ph.shad_norm_v.xyz;
    var tangent = ph.tangent.xyz;
    var mat = primary_mat;
    var front_face = ph.meta0.w != 0u;
    var wo = wo_primary;
    var throughput = vec3<f32>(1.0);
    var rc_rad = vec3<f32>(0.0);
    var has_rcv = false;
    var rc_pos = vec3<f32>(0.0);
    var rc_norm = vec3<f32>(0.0);
    var rc_dist = 0.0;
    var rc_cos = 0.0;
    var rc_rough = 0.5;
    var rc_parent_pos = ph.world_pos_t.xyz;
    var rc_parent_geom_n = ph.geom_norm_u.xyz;
    var rc_shad_n = vec3<f32>(0.0);
    var rc_tangent = vec3<f32>(0.0);
    var rc_material_id = 0u;
    var rc_uv = vec2<f32>(0.0);
    var rc_front_face = false;
    var rc_suffix_dir = vec3<f32>(0.0);
    var rc_suffix_lobe = 1u;
    var rc_suffix_delta = false;
    var rc_depth = 0u;
    var rc_scatter_pdf = 0.0;
    var first_pdf = 0.0;
    var first_f_cos = vec3<f32>(0.0);
    var inverse_footprint = 1e30;
    let primary_footprint = pt_primary_ray_footprint(ph.world_pos_t.xyz, ph.geom_norm_u.xyz);
    let min_fp = 0.0002 * primary_footprint;
    let max_bounces = max(u.pt_params.x, 1u);
    let use_rr = u.sky_dof.w > 0.5;
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    let p_suf = suffix_nee_probs();

    for (var b = 0u; b < max_bounces; b = b + 1u) {
        if (b > 0u && mat.transmission < 0.99) {
            let nee = eval_nee_suffix_one(pos, geom_n, shad_n, tangent, wo, mat, front_face, &rng);
            if (has_rcv) { rc_rad += throughput * nee; }
        }
        let samp = sample_disney_bsdf(mat, shad_n, tangent, wo, front_face, &rng);
        if (samp.pdf <= 1e-6 || max(samp.weight.x, max(samp.weight.y, samp.weight.z)) <= 0.0) { break; }
        if (b == 0u && !is_delta_or_1b) {
            first_pdf = samp.pdf;
            first_f_cos = samp.weight * samp.pdf;
            throughput *= samp.weight;
        } else {
            throughput *= samp.weight;
            if (!is_finite_vec3(throughput)) { break; }
            if (!has_rcv && !is_delta_or_1b) {
                first_pdf *= samp.pdf;
                first_f_cos *= samp.weight * samp.pdf;
            }
            if (use_rr && b >= 1u && has_rcv) {
                let p_rr = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
                if (rand01(&rr_rng) > p_rr) { break; }
                throughput /= p_rr;
            }
        }

        if (u.pt_params.z == 4u && has_rcv && b == rc_depth) {
            rc_suffix_dir = samp.wi;
            rc_suffix_lobe = samp.lobe;
            rc_suffix_delta = samp.is_delta;
            // Reciprocal ray footprint at the reconnection vertex, for the
            // reverse direction toward the original primary hit.
            if (samp.lobe == 1u) {
                inverse_footprint = 1e30;
            } else {
                let reverse_eval = eval_disney_bsdf(mat, shad_n, tangent, samp.wi, wo, front_face);
                let cos_parent = abs(dot(rc_parent_geom_n, normalize(rc_parent_pos - rc_pos)));
                if (reverse_eval.pdf > 1e-6 && cos_parent > 1e-6) {
                    inverse_footprint = rc_dist * rc_dist / (reverse_eval.pdf * cos_parent);
                }
            }
        }

        let bn_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
        let osign = select(-1.0, 1.0, dot(samp.wi, bn_eff) >= 0.0);
        let hit = trace_closest_ray(pos + bn_eff * (osign * 1e-3), samp.wi, 1e20);
        if (hit.t < 0.0) {
            var sky_contrib = vec3<f32>(0.0);
            if (samp.is_delta || (b == 0u && is_delta_or_1b)) {
                sky_contrib = eval_sky(samp.wi, true);
            } else {
                sky_contrib = eval_sky(samp.wi, false);
                if (sun_intensity > 0.0 && dot(samp.wi, sun_dir) >= COS_SUN_ANGLE) {
                    let p_sun_mis = select(p_suf.x, p_sun_primary, b == 0u);
                    let pdf_sun = p_sun_mis / SUN_SOLID_ANGLE;
                    let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity / SUN_SOLID_ANGLE);
                    sky_contrib += sun_rad * power_heuristic(samp.pdf, pdf_sun);
                }
            }
            if (!has_rcv) {
                // No RCV exists for this stream, so it cannot become a replay candidate.
                break;
            }
            rc_rad += throughput * sky_contrib;
            break;
        }

        let nmat = unpack_material(hit.material_id, hit.uv);
        let cos_hit = abs(dot(hit.geom_normal, -samp.wi));
        let forward_footprint = hit.t * hit.t / max(samp.pdf * cos_hit, 1e-6);
        if (!has_rcv && !is_delta_or_1b && !samp.is_delta
            && mat.roughness >= 0.02 && forward_footprint >= min_fp) {
            has_rcv = true;
            rc_pos = hit.world_pos;
            rc_norm = hit.geom_normal;
            rc_parent_pos = pos;
            rc_parent_geom_n = geom_n;
            rc_dist = length(rc_pos - rc_parent_pos);
            rc_cos = cos_hit;
            rc_rough = nmat.roughness;
            rc_shad_n = hit.shad_normal;
            rc_tangent = hit.tangent.xyz;
            rc_material_id = hit.material_id;
            rc_uv = hit.uv;
            rc_front_face = hit.front_face != 0u;
            rc_scatter_pdf = samp.pdf;
            rc_depth = b + 1u;
            throughput = vec3<f32>(1.0);
        }
        if (luminance(nmat.emission) > 0.0) {
            var em_contrib = vec3<f32>(0.0);
            if (samp.is_delta || (b == 0u && is_delta_or_1b)) {
                em_contrib = nmat.emission;
            } else {
                let p_em_mis = select(p_suf.z, p_em_primary, b == 0u);
                let pdf_em = emissive_hit_pdf_solid(nmat.emission, hit.t, cos_hit) * p_em_mis;
                em_contrib = nmat.emission * power_heuristic(samp.pdf, pdf_em);
            }
            if (has_rcv) { rc_rad += throughput * em_contrib; }
        }
        pos = hit.world_pos;
        geom_n = hit.geom_normal;
        shad_n = hit.shad_normal;
        tangent = hit.tangent.xyz;
        mat = nmat;
        front_face = hit.front_face != 0u;
        wo = -samp.wi;
    }

    if (has_rcv && first_pdf > 1e-6) {
        rc_rad = clamp_radiance(rc_rad, u.pt_floats.y * 2.0);
        let replay_target = luminance(first_f_cos * rc_rad);
        if (replay_target > 1e-10) {
            out.rc_pos_valid = vec4<f32>(rc_pos, 1.0);
            out.rc_norm_dist = vec4<f32>(rc_norm, rc_dist);
            out.rc_radiance_cos = vec4<f32>(rc_rad, rc_cos);
            out.prefix_rad_target = vec4<f32>(first_f_cos * rc_rad / first_pdf, replay_target);
            out.meta0 = vec4<f32>(replay_target / first_pdf, 1.0, rc_rough, 1.0 / first_pdf);
            let footprint = rc_dist * rc_dist / max(rc_scatter_pdf * rc_cos, 1e-6);
            out.sample_identity = vec4<u32>(seed, bitcast<u32>(footprint), bitcast<u32>(inverse_footprint), 0u);
            out.rc_depth = vec4<u32>(rc_depth, 0u, 0u, 0u);
            out.rc_suffix_dir = vec4<f32>(rc_suffix_dir, 0.0);
            out.rc_shad_tangent = vec4<f32>(rc_shad_n, 0.0);
            out.rc_tangent = vec4<f32>(rc_tangent, 0.0);
            out.rc_material = vec4<u32>(rc_material_id, select(0u, 1u, rc_front_face) | (rc_suffix_lobe << 1u) | (select(0u, 1u, rc_suffix_delta) << 5u), bitcast<u32>(rc_uv.x), bitcast<u32>(rc_uv.y));
        }
    }
    return out;
}

@compute @workgroup_size(8, 8, 1)
fn restir_pt_initial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = gid.xy;
    let idx = px.y * w + px.x;
    let ph = primary_hits[idx];

    var res: PathReservoir;
    res.rc_pos_valid = vec4<f32>(0.0);
    res.rc_norm_dist = vec4<f32>(0.0);
    res.rc_radiance_cos = vec4<f32>(0.0);
    res.prefix_rad_target = vec4<f32>(0.0);
    res.meta0 = vec4<f32>(0.0);
    res.sample_identity = vec4<u32>(0u);
    res.vector_weighted_sum = vec4<f32>(0.0);
    res.rc_depth = vec4<u32>(0u);
    res.rc_suffix_dir = vec4<f32>(0.0);
    res.rc_shad_tangent = vec4<f32>(0.0);
    res.rc_tangent = vec4<f32>(0.0);
    res.rc_material = vec4<u32>(0u);

    if (ph.world_pos_t.w < 0.0) {
        pt_curr[idx] = res;
        return;
    }

    var rng = pcg_seed(px, u.dims_frame.z, 521u);
    let uv1 = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat1 = unpack_material(ph.meta0.x, uv1);
    let wo1 = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let is_delta_or_1b = pt_is_delta_primary(mat1) || u.pt_params.x <= 1u;
    let has_direct_nee = mat1.transmission < 0.99;
    let reservoir_sample_scale = select(
        1.0,
        2.0,
        u.pt_params.z == 4u && !is_delta_or_1b && has_direct_nee
    );

    let spp = clamp(u.pt_params.y, 1u, 16u);
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    let max_bounces = max(u.pt_params.x, 1u);
    let use_rr = u.sky_dof.w > 0.5;
    let p_suf = suffix_nee_probs();

    let primary_footprint = pt_primary_ray_footprint(ph.world_pos_t.xyz, ph.geom_norm_u.xyz);
    let min_fp = 0.0002 * primary_footprint;

    var prefix_acc = vec3<f32>(0.0);
    var vec_acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    var m_count = 0.0;

    for (var s = 0u; s < spp; s = s + 1u) {
        let candidate_identity = rng;
        var rr_rng = candidate_identity ^ 0xd1b54a35u;
        var nee_rng = pt_primary_nee_rng(candidate_identity);
        var sample_prefix = mat1.emission;
        var p_sun_primary = 0.0;
        var p_em_primary = 0.0;
        if (mat1.transmission < 0.99) {
            var direct_radiance = vec3<f32>(0.0);
            if (u.pt_params.z == 4u) {
                direct_radiance = eval_nee_primary_ris(
                    ph.world_pos_t.xyz, ph.geom_norm_u.xyz, ph.shad_norm_v.xyz, ph.tangent.xyz,
                    wo1, mat1, ph.meta0.w != 0u, &p_sun_primary, &p_em_primary, &nee_rng
                );
            } else {
                direct_radiance = eval_nee_primary_ris(
                    ph.world_pos_t.xyz, ph.geom_norm_u.xyz, ph.shad_norm_v.xyz, ph.tangent.xyz,
                    wo1, mat1, ph.meta0.w != 0u, &p_sun_primary, &p_em_primary, &rng
                );
            }
            if (u.pt_params.z == 4u) {
                // Direct NEE is a candidate in the same path reservoir as GI.
                let direct_target = luminance(direct_radiance);
                let direct_scale = select(1.0, 2.0, !is_delta_or_1b);
                let direct_weight = direct_scale * direct_target;
                w_sum += direct_weight;
                vec_acc += clamp_radiance(direct_radiance, u.pt_floats.y);
                if (direct_weight > 0.0 && rand01(&nee_rng) * w_sum <= direct_weight) {
                    res.rc_pos_valid = vec4<f32>(0.0, 0.0, 0.0, 2.0);
                    res.rc_norm_dist = vec4<f32>(0.0);
                    res.rc_radiance_cos = vec4<f32>(direct_radiance, 0.0);
                    res.prefix_rad_target.w = direct_target;
                    res.meta0.z = -1.0;
                    res.sample_identity = vec4<u32>(candidate_identity, 0u, 0u, idx + 1u);
                    res.rc_depth = vec4<u32>(0u);
                    res.rc_suffix_dir = vec4<f32>(0.0);
                    res.rc_shad_tangent = vec4<f32>(0.0);
                    res.rc_tangent = vec4<f32>(0.0);
                    res.rc_material = vec4<u32>(0u);
                }
            } else {
                sample_prefix += direct_radiance;
            }
        }

        var pos = ph.world_pos_t.xyz;
        var geom_n = ph.geom_norm_u.xyz;
        var shad_n = ph.shad_norm_v.xyz;
        var tangent = ph.tangent.xyz;
        var mat = mat1;
        var front_face = ph.meta0.w != 0u;
        var wo = wo1;
        var throughput = vec3<f32>(1.0);
        var rc_rad = vec3<f32>(0.0);

        var has_rcv = false;
        var rc_pos = vec3<f32>(0.0);
        var rc_norm = vec3<f32>(0.0);
        var rc_dist = 0.0;
        var rc_cos = 0.0;
        var rc_rough = 0.5;
        var rc_scatter_pdf = 0.0;
        var rc_parent_pos = ph.world_pos_t.xyz;
        var rc_parent_geom_n = ph.geom_norm_u.xyz;
        var rc_shad_n = vec3<f32>(0.0);
        var rc_tangent = vec3<f32>(0.0);
        var rc_material_id = 0u;
        var rc_uv = vec2<f32>(0.0);
        var rc_front_face = false;
        var rc_suffix_dir = vec3<f32>(0.0);
        var rc_suffix_lobe = 1u;
        var rc_suffix_delta = false;
        var rc_depth = 0u;
        var samp1_pdf = 0.0;
        var f1_cos = vec3<f32>(0.0);
        var inverse_footprint = 1e30;

        for (var b = 0u; b < max_bounces; b = b + 1u) {
            if (b > 0u && mat.transmission < 0.99) {
                let nee = eval_nee_suffix_one(pos, geom_n, shad_n, tangent, wo, mat, front_face, &rng);
                if (has_rcv) {
                    rc_rad = rc_rad + throughput * nee;
                } else {
                    sample_prefix = sample_prefix + throughput * nee;
                }
            }

            let samp = sample_disney_bsdf(mat, shad_n, tangent, wo, front_face, &rng);
            if (samp.pdf <= 1e-6 || max(samp.weight.x, max(samp.weight.y, samp.weight.z)) <= 0.0) {
                break;
            }

            if (b == 0u && !is_delta_or_1b) {
                samp1_pdf = samp.pdf;
                f1_cos = samp.weight * samp.pdf;
                if (u.pt_params.z == 4u) {
                    throughput *= samp.weight;
                }
            } else {
                throughput = throughput * samp.weight;
                if (!is_finite_vec3(throughput)) {
                    break;
                }
                if (u.pt_params.z == 4u && !has_rcv && !is_delta_or_1b) {
                    samp1_pdf *= samp.pdf;
                    f1_cos *= samp.weight * samp.pdf;
                }
                if (use_rr && b >= 1u && (u.pt_params.z != 4u || has_rcv)) {
                    let p_rr = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
                    if (rand01(&rr_rng) > p_rr) {
                        break;
                    }
                    throughput = throughput / p_rr;
                }
            }

            if (u.pt_params.z == 4u && has_rcv && b == rc_depth) {
                rc_suffix_dir = samp.wi;
                rc_suffix_lobe = samp.lobe;
                rc_suffix_delta = samp.is_delta;
                if (samp.lobe == 1u) {
                    inverse_footprint = 1e30;
                } else {
                    let reverse_eval = eval_disney_bsdf(mat, shad_n, tangent, samp.wi, wo, front_face);
                    let cos_parent = abs(dot(rc_parent_geom_n, normalize(rc_parent_pos - rc_pos)));
                    if (reverse_eval.pdf > 1e-6 && cos_parent > 1e-6) {
                        inverse_footprint = rc_dist * rc_dist / (reverse_eval.pdf * cos_parent);
                    }
                }
            }

            let bn_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
            let osign = select(-1.0, 1.0, dot(samp.wi, bn_eff) >= 0.0);
            let hit = trace_closest_ray(pos + bn_eff * (osign * 1e-3), samp.wi, 1e20);

            if (hit.t < 0.0) {
                var sky_contrib = vec3<f32>(0.0);
                if (samp.is_delta || (b == 0u && is_delta_or_1b)) {
                    sky_contrib = eval_sky(samp.wi, true);
                } else {
                    sky_contrib = eval_sky(samp.wi, false);
                    if (sun_intensity > 0.0 && dot(samp.wi, sun_dir) >= COS_SUN_ANGLE) {
                        let p_sun_mis = select(p_suf.x, p_sun_primary, b == 0u);
                        let pdf_sun = p_sun_mis / SUN_SOLID_ANGLE;
                        let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity / SUN_SOLID_ANGLE);
                        sky_contrib = sky_contrib + sun_rad * power_heuristic(samp.pdf, pdf_sun);
                    }
                }
                if (b == 0u && !is_delta_or_1b) {
                    sample_prefix = sample_prefix + f1_cos / samp1_pdf * sky_contrib;
                } else if (has_rcv) {
                    rc_rad = rc_rad + throughput * sky_contrib;
                } else {
                    sample_prefix = sample_prefix + throughput * sky_contrib;
                }
                break;
            }

            let nmat = unpack_material(hit.material_id, hit.uv);
            let cos_hit = abs(dot(hit.geom_normal, -samp.wi));

            let forward_footprint = hit.t * hit.t / max(samp.pdf * cos_hit, 1e-6);
            if (!has_rcv && !is_delta_or_1b && !samp.is_delta &&
                (u.pt_params.z != 4u || (mat.roughness >= 0.02 && forward_footprint >= min_fp))) {
                has_rcv = true;
                rc_pos = hit.world_pos;
                rc_norm = hit.geom_normal;
                rc_parent_pos = pos;
                rc_parent_geom_n = geom_n;
                rc_dist = length(rc_pos - rc_parent_pos);
                rc_cos = cos_hit;
                rc_rough = nmat.roughness;
                rc_shad_n = hit.shad_normal;
                rc_tangent = hit.tangent.xyz;
                rc_material_id = hit.material_id;
                rc_uv = hit.uv;
                rc_front_face = hit.front_face != 0u;
                rc_scatter_pdf = samp.pdf;
                rc_depth = b + 1u;
                throughput = vec3<f32>(1.0);
            }

            if (luminance(nmat.emission) > 0.0) {
                var em_contrib = vec3<f32>(0.0);
                if (samp.is_delta || (b == 0u && is_delta_or_1b)) {
                    em_contrib = nmat.emission;
                } else {
                    let p_em_mis = select(p_suf.z, p_em_primary, b == 0u);
                    let pdf_em = emissive_hit_pdf_solid(nmat.emission, hit.t, cos_hit) * p_em_mis;
                    em_contrib = nmat.emission * power_heuristic(samp.pdf, pdf_em);
                }
                if (has_rcv) {
                    rc_rad = rc_rad + throughput * em_contrib;
                } else {
                    sample_prefix = sample_prefix + throughput * em_contrib;
                }
            }

            pos = hit.world_pos;
            geom_n = hit.geom_normal;
            shad_n = hit.shad_normal;
            tangent = hit.tangent.xyz;
            mat = nmat;
            front_face = hit.front_face != 0u;
            wo = -samp.wi;
        }

        prefix_acc = prefix_acc + clamp_radiance(sample_prefix, u.pt_floats.y);
        m_count += reservoir_sample_scale;

        if (has_rcv) {
            rc_rad = clamp_radiance(rc_rad, u.pt_floats.y * 2.0);
            let target_p = luminance(f1_cos * rc_rad);
            let mode_weight_scale = reservoir_sample_scale;
            let forward_footprint = rc_dist * rc_dist / max(rc_scatter_pdf * rc_cos, 1e-6);
            let skip_inverse = rc_suffix_lobe == 1u;
            let dual_footprint = select(min(forward_footprint, inverse_footprint), forward_footprint, skip_inverse);
            let footprint_valid = u.pt_params.z != 4u || (!rc_suffix_delta && dual_footprint >= min_fp);
            let w_cand = select(0.0, mode_weight_scale * target_p / samp1_pdf,
                samp1_pdf > 1e-6 && target_p > 0.0 && footprint_valid);
            w_sum = w_sum + w_cand;
            if (u.pt_params.z == 4u && samp1_pdf > 1e-6 && footprint_valid) {
                vec_acc += clamp_radiance(f1_cos * rc_rad / samp1_pdf, u.pt_floats.y * 2.0);
            }
            if (w_sum > 0.0 && rand01(&rng) * w_sum <= w_cand) {
                res.rc_pos_valid = vec4<f32>(rc_pos, 1.0);
                res.rc_norm_dist = vec4<f32>(rc_norm, rc_dist);
                res.rc_radiance_cos = vec4<f32>(rc_rad, rc_cos);
                res.prefix_rad_target.w = target_p;
                res.meta0.z = rc_rough;
                let footprint = rc_dist * rc_dist / max(rc_scatter_pdf * rc_cos, 1e-6);
                res.sample_identity = vec4<u32>(candidate_identity, bitcast<u32>(footprint), bitcast<u32>(inverse_footprint), idx + 1u);
                res.rc_depth = vec4<u32>(rc_depth, 0u, 0u, 0u);
                res.rc_suffix_dir = vec4<f32>(rc_suffix_dir, 0.0);
                res.rc_shad_tangent = vec4<f32>(rc_shad_n, 0.0);
                res.rc_tangent = vec4<f32>(rc_tangent, 0.0);
                res.rc_material = vec4<u32>(rc_material_id, select(0u, 1u, rc_front_face) | (rc_suffix_lobe << 1u) | (select(0u, 1u, rc_suffix_delta) << 5u), bitcast<u32>(rc_uv.x), bitcast<u32>(rc_uv.y));
            }
            if (!footprint_valid && samp1_pdf > 1e-6) {
                prefix_acc += clamp_radiance(f1_cos * rc_rad / samp1_pdf, u.pt_floats.y);
            }
        }
    }

    if (is_delta_or_1b) {
        let selected_target = res.prefix_rad_target.w;
        res.prefix_rad_target = vec4<f32>(prefix_acc / f32(spp), selected_target);
        res.vector_weighted_sum = vec4<f32>(vec_acc / f32(spp), 0.0);
        res.meta0.y = f32(spp);
        if (u.pt_params.z == 4u) {
            res.meta0.x = w_sum;
            res.meta0.w = select(0.0, w_sum / (f32(spp) * selected_target), selected_target > 1e-10);
        }
        pt_curr[idx] = res;
        return;
    }

    let final_target = res.prefix_rad_target.w;
    let big_w = select(0.0, w_sum / (m_count * final_target), m_count > 0.0 && final_target > 1e-10);
    res.prefix_rad_target = vec4<f32>(prefix_acc / f32(spp), final_target);
    res.vector_weighted_sum = vec4<f32>(vec_acc / f32(spp), 0.0);
    res.meta0.x = w_sum;
    res.meta0.y = m_count;
    res.meta0.w = big_w;
    pt_curr[idx] = res;
}

fn shift_and_merge_pt(
    ph: PrimaryHit,
    mat1: UnpackedMaterial,
    wo1: vec3<f32>,
    n_eff1: vec3<f32>,
    shad_eff1: vec3<f32>,
    frame1: mat3x3<f32>,
    wo_l1: vec3<f32>,
    probs1: vec4<f32>,
    alphas1: vec2<f32>,
    eta1: f32,
    res: ptr<function, PathReservoir>,
    cand: PathReservoir,
    cand_m: f32,
    check_vis: bool,
    valid_sample: ptr<function, bool>,
    shifted_target_out: ptr<function, f32>,
    jacobian_out: ptr<function, f32>,
    rng: ptr<function, u32>
) -> bool {
    *valid_sample = false;
    *shifted_target_out = 0.0;
    *jacobian_out = 0.0;
    let m_new = (*res).meta0.y + cand_m;
    (*res).meta0.y = m_new;

    if (u.pt_params.z == 4u && cand.rc_pos_valid.w > 1.5) {
        var replay_rng = pt_primary_nee_rng(cand.sample_identity.x);
        var p_sun = 0.0;
        var p_em = 0.0;
        let direct_radiance = eval_nee_primary_ris(
            ph.world_pos_t.xyz, ph.geom_norm_u.xyz, ph.shad_norm_v.xyz, ph.tangent.xyz,
            wo1, mat1, ph.meta0.w != 0u, &p_sun, &p_em, &replay_rng
        );
        let direct_target_replay = luminance(direct_radiance);
        *shifted_target_out = direct_target_replay;
        *jacobian_out = 1.0;
        let weight = direct_target_replay * cand.meta0.w * cand_m;
        if (weight <= 1e-10) { return false; }
        *valid_sample = true;

        (*res).vector_weighted_sum += vec4<f32>(direct_radiance * (cand.meta0.w * cand_m), 0.0);
        let w_sum = (*res).meta0.x + weight;
        (*res).meta0.x = w_sum;
        if (rand01(rng) * w_sum < weight) {
            (*res).rc_pos_valid = vec4<f32>(0.0, 0.0, 0.0, 2.0);
            (*res).rc_norm_dist = vec4<f32>(0.0);
            (*res).rc_radiance_cos = vec4<f32>(direct_radiance, 0.0);
            (*res).prefix_rad_target.w = direct_target_replay;
            (*res).meta0.z = -1.0;
            (*res).sample_identity = cand.sample_identity;
            (*res).rc_depth = vec4<u32>(0u);
            (*res).rc_suffix_dir = vec4<f32>(0.0);
            (*res).rc_shad_tangent = vec4<f32>(0.0);
            (*res).rc_tangent = vec4<f32>(0.0);
            (*res).rc_material = vec4<u32>(0u);
            return true;
        }
        return false;
    }

    let rcv_depth = max(cand.rc_depth.x, 1u);
    let replayed_prefix = pt_replay_prefix(ph, cand.sample_identity.x, rcv_depth);
    if (!replayed_prefix.valid || cand.rc_pos_valid.w <= 0.5 || cand.meta0.w <= 0.0) {
        return false;
    }
    if ((cand.rc_material.y & 0x20u) != 0u) { return false; }
    if (dot(cand.rc_radiance_cos.xyz, vec3<f32>(1.0)) <= 1e-7) {
        return false;
    }

    let conn_ph = replayed_prefix.parent;
    let conn_wo = replayed_prefix.wo;
    let conn_uv = vec2<f32>(conn_ph.geom_norm_u.w, conn_ph.shad_norm_v.w);
    let conn_mat = unpack_material(conn_ph.meta0.x, conn_uv);
    if (pt_is_delta_primary(conn_mat)) { return false; }
    if (conn_mat.roughness < 0.02) { return false; }
    let conn_n_eff = select(-conn_ph.geom_norm_u.xyz, conn_ph.geom_norm_u.xyz,
        dot(conn_ph.geom_norm_u.xyz, conn_wo) >= 0.0);
    let conn_shad_eff = select(-conn_ph.shad_norm_v.xyz, conn_ph.shad_norm_v.xyz,
        dot(conn_ph.shad_norm_v.xyz, conn_wo) >= 0.0);
    let conn_frame = make_shading_frame(conn_shad_eff, conn_ph.tangent.xyz);
    let conn_wo_l = vec3<f32>(dot(conn_wo, conn_frame[0]), dot(conn_wo, conn_frame[1]), dot(conn_wo, conn_frame[2]));
    let conn_probs = disney_lobe_weights(conn_mat);
    let conn_alphas = disney_aniso_alphas(conn_mat.roughness, conn_mat.anisotropic);
    let conn_eta = select(conn_mat.ior, 1.0 / conn_mat.ior, conn_ph.meta0.w != 0u);

    let to_rc = cand.rc_pos_valid.xyz - conn_ph.world_pos_t.xyz;
    let d_curr = length(to_rc);
    if (d_curr < 0.03) {
        return false;
    }
    let wi_curr = to_rc / d_curr;
    let ndotl = dot(conn_shad_eff, wi_curr);
    if (ndotl <= 0.0 || dot(conn_n_eff, wi_curr) <= 0.0) {
        return false;
    }

    let cos_rc_curr = abs(dot(cand.rc_norm_dist.xyz, -wi_curr));
    if (cos_rc_curr <= 1e-4) {
        return false;
    }

    let ev = eval_disney_bsdf_local(conn_mat, conn_shad_eff, conn_frame,
        conn_wo, wi_curr, conn_wo_l, conn_probs, conn_alphas, conn_eta);
    if (ev.pdf <= 1e-6) {
        return false;
    }
    let target_footprint = d_curr * d_curr / max(ev.pdf * cos_rc_curr, 1e-6);

    // The Enhanced criterion bounds the forward and inverse area footprints
    // of the source path before accepting its reconnection.
    var inverse_footprint = bitcast<f32>(cand.sample_identity.z);
    if (u.pt_params.z == 4u) {
        let source_footprint = bitcast<f32>(cand.sample_identity.y);
        let rc_mat = unpack_material(cand.rc_material.x,
            vec2<f32>(bitcast<f32>(cand.rc_material.z), bitcast<f32>(cand.rc_material.w)));
        let rc_to_parent = -wi_curr;
        let reverse_eval = eval_disney_bsdf(
            rc_mat, cand.rc_shad_tangent.xyz, cand.rc_tangent.xyz,
            safe_normalize(cand.rc_suffix_dir.xyz, -wi_curr), rc_to_parent,
            (cand.rc_material.y & 1u) != 0u
        );
        let cos_parent_at_rc = abs(dot(conn_n_eff, wi_curr));
        let skip_inverse = ((cand.rc_material.y >> 1u) & 0x0fu) == 1u;
        inverse_footprint = select(1e30,
            d_curr * d_curr / max(reverse_eval.pdf * cos_parent_at_rc, 1e-6),
            !skip_inverse && reverse_eval.pdf > 1e-6 && cos_parent_at_rc > 1e-6);
        let primary_footprint = pt_primary_ray_footprint(ph.world_pos_t.xyz, ph.geom_norm_u.xyz);
        let dual_footprint = select(min(target_footprint, inverse_footprint), target_footprint, skip_inverse);
        let minimum_footprint = 0.0002 * primary_footprint;
        if (min(source_footprint, dual_footprint) < minimum_footprint) { return false; }
    }

    let d_prev = max(cand.rc_norm_dist.w, 0.03);
    let cos_prev = max(cand.rc_radiance_cos.w, 1e-3);
    let jacobian = clamp((cos_rc_curr / cos_prev) * ((d_prev * d_prev) / (d_curr * d_curr)), 0.0, 4.0);
    let target_no_jac = luminance(replayed_prefix.fcos_prefix * ev.f * ndotl * cand.rc_radiance_cos.xyz);
    let shifted_target = target_no_jac * jacobian;
    *shifted_target_out = shifted_target;
    *jacobian_out = jacobian;
    let weight = shifted_target * cand.meta0.w * cand_m;
    if (weight <= 1e-10) {
        return false;
    }

    if (check_vis && trace_shadow_ray(conn_ph.world_pos_t.xyz + conn_n_eff * 1e-3, wi_curr, d_curr - 2e-3)) {
        return false;
    }

    *valid_sample = true;

    if (u.pt_params.z == 4u) {
        (*res).vector_weighted_sum += vec4<f32>(
            replayed_prefix.fcos_prefix * ev.f * ndotl * cand.rc_radiance_cos.xyz
                * (jacobian * cand.meta0.w * cand_m / max(replayed_prefix.pdf_prefix, 1e-10)),
            0.0
        );
    }

    let w_sum = (*res).meta0.x + max(weight, 0.0);
    (*res).meta0.x = w_sum;
    if (w_sum > 0.0 && rand01(rng) * w_sum < weight) {
        (*res).rc_pos_valid = cand.rc_pos_valid;
        (*res).rc_norm_dist = vec4<f32>(cand.rc_norm_dist.xyz, d_curr);
        (*res).rc_radiance_cos = vec4<f32>(cand.rc_radiance_cos.xyz, cos_rc_curr);
        // Keep the unshifted target function in the reservoir. The area
        // Jacobian is already carried by weightSum and is handled separately
        // by the reciprocal pairwise MIS normalization.
        (*res).prefix_rad_target.w = target_no_jac;
        (*res).meta0.z = cand.meta0.z;
        (*res).sample_identity = cand.sample_identity;
        if (u.pt_params.z == 4u) {
            (*res).sample_identity.y = bitcast<u32>(target_footprint);
            (*res).sample_identity.z = bitcast<u32>(inverse_footprint);
        }
        (*res).rc_depth = vec4<u32>(rcv_depth, 0u, 0u, 0u);
        (*res).rc_suffix_dir = cand.rc_suffix_dir;
        (*res).rc_shad_tangent = cand.rc_shad_tangent;
        (*res).rc_tangent = cand.rc_tangent;
        (*res).rc_material = cand.rc_material;
        return true;
    }
    return false;
}

fn pt_merge_replayed_indirect(
    ph: PrimaryHit,
    source: PathReservoir,
    source_m: f32,
    res: ptr<function, PathReservoir>,
    rng: ptr<function, u32>
) -> bool {
    let replay = pt_replay_indirect(ph, source.sample_identity.x);
    let replay_target = replay.prefix_rad_target.w;
    if (replay.rc_pos_valid.w <= 0.5 || replay_target <= 1e-10) { return false; }

    let weight = replay_target * source.meta0.w * source_m;
    if (weight <= 1e-10) { return false; }
    (*res).vector_weighted_sum += vec4<f32>(replay.prefix_rad_target.xyz * (source.meta0.w * source_m), 0.0);
    let w_sum = (*res).meta0.x + weight;
    (*res).meta0.x = w_sum;
    if (rand01(rng) * w_sum < weight) {
        (*res).rc_pos_valid = replay.rc_pos_valid;
        (*res).rc_norm_dist = replay.rc_norm_dist;
        (*res).rc_radiance_cos = replay.rc_radiance_cos;
        (*res).prefix_rad_target.w = replay_target;
        (*res).meta0.z = replay.meta0.z;
        (*res).sample_identity = replay.sample_identity;
        (*res).rc_depth = replay.rc_depth;
        (*res).rc_suffix_dir = replay.rc_suffix_dir;
        (*res).rc_shad_tangent = replay.rc_shad_tangent;
        (*res).rc_tangent = replay.rc_tangent;
        (*res).rc_material = replay.rc_material;
        return true;
    }
    return false;
}

fn pt_finalize(res: ptr<function, PathReservoir>) {
    let denom = (*res).meta0.y * (*res).prefix_rad_target.w;
    (*res).meta0.w = select(0.0, (*res).meta0.x / denom, denom > 1e-10);
}

struct PtShiftEval {
    valid: bool,
    is_direct: bool,
    shifted_target: f32,
    target_no_jac: f32,
    jacobian: f32,
    shifted_rgb: vec3<f32>,
    d_curr: f32,
    cos_rc_curr: f32,
    target_footprint: f32,
    inverse_footprint: f32,
    rcv_depth: u32,
    direct_radiance: vec3<f32>,
};

fn pt_empty_shift_eval() -> PtShiftEval {
    return PtShiftEval(
        false, false, 0.0, 0.0, 0.0, vec3<f32>(0.0),
        0.0, 0.0, 0.0, 1e30, 0u, vec3<f32>(0.0)
    );
}

fn pt_eval_shift_enhanced(
    ph: PrimaryHit,
    mat1: UnpackedMaterial,
    wo1: vec3<f32>,
    cand: PathReservoir
) -> PtShiftEval {
    if (cand.meta0.y <= 0.0 || cand.meta0.w <= 0.0 || cand.rc_pos_valid.w <= 0.5) {
        return pt_empty_shift_eval();
    }

    // Direct NEE candidate replay.
    if (cand.rc_pos_valid.w > 1.5) {
        var replay_rng = pt_primary_nee_rng(cand.sample_identity.x);
        var p_sun = 0.0;
        var p_em = 0.0;
        let direct_radiance = eval_nee_primary_ris(
            ph.world_pos_t.xyz, ph.geom_norm_u.xyz, ph.shad_norm_v.xyz, ph.tangent.xyz,
            wo1, mat1, ph.meta0.w != 0u, &p_sun, &p_em, &replay_rng
        );
        let direct_target = luminance(direct_radiance);
        if (direct_target <= 1e-10) {
            return pt_empty_shift_eval();
        }
        return PtShiftEval(
            true, true, direct_target, direct_target, 1.0,
            direct_radiance, 0.0, 0.0, 0.0, 1e30, 0u, direct_radiance
        );
    }

    if ((cand.rc_material.y & 0x20u) != 0u) {
        return pt_empty_shift_eval();
    }
    if (dot(cand.rc_radiance_cos.xyz, vec3<f32>(1.0)) <= 1e-7) {
        return pt_empty_shift_eval();
    }

    let rcv_depth = max(cand.rc_depth.x, 1u);
    let replayed_prefix = pt_replay_prefix(ph, cand.sample_identity.x, rcv_depth);
    if (!replayed_prefix.valid) {
        return pt_empty_shift_eval();
    }

    let conn_ph = replayed_prefix.parent;
    let conn_wo = replayed_prefix.wo;
    let conn_uv = vec2<f32>(conn_ph.geom_norm_u.w, conn_ph.shad_norm_v.w);
    let conn_mat = unpack_material(conn_ph.meta0.x, conn_uv);
    if (pt_is_delta_primary(conn_mat) || conn_mat.roughness < 0.02) {
        return pt_empty_shift_eval();
    }
    let conn_n_eff = select(-conn_ph.geom_norm_u.xyz, conn_ph.geom_norm_u.xyz,
        dot(conn_ph.geom_norm_u.xyz, conn_wo) >= 0.0);
    let conn_shad_eff = select(-conn_ph.shad_norm_v.xyz, conn_ph.shad_norm_v.xyz,
        dot(conn_ph.shad_norm_v.xyz, conn_wo) >= 0.0);
    let conn_frame = make_shading_frame(conn_shad_eff, conn_ph.tangent.xyz);
    let conn_wo_l = vec3<f32>(dot(conn_wo, conn_frame[0]), dot(conn_wo, conn_frame[1]), dot(conn_wo, conn_frame[2]));
    let conn_probs = disney_lobe_weights(conn_mat);
    let conn_alphas = disney_aniso_alphas(conn_mat.roughness, conn_mat.anisotropic);
    let conn_eta = select(conn_mat.ior, 1.0 / conn_mat.ior, conn_ph.meta0.w != 0u);

    let to_rc = cand.rc_pos_valid.xyz - conn_ph.world_pos_t.xyz;
    let d_curr = length(to_rc);
    if (d_curr < 0.03) {
        return pt_empty_shift_eval();
    }
    let wi_curr = to_rc / d_curr;
    let ndotl = dot(conn_shad_eff, wi_curr);
    if (ndotl <= 0.0 || dot(conn_n_eff, wi_curr) <= 0.0) {
        return pt_empty_shift_eval();
    }

    let cos_rc_curr = abs(dot(cand.rc_norm_dist.xyz, -wi_curr));
    if (cos_rc_curr <= 1e-4) {
        return pt_empty_shift_eval();
    }

    let ev = eval_disney_bsdf_local(conn_mat, conn_shad_eff, conn_frame,
        conn_wo, wi_curr, conn_wo_l, conn_probs, conn_alphas, conn_eta);
    if (ev.pdf <= 1e-6) {
        return pt_empty_shift_eval();
    }

    let target_footprint = d_curr * d_curr / max(ev.pdf * cos_rc_curr, 1e-6);
    let source_footprint = bitcast<f32>(cand.sample_identity.y);
    let rc_mat = unpack_material(cand.rc_material.x,
        vec2<f32>(bitcast<f32>(cand.rc_material.z), bitcast<f32>(cand.rc_material.w)));
    let rc_to_parent = -wi_curr;
    let reverse_eval = eval_disney_bsdf(
        rc_mat, cand.rc_shad_tangent.xyz, cand.rc_tangent.xyz,
        safe_normalize(cand.rc_suffix_dir.xyz, rc_to_parent), rc_to_parent,
        (cand.rc_material.y & 1u) != 0u
    );
    let cos_parent_at_rc = abs(dot(conn_n_eff, wi_curr));
    let skip_inverse = ((cand.rc_material.y >> 1u) & 0x0fu) == 1u;
    let inverse_footprint = select(1e30,
        d_curr * d_curr / max(reverse_eval.pdf * cos_parent_at_rc, 1e-6),
        !skip_inverse && reverse_eval.pdf > 1e-6 && cos_parent_at_rc > 1e-6);
    let primary_footprint = pt_primary_ray_footprint(ph.world_pos_t.xyz, ph.geom_norm_u.xyz);
    let dual_footprint = select(min(target_footprint, inverse_footprint), target_footprint, skip_inverse);
    let minimum_footprint = 0.0002 * primary_footprint;
    if (min(source_footprint, dual_footprint) < minimum_footprint) {
        return pt_empty_shift_eval();
    }

    let d_prev = max(cand.rc_norm_dist.w, 0.03);
    let cos_prev = max(cand.rc_radiance_cos.w, 1e-3);
    let jacobian = clamp((cos_rc_curr / cos_prev) * ((d_prev * d_prev) / (d_curr * d_curr)), 0.0, 4.0);
    // NOTE: Do NOT divide by replayed_prefix.pdf_prefix here; cand.meta0.w (W)
    // already carries 1 / (pdf_prefix * pdf_at_parent).
    let integrand_rgb = replayed_prefix.fcos_prefix * ev.f * ndotl * cand.rc_radiance_cos.xyz;
    let target_no_jac = luminance(integrand_rgb);
    let shifted_target = target_no_jac * jacobian;
    if (shifted_target <= 1e-10) {
        return pt_empty_shift_eval();
    }

    if (trace_shadow_ray(conn_ph.world_pos_t.xyz + conn_n_eff * 1e-3, wi_curr, d_curr - 2e-3)) {
        return pt_empty_shift_eval();
    }

    return PtShiftEval(
        true, false, shifted_target, target_no_jac, jacobian,
        integrand_rgb * jacobian, d_curr, cos_rc_curr,
        target_footprint, inverse_footprint, rcv_depth, vec3<f32>(0.0)
    );
}

fn pt_assign_shifted_candidate(
    res: ptr<function, PathReservoir>,
    cand: PathReservoir,
    ev: PtShiftEval,
    target_idx: u32
) {
    if (ev.is_direct) {
        (*res).rc_pos_valid = vec4<f32>(0.0, 0.0, 0.0, 2.0);
        (*res).rc_norm_dist = vec4<f32>(0.0);
        (*res).rc_radiance_cos = vec4<f32>(ev.direct_radiance, 0.0);
        (*res).prefix_rad_target.w = ev.target_no_jac;
        (*res).meta0.z = -1.0;
        (*res).sample_identity = vec4<u32>(cand.sample_identity.x, 0u, 0u, target_idx + 1u);
        (*res).rc_depth = vec4<u32>(0u);
        (*res).rc_suffix_dir = vec4<f32>(0.0);
        (*res).rc_shad_tangent = vec4<f32>(0.0);
        (*res).rc_tangent = vec4<f32>(0.0);
        (*res).rc_material = vec4<u32>(0u);
    } else {
        (*res).rc_pos_valid = cand.rc_pos_valid;
        (*res).rc_norm_dist = vec4<f32>(cand.rc_norm_dist.xyz, ev.d_curr);
        (*res).rc_radiance_cos = vec4<f32>(cand.rc_radiance_cos.xyz, ev.cos_rc_curr);
        (*res).prefix_rad_target.w = ev.target_no_jac;
        (*res).meta0.z = cand.meta0.z;
        (*res).sample_identity = vec4<u32>(
            cand.sample_identity.x,
            bitcast<u32>(ev.target_footprint),
            bitcast<u32>(ev.inverse_footprint),
            target_idx + 1u
        );
        (*res).rc_depth = vec4<u32>(ev.rcv_depth, 0u, 0u, 0u);
        (*res).rc_suffix_dir = cand.rc_suffix_dir;
        (*res).rc_shad_tangent = cand.rc_shad_tangent;
        (*res).rc_tangent = cand.rc_tangent;
        (*res).rc_material = cand.rc_material;
    }
}

fn pt_assign_replay_candidate(
    res: ptr<function, PathReservoir>,
    replay: PathReservoir,
    target_idx: u32
) {
    (*res).rc_pos_valid = replay.rc_pos_valid;
    (*res).rc_norm_dist = replay.rc_norm_dist;
    (*res).rc_radiance_cos = replay.rc_radiance_cos;
    (*res).prefix_rad_target.w = replay.prefix_rad_target.w;
    (*res).meta0.z = replay.meta0.z;
    (*res).sample_identity = vec4<u32>(
        replay.sample_identity.x,
        replay.sample_identity.y,
        replay.sample_identity.z,
        target_idx + 1u
    );
    (*res).rc_depth = replay.rc_depth;
    (*res).rc_suffix_dir = replay.rc_suffix_dir;
    (*res).rc_shad_tangent = replay.rc_shad_tangent;
    (*res).rc_tangent = replay.rc_tangent;
    (*res).rc_material = replay.rc_material;
}

fn pt_combine_pairwise_mis(
    target_idx: u32,
    target_res: PathReservoir,
    source_res: PathReservoir,
    ev_fwd: PtShiftEval,
    ev_rev_shifted_target: f32,
    m_cap: f32,
    rng: ptr<function, u32>
) -> PathReservoir {
    var res = target_res;
    let m_t = max(target_res.meta0.y, 1.0);
    let m_s = min(max(source_res.meta0.y, 0.0), m_cap);

    let p_self = max(target_res.prefix_rad_target.w, 0.0);
    let p_rev = max(ev_rev_shifted_target, 0.0);
    let denom_self = m_t * p_self + m_s * p_rev;
    let mis_self = select(1.0, (m_t * p_self) / denom_self, denom_self > 1e-10);

    let p_cand_src = max(source_res.prefix_rad_target.w, 0.0);
    let p_cand_fwd = select(0.0, max(ev_fwd.shifted_target, 0.0), ev_fwd.valid);
    let denom_cand = m_s * p_cand_src + m_t * p_cand_fwd;
    let mis_cand = select(0.0, (m_s * p_cand_src) / denom_cand, ev_fwd.valid && denom_cand > 1e-10);

    let w_self = mis_self * p_self * target_res.meta0.w;
    let w_cand = select(0.0, mis_cand * p_cand_fwd * source_res.meta0.w, ev_fwd.valid);
    let w_total = w_self + w_cand;

    if (w_cand > 0.0 && w_total > 0.0 && rand01(rng) * w_total < w_cand) {
        pt_assign_shifted_candidate(&res, source_res, ev_fwd, target_idx);
    }

    let win_target = max(res.prefix_rad_target.w, 0.0);
    let big_w = select(0.0, w_total / win_target, win_target > 1e-10);
    let m_new = min(m_t + select(0.0, m_s, ev_fwd.valid || p_rev > 1e-10), m_cap * 4.0);
    res.meta0.x = big_w * win_target * m_new;
    res.meta0.y = m_new;
    res.meta0.w = big_w;

    // Vector-valued unbiased RGB combination (vector_weighted_sum holds normalized V).
    let v_cand = select(
        vec3<f32>(0.0),
        clamp_radiance(ev_fwd.shifted_rgb * source_res.meta0.w, u.pt_floats.y * 2.0),
        ev_fwd.valid
    );
    res.vector_weighted_sum = vec4<f32>(
        mis_self * target_res.vector_weighted_sum.xyz + mis_cand * v_cand,
        0.0
    );

    if (!ev_fwd.valid && source_res.rc_pos_valid.w > 0.5 && source_res.rc_pos_valid.w < 1.5
        && enhanced_data[target_idx] == 0u) {
        enhanced_data[target_idx] = 1u;
        let max_slots = u.dims_frame.x * u.dims_frame.y;
        let slot = atomicAdd(&replay_queue.active_count, 1u);
        if (slot < max_slots) {
            let base = slot * 4u;
            replay_queue.replay_data[base] = target_idx;
            replay_queue.replay_data[base + 1u] = source_res.sample_identity.x;
            replay_queue.replay_data[base + 2u] = bitcast<u32>(m_s);
            replay_queue.replay_data[base + 3u] = bitcast<u32>(source_res.meta0.w);
        }
    }
    return res;
}

@compute @workgroup_size(8, 8, 1)
fn restir_pt_spatial_pair(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let own_res = pt_curr[idx];
    let map_id = pair_params.map_id;
    if (map_id >= 12u) {
        pt_prev[idx] = own_res;
        return;
    }

    let map_side = 254u;
    let map_pixels = map_side * map_side;
    let selected_map = (map_id + u.dims_frame.z % 12u) % 12u;
    let phase = vec2<u32>((u.dims_frame.z * 113u) % map_side, (u.dims_frame.z * 71u) % map_side);
    let map_coord = (gid.xy + phase) % vec2<u32>(map_side);
    let packed_idx = w * h + selected_map * map_pixels + map_coord.y * map_side + map_coord.x;
    let packed = enhanced_data[packed_idx];
    let offset = vec2<i32>(i32(packed << 16u) >> 16, i32(packed) >> 16);
    if (length(vec2<f32>(offset)) > max(u.pt_floats.x, 2.0)) {
        pt_prev[idx] = own_res;
        return;
    }
    let q = vec2<i32>(gid.xy) + offset;
    if (q.x < 0 || q.x >= i32(w) || q.y < 0 || q.y >= i32(h)) {
        pt_prev[idx] = own_res;
        return;
    }
    let q_idx = u32(q.y) * w + u32(q.x);
    if (q_idx == idx) {
        pt_prev[idx] = own_res;
        return;
    }
    if (idx > q_idx) {
        return;
    }

    let q_res = pt_curr[q_idx];
    let p_pos = textureLoad(gb_pos_depth, vec2<i32>(gid.xy), 0);
    let p_nrm = textureLoad(gb_norm_rough, vec2<i32>(gid.xy), 0);
    let q_pos = textureLoad(gb_pos_depth, q, 0);
    let q_nrm = textureLoad(gb_norm_rough, q, 0);
    if (own_res.meta0.y <= 0.0 || q_res.meta0.y <= 0.0
        || !pt_surface_similar_pre(p_pos, p_nrm, q)
        || !pt_surface_similar_pre(q_pos, q_nrm, vec2<i32>(gid.xy))) {
        pt_prev[idx] = own_res;
        pt_prev[q_idx] = q_res;
        return;
    }

    let ph_p = primary_hits[idx];
    let ph_q = primary_hits[q_idx];
    if (ph_p.world_pos_t.w < 0.0 || ph_q.world_pos_t.w < 0.0) {
        pt_prev[idx] = own_res;
        pt_prev[q_idx] = q_res;
        return;
    }
    let mat_p = unpack_material(ph_p.meta0.x, vec2<f32>(ph_p.geom_norm_u.w, ph_p.shad_norm_v.w));
    let mat_q = unpack_material(ph_q.meta0.x, vec2<f32>(ph_q.geom_norm_u.w, ph_q.shad_norm_v.w));
    if (pt_is_delta_primary(mat_p) || pt_is_delta_primary(mat_q)) {
        pt_prev[idx] = own_res;
        pt_prev[q_idx] = q_res;
        return;
    }

    let wo_p = safe_normalize(u.camera_pos.xyz - ph_p.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let wo_q = safe_normalize(u.camera_pos.xyz - ph_q.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let ev_q2p = pt_eval_shift_enhanced(ph_p, mat_p, wo_p, q_res);
    let ev_p2q = pt_eval_shift_enhanced(ph_q, mat_q, wo_q, own_res);

    let m_cap = f32(max(u.pt_params.w, 1u));
    var rng_p = pcg_seed(gid.xy, u.dims_frame.z, 0x2c1b3c6du ^ (map_id * 977u));
    var rng_q = pcg_seed(vec2<u32>(q), u.dims_frame.z, 0x2c1b3c6du ^ (map_id * 977u));

    let out_p = pt_combine_pairwise_mis(idx, own_res, q_res, ev_q2p, ev_p2q.shifted_target, m_cap, &rng_p);
    let out_q = pt_combine_pairwise_mis(q_idx, q_res, own_res, ev_p2q, ev_q2p.shifted_target, m_cap, &rng_q);
    pt_prev[idx] = out_p;
    pt_prev[q_idx] = out_q;
}

@compute @workgroup_size(64, 1, 1)
fn restir_pt_random_replay(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    let max_count = w * h;
    let active_count_value = min(atomicLoad(&replay_queue.active_count), max_count);
    if (gid.x >= active_count_value) {
        return;
    }
    let base = gid.x * 4u;
    let pixel_idx = replay_queue.replay_data[base];
    if (pixel_idx >= max_count) {
        return;
    }
    let px = vec2<u32>(pixel_idx % w, pixel_idx / w);
    let ph = primary_hits[pixel_idx];
    let seed = replay_queue.replay_data[base + 1u];
    let replay = pt_replay_indirect(ph, seed);
    let replay_target = replay.prefix_rad_target.w;
    if (replay.rc_pos_valid.w <= 0.5 || replay_target <= 1e-10 || replay.meta0.w <= 0.0) {
        return;
    }

    var res = pt_prev[pixel_idx];
    let m_t = max(res.meta0.y, 1.0);
    let m_new = m_t + 1.0;
    let w_r = replay_target * replay.meta0.w;
    let w_sum = res.meta0.x + w_r;
    var rng = pcg_seed(px, u.dims_frame.z, 0xad90777du);
    if (w_sum > 0.0 && rand01(&rng) * w_sum < w_r) {
        pt_assign_replay_candidate(&res, replay, pixel_idx);
    }
    let v_r = clamp_radiance(replay.prefix_rad_target.xyz, u.pt_floats.y * 2.0);
    res.vector_weighted_sum = vec4<f32>((m_t * res.vector_weighted_sum.xyz + v_r) / m_new, 0.0);
    res.meta0.x = w_sum;
    res.meta0.y = m_new;
    pt_finalize(&res);
    pt_prev[pixel_idx] = res;
}

@compute @workgroup_size(8, 8, 1)
fn restir_pt_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h || u.pt_flags.x == 0u || u.history_flags.x == 0u) {
        return;
    }

    let px = gid.xy;
    let idx = px.y * w + px.x;
    let ph = primary_hits[idx];
    if (ph.world_pos_t.w < 0.0) {
        return;
    }

    let motion_data = textureLoad(gb_motion_inst, vec2<i32>(px), 0);
    var motion = motion_data.xy;
    let curr_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    var prev_uv = curr_uv - motion;
    if (prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0) {
        return;
    }

    var qx = clamp(vec2<i32>(prev_uv * vec2<f32>(f32(w), f32(h))), vec2<i32>(0), vec2<i32>(i32(w) - 1, i32(h) - 1));
    if (!pt_surface_similar_temporal(vec2<i32>(px), qx)) {
        if (u.pt_params.z != 4u) { return; }
        motion = motion_data.zw;
        prev_uv = curr_uv - motion;
        if (prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0) { return; }
        qx = clamp(vec2<i32>(prev_uv * vec2<f32>(f32(w), f32(h))), vec2<i32>(0), vec2<i32>(i32(w) - 1, i32(h) - 1));
        if (!pt_surface_similar_temporal(vec2<i32>(px), qx)) { return; }
    }

    let prev_idx = u32(qx.y) * w + u32(qx.x);
    let prev_res = pt_prev[prev_idx];
    if (prev_res.meta0.y <= 0.0 || prev_res.meta0.w <= 0.0) {
        return;
    }

    var m_cap = f32(max(u.pt_params.w, 1u));
    if (u.pt_params.z == 4u) {
        let duplication_confidence = clamp(bitcast<f32>(enhanced_data[prev_idx]), 0.0, 1.0);
        m_cap = mix(m_cap, 1.0, pow(duplication_confidence, 0.1));
    }
    let cand_m = min(prev_res.meta0.y, m_cap);

    var res = pt_curr[idx];
    let uv1 = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat1 = unpack_material(ph.meta0.x, uv1);
    let wo1 = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let n_eff1 = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo1) >= 0.0);
    let shad_eff1 = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo1) >= 0.0);
    let frame1 = make_shading_frame(shad_eff1, ph.tangent.xyz);
    let wo_l1 = vec3<f32>(dot(wo1, frame1[0]), dot(wo1, frame1[1]), dot(wo1, frame1[2]));
    let probs1 = disney_lobe_weights(mat1);
    let alphas1 = disney_aniso_alphas(mat1.roughness, mat1.anisotropic);
    let eta1 = select(mat1.ior, 1.0 / mat1.ior, ph.meta0.w != 0u);
    var rng = pcg_seed(px, u.dims_frame.z, 631u);

    if (u.pt_params.z == 4u) {
        if (pt_is_delta_primary(mat1)) {
            return;
        }
        let ev = pt_eval_shift_enhanced(ph, mat1, wo1, prev_res);
        let m_t = max(res.meta0.y, 1.0);
        let v_t = res.vector_weighted_sum.xyz;
        if (ev.valid) {
            let w_t = res.prefix_rad_target.w * res.meta0.w * m_t;
            let w_s = ev.shifted_target * prev_res.meta0.w * cand_m;
            let m_new = m_t + cand_m;
            let w_sum = w_t + w_s;
            if (w_sum > 0.0 && rand01(&rng) * w_sum < w_s) {
                pt_assign_shifted_candidate(&res, prev_res, ev, idx);
            }
            let v_s = clamp_radiance(ev.shifted_rgb * prev_res.meta0.w, u.pt_floats.y * 2.0);
            res.vector_weighted_sum = vec4<f32>((m_t * v_t + cand_m * v_s) / m_new, 0.0);
            res.meta0.x = w_sum;
            res.meta0.y = m_new;
            pt_finalize(&res);
            pt_curr[idx] = res;
        } else if (prev_res.rc_pos_valid.w > 0.5 && prev_res.rc_pos_valid.w < 1.5) {
            let replay = pt_replay_indirect(ph, prev_res.sample_identity.x);
            let replay_target = replay.prefix_rad_target.w;
            if (replay.rc_pos_valid.w > 0.5 && replay_target > 1e-10 && replay.meta0.w > 0.0) {
                let w_t = res.prefix_rad_target.w * res.meta0.w * m_t;
                let w_r = replay_target * replay.meta0.w;
                let m_new = m_t + 1.0;
                let w_sum = w_t + w_r;
                if (w_sum > 0.0 && rand01(&rng) * w_sum < w_r) {
                    pt_assign_replay_candidate(&res, replay, idx);
                }
                let v_r = clamp_radiance(replay.prefix_rad_target.xyz, u.pt_floats.y * 2.0);
                res.vector_weighted_sum = vec4<f32>((m_t * v_t + v_r) / m_new, 0.0);
                res.meta0.x = w_sum;
                res.meta0.y = m_new;
                pt_finalize(&res);
                pt_curr[idx] = res;
            }
        }
        return;
    }

    var valid_sample = false;
    var shifted_target = 0.0;
    var candidate_jacobian = 0.0;
    let _accepted = shift_and_merge_pt(ph, mat1, wo1, n_eff1, shad_eff1, frame1, wo_l1, probs1, alphas1, eta1, &res, prev_res, cand_m, true, &valid_sample, &shifted_target, &candidate_jacobian, &rng);
    pt_finalize(&res);
    if (res.meta0.w > 0.0) { res.sample_identity.w = idx + 1u; }
    pt_curr[idx] = res;
}

@compute @workgroup_size(8, 8, 1)
fn restir_pt_spatial_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = gid.xy;
    let idx = px.y * w + px.x;
    let ph = primary_hits[idx];

    if (ph.world_pos_t.w < 0.0) {
        let sky_dir = safe_normalize(ph.world_pos_t.xyz, u.camera_forward.xyz);
        textureStore(raw_radiance, vec2<i32>(px), vec4<f32>(eval_sky(sky_dir, true), 1.0));
        pt_prev[idx] = pt_curr[idx];
        return;
    }

    var res = pt_curr[idx];
    let uv1 = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat1 = unpack_material(ph.meta0.x, uv1);
    let wo1 = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let n_eff1 = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo1) >= 0.0);
    let shad_eff1 = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo1) >= 0.0);
    let frame1 = make_shading_frame(shad_eff1, ph.tangent.xyz);
    let wo_l1 = vec3<f32>(dot(wo1, frame1[0]), dot(wo1, frame1[1]), dot(wo1, frame1[2]));
    let probs1 = disney_lobe_weights(mat1);
    let alphas1 = disney_aniso_alphas(mat1.roughness, mat1.anisotropic);
    let eta1 = select(mat1.ior, 1.0 / mat1.ior, ph.meta0.w != 0u);
    var rng = pcg_seed(px, u.dims_frame.z, 743u);

    if (u.pt_flags.y != 0u && u.pt_flags.z > 0u && u.pt_params.z != 4u && !pt_is_delta_primary(mat1)) {
        let pd0 = textureLoad(gb_pos_depth, vec2<i32>(px), 0);
        let nr0 = textureLoad(gb_norm_rough, vec2<i32>(px), 0);
        let taps = min(u.pt_flags.z, 12u);
        let radius = max(u.pt_floats.x, 2.0);
        let m_cap = f32(max(u.pt_params.w, 1u));
        var winner_from_neighbor = false;
        for (var t = 0u; t < taps; t = t + 1u) {
            let u2 = rand2(&rng);
            let r = radius * sqrt(u2.x);
            let ang = TWO_PI * u2.y;
            let qx = vec2<i32>(
                i32(round(f32(px.x) + r * cos(ang))),
                i32(round(f32(px.y) + r * sin(ang)))
            );
            if (qx.x < 0 || qx.x >= i32(w) || qx.y < 0 || qx.y >= i32(h)) {
                continue;
            }
            if (!pt_surface_similar_pre(pd0, nr0, qx)) {
                continue;
            }
            let q_idx = u32(qx.y) * w + u32(qx.x);
            let q_res = pt_curr[q_idx];
            if (q_res.meta0.y <= 0.0 || q_res.meta0.w <= 0.0) {
                continue;
            }
            let q_ph = primary_hits[q_idx];
            let cand_m = min(q_res.meta0.y, m_cap);
            var valid_sample = false;
            var shifted_target = 0.0;
            var candidate_jacobian = 0.0;
            if (shift_and_merge_pt(ph, mat1, wo1, n_eff1, shad_eff1, frame1, wo_l1, probs1, alphas1, eta1, &res, q_res, cand_m, true, &valid_sample, &shifted_target, &candidate_jacobian, &rng)) {
                winner_from_neighbor = true;
            }
        }
        pt_finalize(&res);
        let need_vis = u.pt_params.z == 4u || winner_from_neighbor || (u.pt_flags.x != 0u && u.history_flags.x != 0u);
        if (need_vis && res.rc_pos_valid.w > 0.5 && res.rc_pos_valid.w < 1.5 && res.meta0.w > 0.0) {
            let to_rc = res.rc_pos_valid.xyz - ph.world_pos_t.xyz;
            let d_win = length(to_rc);
            if (d_win > 0.03 && trace_shadow_ray(ph.world_pos_t.xyz + n_eff1 * 1e-3, to_rc / d_win, d_win - 2e-3)) {
                res.rc_pos_valid.w = 0.0;
                res.meta0.x = 0.0;
                res.meta0.w = 0.0;
            }
        }
    }

    if (u.pt_params.z == 4u) {
        pt_finalize(&res);
        if (res.rc_pos_valid.w > 0.5 && res.rc_pos_valid.w < 1.5 && res.rc_depth.x <= 1u && res.meta0.w > 0.0) {
            let to_rc = res.rc_pos_valid.xyz - ph.world_pos_t.xyz;
            let d_win = length(to_rc);
            if (d_win > 0.03 && trace_shadow_ray(ph.world_pos_t.xyz + n_eff1 * 1e-3, to_rc / d_win, d_win - 2e-3)) {
                res.rc_pos_valid.w = 0.0;
                res.meta0.x = 0.0;
                res.meta0.w = 0.0;
            }
        }
    }

    pt_prev[idx] = res;

    var total = res.prefix_rad_target.xyz;
    if (u.pt_params.z == 4u) {
        total += res.vector_weighted_sum.xyz;
    } else if (res.rc_pos_valid.w > 0.5 && res.meta0.w > 0.0) {
        let wi = safe_normalize(res.rc_pos_valid.xyz - ph.world_pos_t.xyz, shad_eff1);
        let ndotl = max(dot(shad_eff1, wi), 0.0);
        if (ndotl > 0.0) {
            let ev = eval_disney_bsdf_local(mat1, shad_eff1, frame1, wo1, wi, wo_l1, probs1, alphas1, eta1);
            total += ev.f * ndotl * res.rc_radiance_cos.xyz * res.meta0.w;
        }
    }

    let final_rad = clamp_radiance(total, u.pt_floats.y);
    textureStore(raw_radiance, vec2<i32>(px), vec4<f32>(final_rad, 1.0));
}
