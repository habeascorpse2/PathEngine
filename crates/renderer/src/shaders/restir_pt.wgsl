// ReSTIR Path Tracing (Lin et al., SIGGRAPH 2022) with Reconnection Shift Mapping.

struct PathReservoir {
    rc_pos_valid: vec4<f32>,     // xyz = reconnection vertex pos, w > 0 if valid RCV
    rc_norm_dist: vec4<f32>,     // xyz = reconnection vertex normal, w = dist to primary
    rc_radiance_cos: vec4<f32>,  // xyz = incoming radiance at RCV, w = abs(dot(rc_norm, -wi))
    prefix_rad_target: vec4<f32>,// xyz = prefix radiance at primary, w = target_p
    meta0: vec4<f32>,             // weight_sum, m_count_f32, rc_roughness, W
};

@group(1) @binding(0) var<storage, read> primary_hits: array<PrimaryHit>;
@group(1) @binding(1) var<storage, read_write> pt_curr: array<PathReservoir>;
@group(1) @binding(2) var<storage, read_write> pt_prev: array<PathReservoir>;
@group(1) @binding(3) var gb_pos_depth: texture_2d<f32>;
@group(1) @binding(4) var gb_norm_rough: texture_2d<f32>;
@group(1) @binding(5) var gb_albedo_metal: texture_2d<f32>;
@group(1) @binding(6) var gb_motion_inst: texture_2d<f32>;
@group(1) @binding(7) var raw_radiance: texture_storage_2d<rgba32float, write>;

fn pt_surface_similar(px: vec2<i32>, qx: vec2<i32>) -> bool {
    let pd0 = textureLoad(gb_pos_depth, px, 0);
    let pd1 = textureLoad(gb_pos_depth, qx, 0);
    if (pd0.w < 0.0 || pd1.w < 0.0) {
        return false;
    }
    if (abs(pd0.w - pd1.w) / max(pd0.w, 1e-4) > 0.10) {
        return false;
    }
    let nr0 = textureLoad(gb_norm_rough, px, 0);
    let nr1 = textureLoad(gb_norm_rough, qx, 0);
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

fn pt_trace_delta_suffix(ph: PrimaryHit, mat1: UnpackedMaterial, wo1: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let max_bounces = max(u.pt_params.x, 1u);
    let use_rr = u.sky_dof.w > 0.5;
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);

    var pos = ph.world_pos_t.xyz;
    var geom_n = ph.geom_norm_u.xyz;
    var shad_n = ph.shad_norm_v.xyz;
    var tangent = ph.tangent.xyz;
    var mat = mat1;
    var front_face = ph.meta0.w != 0u;
    var wo = wo1;

    var radiance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    var prev_pdf = 1.0;
    var prev_delta = true;

    for (var b = 0u; b < max_bounces; b = b + 1u) {
        if (b > 0u && mat.transmission < 0.99) {
            radiance = radiance + throughput * eval_nee_direct(pos, geom_n, shad_n, tangent, wo, mat, front_face, rng);
        }

        let samp = sample_disney_bsdf(mat, shad_n, tangent, wo, front_face, rng);
        if (samp.pdf <= 1e-6 || max(samp.weight.x, max(samp.weight.y, samp.weight.z)) <= 0.0) {
            break;
        }
        throughput = throughput * samp.weight;
        if (!is_finite_vec3(throughput)) {
            break;
        }
        if (use_rr && b >= 2u) {
            let p_rr = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
            if (rand01(rng) > p_rr) {
                break;
            }
            throughput = throughput / p_rr;
        }

        let n_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
        let osign = select(-1.0, 1.0, dot(samp.wi, n_eff) >= 0.0);
        let hit = trace_closest_ray(pos + n_eff * (osign * 1e-3), samp.wi, 1e20);
        prev_pdf = samp.pdf;
        prev_delta = samp.is_delta;

        if (hit.t < 0.0) {
            if (prev_delta) {
                radiance = radiance + throughput * eval_sky(samp.wi, true);
            } else {
                let sky_rad = eval_sky(samp.wi, false);
                let pdf_sky = max(dot(shad_n, samp.wi), 0.0) * INV_PI;
                radiance = radiance + throughput * sky_rad * power_heuristic(prev_pdf, pdf_sky);
                if (sun_intensity > 0.0 && dot(samp.wi, sun_dir) >= COS_SUN_ANGLE) {
                    let pdf_sun = 1.0 / SUN_SOLID_ANGLE;
                    let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity * pdf_sun);
                    radiance = radiance + throughput * sun_rad * power_heuristic(prev_pdf, pdf_sun);
                }
            }
            break;
        }

        let next_mat = unpack_material(hit.material_id, hit.uv);
        if (luminance(next_mat.emission) > 0.0) {
            if (prev_delta) {
                radiance = radiance + throughput * next_mat.emission;
            } else {
                let cos_em = abs(dot(hit.geom_normal, -samp.wi));
                let pdf_em = emissive_hit_pdf_solid(next_mat.emission, hit.t, cos_em);
                radiance = radiance + throughput * next_mat.emission * power_heuristic(prev_pdf, pdf_em);
            }
        }

        pos = hit.world_pos;
        geom_n = hit.geom_normal;
        shad_n = hit.shad_normal;
        tangent = hit.tangent.xyz;
        mat = next_mat;
        front_face = hit.front_face != 0u;
        wo = -samp.wi;
    }

    return radiance;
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

    if (ph.world_pos_t.w < 0.0) {
        pt_curr[idx] = res;
        return;
    }

    var rng = pcg_seed(px, u.dims_frame.z, 521u);
    let uv1 = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat1 = unpack_material(ph.meta0.x, uv1);
    let wo1 = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let n_eff1 = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo1) >= 0.0);
    let shad_eff1 = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo1) >= 0.0);

    let spp = clamp(u.pt_params.y, 1u, 16u);
    var prefix_acc = vec3<f32>(0.0);

    if (pt_is_delta_primary(mat1) || u.pt_params.x <= 1u) {
        for (var s = 0u; s < spp; s = s + 1u) {
            var sample_rad = mat1.emission;
            if (mat1.transmission < 0.99) {
                sample_rad = sample_rad + eval_nee_direct(
                    ph.world_pos_t.xyz, ph.geom_norm_u.xyz, ph.shad_norm_v.xyz, ph.tangent.xyz,
                    wo1, mat1, ph.meta0.w != 0u, &rng
                );
            }
            if (u.pt_params.x >= 1u) {
                sample_rad = sample_rad + pt_trace_delta_suffix(ph, mat1, wo1, &rng);
            }
            prefix_acc = prefix_acc + clamp_radiance(sample_rad, u.pt_floats.y);
        }
        res.prefix_rad_target = vec4<f32>(prefix_acc / f32(spp), 0.0);
        res.meta0.y = f32(spp);
        pt_curr[idx] = res;
        return;
    }

    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    let max_bounces = max(u.pt_params.x, 1u);
    let use_rr = u.sky_dof.w > 0.5;

    var w_sum = 0.0;
    var m_count = 0.0;
    for (var s = 0u; s < spp; s = s + 1u) {
        var sample_prefix = mat1.emission;
        if (mat1.transmission < 0.99) {
            sample_prefix = sample_prefix + eval_nee_direct(
                ph.world_pos_t.xyz, ph.geom_norm_u.xyz, ph.shad_norm_v.xyz, ph.tangent.xyz,
                wo1, mat1, ph.meta0.w != 0u, &rng
            );
        }

        // Bounce 1 from primary hit -> potential Reconnection Vertex (RCV)
        let samp1 = sample_disney_bsdf(mat1, ph.shad_norm_v.xyz, ph.tangent.xyz, wo1, ph.meta0.w != 0u, &rng);
        if (samp1.pdf <= 1e-6 || max(samp1.weight.x, max(samp1.weight.y, samp1.weight.z)) <= 0.0) {
            prefix_acc = prefix_acc + clamp_radiance(sample_prefix, u.pt_floats.y);
            m_count = m_count + 1.0;
            continue;
        }

        let osign1 = select(-1.0, 1.0, dot(samp1.wi, n_eff1) >= 0.0);
        let hit2 = trace_closest_ray(ph.world_pos_t.xyz + n_eff1 * (osign1 * 1e-3), samp1.wi, 1e20);

        if (hit2.t < 0.0) {
            // Missed to sky at bounce 1: fold MIS sky+sun into prefix
            if (samp1.is_delta) {
                sample_prefix = sample_prefix + samp1.weight * eval_sky(samp1.wi, true);
            } else {
                let sky_rad = eval_sky(samp1.wi, false);
                let pdf_sky = max(dot(shad_eff1, samp1.wi), 0.0) * INV_PI;
                sample_prefix = sample_prefix + samp1.weight * sky_rad * power_heuristic(samp1.pdf, pdf_sky);
                if (sun_intensity > 0.0 && dot(samp1.wi, sun_dir) >= COS_SUN_ANGLE) {
                    let pdf_sun = 1.0 / SUN_SOLID_ANGLE;
                    let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity * pdf_sun);
                    sample_prefix = sample_prefix + samp1.weight * sun_rad * power_heuristic(samp1.pdf, pdf_sun);
                }
            }
            prefix_acc = prefix_acc + clamp_radiance(sample_prefix, u.pt_floats.y);
            m_count = m_count + 1.0;
            continue;
        }

        prefix_acc = prefix_acc + clamp_radiance(sample_prefix, u.pt_floats.y);

        // Record Reconnection Vertex at hit2 and gather suffix radiance from RCV onward
        let rc_pos = hit2.world_pos;
        let rc_norm = hit2.geom_normal;
        let rc_dist = length(rc_pos - ph.world_pos_t.xyz);
        let rc_cos = abs(dot(rc_norm, -samp1.wi));
        let h2_mat = unpack_material(hit2.material_id, hit2.uv);

        var rc_rad = vec3<f32>(0.0);
        if (luminance(h2_mat.emission) > 0.0) {
            if (samp1.is_delta) {
                rc_rad = rc_rad + h2_mat.emission;
            } else {
                let pdf_em = emissive_hit_pdf_solid(h2_mat.emission, hit2.t, rc_cos);
                rc_rad = rc_rad + h2_mat.emission * power_heuristic(samp1.pdf, pdf_em);
            }
        }

        // Multi-bounce suffix starting at hit2
        var pos = hit2.world_pos;
        var geom_n = hit2.geom_normal;
        var shad_n = hit2.shad_normal;
        var tangent = hit2.tangent.xyz;
        var mat = h2_mat;
        var front_face = hit2.front_face != 0u;
        var wo = -samp1.wi;
        var throughput = vec3<f32>(1.0);

        for (var b = 1u; b < max_bounces; b = b + 1u) {
            if (mat.transmission < 0.99) {
                rc_rad = rc_rad + throughput * eval_nee_direct(pos, geom_n, shad_n, tangent, wo, mat, front_face, &rng);
            }

            let samp = sample_disney_bsdf(mat, shad_n, tangent, wo, front_face, &rng);
            if (samp.pdf <= 1e-6 || max(samp.weight.x, max(samp.weight.y, samp.weight.z)) <= 0.0) {
                break;
            }
            throughput = throughput * samp.weight;
            if (!is_finite_vec3(throughput)) {
                break;
            }
            if (use_rr && b >= 2u) {
                let p_rr = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
                if (rand01(&rng) > p_rr) {
                    break;
                }
                throughput = throughput / p_rr;
            }

            let bn_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
            let osign = select(-1.0, 1.0, dot(samp.wi, bn_eff) >= 0.0);
            let nhit = trace_closest_ray(pos + bn_eff * (osign * 1e-3), samp.wi, 1e20);
            if (nhit.t < 0.0) {
                if (samp.is_delta) {
                    rc_rad = rc_rad + throughput * eval_sky(samp.wi, true);
                } else {
                    let sky_rad = eval_sky(samp.wi, false);
                    let pdf_sky = max(dot(shad_n, samp.wi), 0.0) * INV_PI;
                    rc_rad = rc_rad + throughput * sky_rad * power_heuristic(samp.pdf, pdf_sky);
                    if (sun_intensity > 0.0 && dot(samp.wi, sun_dir) >= COS_SUN_ANGLE) {
                        let pdf_sun = 1.0 / SUN_SOLID_ANGLE;
                        let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity * pdf_sun);
                        rc_rad = rc_rad + throughput * sun_rad * power_heuristic(samp.pdf, pdf_sun);
                    }
                }
                break;
            }

            let nmat = unpack_material(nhit.material_id, nhit.uv);
            if (luminance(nmat.emission) > 0.0) {
                if (samp.is_delta) {
                    rc_rad = rc_rad + throughput * nmat.emission;
                } else {
                    let cos_em = abs(dot(nhit.geom_normal, -samp.wi));
                    let pdf_em = emissive_hit_pdf_solid(nmat.emission, nhit.t, cos_em);
                    rc_rad = rc_rad + throughput * nmat.emission * power_heuristic(samp.pdf, pdf_em);
                }
            }

            pos = nhit.world_pos;
            geom_n = nhit.geom_normal;
            shad_n = nhit.shad_normal;
            tangent = nhit.tangent.xyz;
            mat = nmat;
            front_face = nhit.front_face != 0u;
            wo = -samp.wi;
        }

        rc_rad = clamp_radiance(rc_rad, u.pt_floats.y * 2.0);
        let ev1 = eval_disney_bsdf(mat1, shad_eff1, ph.tangent.xyz, wo1, samp1.wi, ph.meta0.w != 0u);
        let f1_cos = ev1.f * max(dot(shad_eff1, samp1.wi), 0.0);
        let target_p = luminance(f1_cos * rc_rad);
        let w_cand = select(0.0, target_p / samp1.pdf, samp1.pdf > 1e-6 && target_p > 0.0);

        w_sum = w_sum + w_cand;
        m_count = m_count + 1.0;
        if (w_sum > 0.0 && rand01(&rng) * w_sum <= w_cand) {
            res.rc_pos_valid = vec4<f32>(rc_pos, 1.0);
            res.rc_norm_dist = vec4<f32>(rc_norm, rc_dist);
            res.rc_radiance_cos = vec4<f32>(rc_rad, rc_cos);
            res.prefix_rad_target.w = target_p;
            res.meta0.z = h2_mat.roughness;
        }
    }

    let final_target = res.prefix_rad_target.w;
    let big_w = select(0.0, w_sum / (m_count * final_target), m_count > 0.0 && final_target > 1e-10);
    res.prefix_rad_target = vec4<f32>(prefix_acc / f32(spp), final_target);
    res.meta0.x = w_sum;
    res.meta0.y = m_count;
    res.meta0.w = big_w;
    pt_curr[idx] = res;
}

fn shift_and_merge_pt(
    ph: PrimaryHit,
    mat1: UnpackedMaterial,
    wo1: vec3<f32>,
    res: ptr<function, PathReservoir>,
    cand: PathReservoir,
    cand_m: f32,
    rng: ptr<function, u32>
) {
    let m_new = (*res).meta0.y + cand_m;
    (*res).meta0.y = m_new;

    if (cand.rc_pos_valid.w <= 0.5 || cand.meta0.w <= 0.0 || pt_is_delta_primary(mat1)) {
        return;
    }

    let n_eff1 = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo1) >= 0.0);
    let shad_eff1 = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo1) >= 0.0);

    let to_rc = cand.rc_pos_valid.xyz - ph.world_pos_t.xyz;
    let d_curr = length(to_rc);
    if (d_curr < 1e-3) {
        return;
    }
    let wi_curr = to_rc / d_curr;
    let ndotl = dot(shad_eff1, wi_curr);
    if (ndotl <= 0.0 || dot(n_eff1, wi_curr) <= 0.0) {
        return;
    }

    let cos_rc_curr = abs(dot(cand.rc_norm_dist.xyz, -wi_curr));
    if (cos_rc_curr <= 1e-4) {
        return;
    }

    let ev = eval_disney_bsdf(mat1, shad_eff1, ph.tangent.xyz, wo1, wi_curr, ph.meta0.w != 0u);
    if (ev.pdf <= 1e-6) {
        return;
    }

    // Reconnection visibility check
    if (trace_shadow_ray(ph.world_pos_t.xyz + n_eff1 * 1e-3, wi_curr, d_curr - 2e-3)) {
        return;
    }

    let d_prev = max(cand.rc_norm_dist.w, 1e-3);
    let cos_prev = max(cand.rc_radiance_cos.w, 1e-3);
    let jacobian = clamp((cos_rc_curr / cos_prev) * ((d_prev * d_prev) / (d_curr * d_curr)), 0.0, 10.0);

    let target_no_jac = luminance(ev.f * ndotl * cand.rc_radiance_cos.xyz);
    let shifted_target = target_no_jac * jacobian;
    let weight = shifted_target * cand.meta0.w * cand_m;

    let w_sum = (*res).meta0.x + max(weight, 0.0);
    (*res).meta0.x = w_sum;
    if (w_sum > 0.0 && rand01(rng) * w_sum < weight) {
        (*res).rc_pos_valid = cand.rc_pos_valid;
        (*res).rc_norm_dist = vec4<f32>(cand.rc_norm_dist.xyz, d_curr);
        (*res).rc_radiance_cos = vec4<f32>(cand.rc_radiance_cos.xyz, cos_rc_curr);
        (*res).prefix_rad_target.w = target_no_jac;
        (*res).meta0.z = cand.meta0.z;
    }
}

fn pt_finalize(res: ptr<function, PathReservoir>) {
    let denom = (*res).meta0.y * (*res).prefix_rad_target.w;
    (*res).meta0.w = select(0.0, (*res).meta0.x / denom, denom > 1e-10);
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

    let motion = textureLoad(gb_motion_inst, vec2<i32>(px), 0).xy;
    let curr_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    let prev_uv = curr_uv - motion;
    if (prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0) {
        return;
    }

    let qx = clamp(vec2<i32>(prev_uv * vec2<f32>(f32(w), f32(h))), vec2<i32>(0), vec2<i32>(i32(w) - 1, i32(h) - 1));
    if (!pt_surface_similar(vec2<i32>(px), qx)) {
        return;
    }

    let prev_idx = u32(qx.y) * w + u32(qx.x);
    let prev_res = pt_prev[prev_idx];
    if (prev_res.meta0.y <= 0.0) {
        return;
    }

    let m_cap = f32(max(u.pt_params.w, 1u));
    let cand_m = min(prev_res.meta0.y, m_cap);

    var res = pt_curr[idx];
    let uv1 = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat1 = unpack_material(ph.meta0.x, uv1);
    let wo1 = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    var rng = pcg_seed(px, u.dims_frame.z, 631u);

    shift_and_merge_pt(ph, mat1, wo1, &res, prev_res, cand_m, &rng);
    pt_finalize(&res);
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
    var rng = pcg_seed(px, u.dims_frame.z, 743u);

    if (u.pt_flags.y != 0u && u.pt_flags.z > 0u && !pt_is_delta_primary(mat1)) {
        let taps = min(u.pt_flags.z, 12u);
        let radius = max(u.pt_floats.x, 2.0);
        let m_cap = f32(max(u.pt_params.w, 1u));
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
            if (!pt_surface_similar(vec2<i32>(px), qx)) {
                continue;
            }
            let q_idx = u32(qx.y) * w + u32(qx.x);
            let q_res = pt_curr[q_idx];
            if (q_res.meta0.y <= 0.0) {
                continue;
            }
            shift_and_merge_pt(ph, mat1, wo1, &res, q_res, min(q_res.meta0.y, m_cap), &rng);
        }
        pt_finalize(&res);
    }

    pt_prev[idx] = res;

    var total = res.prefix_rad_target.xyz;
    if (res.rc_pos_valid.w > 0.5 && res.meta0.w > 0.0) {
        let shad_eff1 = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo1) >= 0.0);
        let wi = safe_normalize(res.rc_pos_valid.xyz - ph.world_pos_t.xyz, shad_eff1);
        let ndotl = max(dot(shad_eff1, wi), 0.0);
        if (ndotl > 0.0) {
            let ev = eval_disney_bsdf(mat1, shad_eff1, ph.tangent.xyz, wo1, wi, ph.meta0.w != 0u);
            total = total + (ev.f * ndotl * res.rc_radiance_cos.xyz) * res.meta0.w;
        }
    }

    let final_rad = clamp_radiance(total, u.pt_floats.y);
    textureStore(raw_radiance, vec2<i32>(px), vec4<f32>(final_rad, 1.0));
}
