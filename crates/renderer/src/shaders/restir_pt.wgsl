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

fn pt_is_delta_primary(mat: UnpackedMaterial) -> bool {
    return mat.transmission > 0.5 || (mat.roughness < 0.06 && (mat.metallic > 0.8 || mat.clearcoat > 0.5));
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
    let is_delta_or_1b = pt_is_delta_primary(mat1) || u.pt_params.x <= 1u;

    let spp = clamp(u.pt_params.y, 1u, 16u);
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    let max_bounces = max(u.pt_params.x, 1u);
    let use_rr = u.sky_dof.w > 0.5;
    let p_suf = suffix_nee_probs();

    var prefix_acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    var m_count = 0.0;

    for (var s = 0u; s < spp; s = s + 1u) {
        var sample_prefix = mat1.emission;
        var p_em_primary = 0.0;
        if (mat1.transmission < 0.99) {
            sample_prefix = sample_prefix + eval_nee_primary_ris(
                ph.world_pos_t.xyz, ph.geom_norm_u.xyz, ph.shad_norm_v.xyz, ph.tangent.xyz,
                wo1, mat1, ph.meta0.w != 0u, &p_em_primary, &rng
            );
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
        var samp1_pdf = 0.0;
        var f1_cos = vec3<f32>(0.0);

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
                // Suffix throughput starts at 1.0 from RCV onward.
            } else {
                throughput = throughput * samp.weight;
                if (!is_finite_vec3(throughput)) {
                    break;
                }
                if (use_rr && b >= 1u) {
                    let p_rr = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
                    if (rand01(&rng) > p_rr) {
                        break;
                    }
                    throughput = throughput / p_rr;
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
                        let p_sun_mis = select(p_suf.x, 1.0, b == 0u);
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

            if (b == 0u && !is_delta_or_1b) {
                has_rcv = true;
                rc_pos = hit.world_pos;
                rc_norm = hit.geom_normal;
                rc_dist = length(rc_pos - ph.world_pos_t.xyz);
                rc_cos = cos_hit;
                rc_rough = nmat.roughness;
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
        m_count = m_count + 1.0;

        if (has_rcv) {
            rc_rad = clamp_radiance(rc_rad, u.pt_floats.y * 2.0);
            let target_p = luminance(f1_cos * rc_rad);
            let w_cand = select(0.0, target_p / samp1_pdf, samp1_pdf > 1e-6 && target_p > 0.0);
            w_sum = w_sum + w_cand;
            if (w_sum > 0.0 && rand01(&rng) * w_sum <= w_cand) {
                res.rc_pos_valid = vec4<f32>(rc_pos, 1.0);
                res.rc_norm_dist = vec4<f32>(rc_norm, rc_dist);
                res.rc_radiance_cos = vec4<f32>(rc_rad, rc_cos);
                res.prefix_rad_target.w = target_p;
                res.meta0.z = rc_rough;
            }
        }
    }

    if (is_delta_or_1b) {
        res.prefix_rad_target = vec4<f32>(prefix_acc / f32(spp), 0.0);
        res.meta0.y = f32(spp);
        pt_curr[idx] = res;
        return;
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
    rng: ptr<function, u32>
) -> bool {
    let m_new = (*res).meta0.y + cand_m;
    (*res).meta0.y = m_new;

    if (cand.rc_pos_valid.w <= 0.5 || cand.meta0.w <= 0.0 || pt_is_delta_primary(mat1)) {
        return false;
    }
    if (dot(cand.rc_radiance_cos.xyz, vec3<f32>(1.0)) <= 1e-7) {
        return false;
    }

    let to_rc = cand.rc_pos_valid.xyz - ph.world_pos_t.xyz;
    let d_curr = length(to_rc);
    if (d_curr < 0.03) {
        return false;
    }
    let wi_curr = to_rc / d_curr;
    let ndotl = dot(shad_eff1, wi_curr);
    if (ndotl <= 0.0 || dot(n_eff1, wi_curr) <= 0.0) {
        return false;
    }

    let cos_rc_curr = abs(dot(cand.rc_norm_dist.xyz, -wi_curr));
    if (cos_rc_curr <= 1e-4) {
        return false;
    }

    let ev = eval_disney_bsdf_local(mat1, shad_eff1, frame1, wo1, wi_curr, wo_l1, probs1, alphas1, eta1);
    if (ev.pdf <= 1e-6) {
        return false;
    }

    let d_prev = max(cand.rc_norm_dist.w, 0.03);
    let cos_prev = max(cand.rc_radiance_cos.w, 1e-3);
    let jacobian = clamp((cos_rc_curr / cos_prev) * ((d_prev * d_prev) / (d_curr * d_curr)), 0.0, 4.0);
    let target_no_jac = luminance(ev.f * ndotl * cand.rc_radiance_cos.xyz);
    let shifted_target = target_no_jac * jacobian;
    let weight = shifted_target * cand.meta0.w * cand_m;
    if (weight <= 1e-10) {
        return false;
    }

    if (check_vis && trace_shadow_ray(ph.world_pos_t.xyz + n_eff1 * 1e-3, wi_curr, d_curr - 2e-3)) {
        return false;
    }

    let w_sum = (*res).meta0.x + max(weight, 0.0);
    (*res).meta0.x = w_sum;
    if (w_sum > 0.0 && rand01(rng) * w_sum < weight) {
        (*res).rc_pos_valid = cand.rc_pos_valid;
        (*res).rc_norm_dist = vec4<f32>(cand.rc_norm_dist.xyz, d_curr);
        (*res).rc_radiance_cos = vec4<f32>(cand.rc_radiance_cos.xyz, cos_rc_curr);
        (*res).prefix_rad_target.w = target_no_jac;
        (*res).meta0.z = cand.meta0.z;
        return true;
    }
    return false;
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
    let n_eff1 = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo1) >= 0.0);
    let shad_eff1 = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo1) >= 0.0);
    let frame1 = make_shading_frame(shad_eff1, ph.tangent.xyz);
    let wo_l1 = vec3<f32>(dot(wo1, frame1[0]), dot(wo1, frame1[1]), dot(wo1, frame1[2]));
    let probs1 = disney_lobe_weights(mat1);
    let alphas1 = disney_aniso_alphas(mat1.roughness, mat1.anisotropic);
    let eta1 = select(mat1.ior, 1.0 / mat1.ior, ph.meta0.w != 0u);
    var rng = pcg_seed(px, u.dims_frame.z, 631u);

    let _accepted = shift_and_merge_pt(ph, mat1, wo1, n_eff1, shad_eff1, frame1, wo_l1, probs1, alphas1, eta1, &res, prev_res, cand_m, true, &rng);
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
    let n_eff1 = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo1) >= 0.0);
    let shad_eff1 = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo1) >= 0.0);
    let frame1 = make_shading_frame(shad_eff1, ph.tangent.xyz);
    let wo_l1 = vec3<f32>(dot(wo1, frame1[0]), dot(wo1, frame1[1]), dot(wo1, frame1[2]));
    let probs1 = disney_lobe_weights(mat1);
    let alphas1 = disney_aniso_alphas(mat1.roughness, mat1.anisotropic);
    let eta1 = select(mat1.ior, 1.0 / mat1.ior, ph.meta0.w != 0u);
    var rng = pcg_seed(px, u.dims_frame.z, 743u);

    if (u.pt_flags.y != 0u && u.pt_flags.z > 0u && !pt_is_delta_primary(mat1)) {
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
            if (q_res.meta0.y <= 0.0) {
                continue;
            }
            if (shift_and_merge_pt(ph, mat1, wo1, n_eff1, shad_eff1, frame1, wo_l1, probs1, alphas1, eta1, &res, q_res, min(q_res.meta0.y, m_cap), false, &rng)) {
                winner_from_neighbor = true;
            }
        }
        pt_finalize(&res);
        if (winner_from_neighbor && res.rc_pos_valid.w > 0.5 && res.meta0.w > 0.0) {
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
    if (res.rc_pos_valid.w > 0.5 && res.meta0.w > 0.0) {
        let wi = safe_normalize(res.rc_pos_valid.xyz - ph.world_pos_t.xyz, shad_eff1);
        let ndotl = max(dot(shad_eff1, wi), 0.0);
        if (ndotl > 0.0) {
            let ev = eval_disney_bsdf_local(mat1, shad_eff1, frame1, wo1, wi, wo_l1, probs1, alphas1, eta1);
            total = total + (ev.f * ndotl * res.rc_radiance_cos.xyz) * res.meta0.w;
        }
    }

    let final_rad = clamp_radiance(total, u.pt_floats.y);
    textureStore(raw_radiance, vec2<i32>(px), vec4<f32>(final_rad, 1.0));
}
