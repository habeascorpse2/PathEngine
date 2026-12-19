// ReSTIR Direct Illumination (Initial RIS + Temporal Reuse + Spatial Reuse & Indirect GI).

struct DIReservoir {
    sample_pos_kind: vec4<f32>, // xyz = pos or dir, w = kind (0=Light, 1=EmTri, 2=Sun, 3=Sky)
    sample_norm_pdf: vec4<f32>, // xyz = light normal, w = source_pdf
    weight_m_target: vec4<f32>, // weight_sum, m_count, target_p, W
    meta0: vec4<u32>,            // light_or_tri_idx, valid, seed, _pad
};

@group(1) @binding(0) var<storage, read> primary_hits: array<PrimaryHit>;
@group(1) @binding(1) var<storage, read_write> di_curr: array<DIReservoir>;
@group(1) @binding(2) var<storage, read_write> di_prev: array<DIReservoir>;
@group(1) @binding(3) var gb_pos_depth: texture_2d<f32>;
@group(1) @binding(4) var gb_norm_rough: texture_2d<f32>;
@group(1) @binding(5) var gb_albedo_metal: texture_2d<f32>;
@group(1) @binding(6) var gb_motion_inst: texture_2d<f32>;
@group(1) @binding(7) var raw_radiance: texture_storage_2d<rgba32float, write>;
@group(1) @binding(8) var prev_gb_pos_depth: texture_2d<f32>;
@group(1) @binding(9) var prev_gb_norm_rough: texture_2d<f32>;

struct DiEval {
    radiance: vec3<f32>,
    target_p: f32,
    wi: vec3<f32>,
    max_dist: f32,
};

fn eval_di_candidate(
    ph: PrimaryHit,
    mat: UnpackedMaterial,
    wo: vec3<f32>,
    res: DIReservoir
) -> DiEval {
    var out: DiEval;
    out.radiance = vec3<f32>(0.0);
    out.target_p = 0.0;
    out.wi = vec3<f32>(0.0, 1.0, 0.0);
    out.max_dist = 0.0;

    if (res.meta0.y == 0u) {
        return out;
    }

    let pos = ph.world_pos_t.xyz;
    let geom_n = ph.geom_norm_u.xyz;
    let shad_n = ph.shad_norm_v.xyz;
    let tangent = ph.tangent.xyz;
    let front_face = ph.meta0.w != 0u;
    let n_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
    let shad_eff = select(-shad_n, shad_n, dot(shad_n, wo) >= 0.0);

    let kind = u32(res.sample_pos_kind.w + 0.5);
    var li_rad = vec3<f32>(0.0);

    if (kind == 2u) {
        // Sun
        let sun_intensity = max(u.sun_dir_elev.w, 0.0);
        if (sun_intensity <= 0.0) {
            return out;
        }
        let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
        out.wi = safe_normalize(res.sample_pos_kind.xyz, sun_dir);
        out.max_dist = 1e20;
        li_rad = sun_color_from_dir(sun_dir) * (sun_intensity / SUN_SOLID_ANGLE);
    } else if (kind == 3u) {
        // Sky
        if (u.sky_dof.x <= 0.0) {
            return out;
        }
        out.wi = safe_normalize(res.sample_pos_kind.xyz, shad_eff);
        out.max_dist = 1e20;
        li_rad = eval_sky(out.wi, false);
    } else if (kind == 0u) {
        // Analytic light
        if (res.meta0.x >= u.counts.y) {
            return out;
        }
        let light = lights[res.meta0.x];
        let lkind = u32(light.pos_kind.w + 0.5);
        let l_col = light.color_intensity.xyz * light.color_intensity.w;
        if (lkind == 3u) {
            out.wi = safe_normalize(-light.dir_range.xyz, vec3<f32>(0.0, 1.0, 0.0));
            out.max_dist = 1e20;
            li_rad = l_col;
        } else if (lkind == 0u || lkind == 1u) {
            let to_l = res.sample_pos_kind.xyz - pos;
            let dist2 = max(dot(to_l, to_l), 1e-5);
            let dist = sqrt(dist2);
            out.wi = to_l / dist;
            out.max_dist = dist - 1e-3;
            let range = max(light.dir_range.w, 0.01);
            let win = max(0.0, 1.0 - pow(dist / range, 4.0));
            var atten = (win * win) / dist2;
            if (lkind == 1u) {
                let cos_a = dot(-out.wi, safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0)));
                atten = atten * clamp((cos_a - light.extra.y) / max(light.extra.x - light.extra.y, 1e-4), 0.0, 1.0);
            }
            li_rad = l_col * atten;
        } else if (lkind == 2u) {
            let to_l = res.sample_pos_kind.xyz - pos;
            let dist2 = max(dot(to_l, to_l), 1e-5);
            let dist = sqrt(dist2);
            out.wi = to_l / dist;
            out.max_dist = dist - 1e-3;
            let fwd = safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0));
            let cos_l = max(dot(fwd, -out.wi), 0.0);
            let area = max(light.extra.z, 1e-5);
            li_rad = l_col * (cos_l * area / dist2);
        }
    } else if (kind == 1u) {
        // Emissive triangle
        if (res.meta0.x >= u.counts.z) {
            return out;
        }
        let em = emissive_tris[res.meta0.x];
        let to_l = res.sample_pos_kind.xyz - pos;
        let dist2 = max(dot(to_l, to_l), 1e-5);
        let dist = sqrt(dist2);
        out.wi = to_l / dist;
        out.max_dist = dist - 2e-3;
        let cos_em = abs(dot(res.sample_norm_pdf.xyz, -out.wi));
        li_rad = em.emission_pad.xyz * (cos_em / dist2);
    }

    let ndotl = dot(shad_eff, out.wi);
    if (ndotl <= 0.0 || dot(n_eff, out.wi) <= 0.0) {
        return out;
    }

    let ev = eval_disney_bsdf(mat, shad_eff, tangent, wo, out.wi, front_face);
    if (ev.pdf <= 1e-6) {
        return out;
    }

    out.radiance = clamp_radiance(ev.f * ndotl * li_rad, 0.0);
    out.target_p = luminance(out.radiance);
    return out;
}

fn di_update(
    res: ptr<function, DIReservoir>,
    cand: DIReservoir,
    weight: f32,
    new_target_p: f32,
    rng: ptr<function, u32>
) {
    let w_sum = (*res).weight_m_target.x + max(weight, 0.0);
    let m_new = (*res).weight_m_target.y + cand.weight_m_target.y;
    (*res).weight_m_target.x = w_sum;
    (*res).weight_m_target.y = m_new;
    if (w_sum > 0.0 && rand01(rng) * w_sum < weight) {
        (*res).sample_pos_kind = cand.sample_pos_kind;
        (*res).sample_norm_pdf = cand.sample_norm_pdf;
        (*res).weight_m_target.z = new_target_p;
        (*res).meta0.x = cand.meta0.x;
        (*res).meta0.y = cand.meta0.y;
    }
}

fn di_finalize(res: ptr<function, DIReservoir>) {
    let denom = (*res).weight_m_target.y * (*res).weight_m_target.z;
    (*res).weight_m_target.w = select(0.0, (*res).weight_m_target.x / denom, denom > 1e-10);
}

fn di_surface_similar(px: vec2<i32>, qx: vec2<i32>) -> bool {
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

fn di_surface_similar_temporal(px: vec2<i32>, qx: vec2<i32>) -> bool {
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

@compute @workgroup_size(8, 8, 1)
fn restir_di_initial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = gid.xy;
    let idx = px.y * w + px.x;
    let ph = primary_hits[idx];

    var res: DIReservoir;
    res.sample_pos_kind = vec4<f32>(0.0);
    res.sample_norm_pdf = vec4<f32>(0.0);
    res.weight_m_target = vec4<f32>(0.0);
    res.meta0 = vec4<u32>(0u);

    if (ph.world_pos_t.w < 0.0) {
        di_curr[idx] = res;
        return;
    }

    var rng = pcg_seed(px, u.dims_frame.z, 211u);
    let uv = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat = unpack_material(ph.meta0.x, uv);
    let wo = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let shad_eff = select(-ph.shad_norm_v.xyz, ph.shad_norm_v.xyz, dot(ph.shad_norm_v.xyz, wo) >= 0.0);
    let n_eff = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo) >= 0.0);

    let has_sun = u.sun_dir_elev.w > 0.0;
    let has_lights = u.counts.y > 0u;
    let has_em = u.counts.z > 0u;
    let has_sky = u.sky_dof.x > 0.0;

    let w_sun = select(0.0, 0.30, has_sun);
    let w_lights = select(0.0, 0.30, has_lights);
    let w_em = select(0.0, 0.25, has_em);
    let w_sky = select(0.0, 0.15, has_sky);
    let w_tot = w_sun + w_lights + w_em + w_sky;
    if (w_tot <= 0.0) {
        di_curr[idx] = res;
        return;
    }

    let p_sun = w_sun / w_tot;
    let p_lights = w_lights / w_tot;
    let p_em = w_em / w_tot;
    let p_sky = w_sky / w_tot;

    let spp = clamp(u.pt_params.y, 1u, 8u);
    let m_init = 32u * spp;
    for (var c = 0u; c < m_init; c = c + 1u) {
        var cand: DIReservoir;
        cand.weight_m_target = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        cand.meta0 = vec4<u32>(0u, 1u, 0u, 0u);
        var source_pdf = 1.0;

        let pick = rand01(&rng);
        if (pick < p_sun) {
            let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let wi = sample_cone(sun_dir, COS_SUN_ANGLE, rand2(&rng));
            cand.sample_pos_kind = vec4<f32>(wi, 2.0);
            cand.sample_norm_pdf = vec4<f32>(0.0, 0.0, 0.0, 1.0 / SUN_SOLID_ANGLE);
            source_pdf = p_sun * (1.0 / SUN_SOLID_ANGLE);
        } else if (pick < p_sun + p_lights) {
            let li = min(u32(rand01(&rng) * f32(u.counts.y)), u.counts.y - 1u);
            let light = lights[li];
            let lkind = u32(light.pos_kind.w + 0.5);
            var spos = light.pos_kind.xyz;
            if (lkind == 2u) {
                let fwd = safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0));
                let fr = build_onb(fwd);
                let u2 = rand2(&rng) - vec2<f32>(0.5);
                spos = spos + fr[0] * (u2.x * light.extra.x) + fr[1] * (u2.y * light.extra.y);
            }
            cand.sample_pos_kind = vec4<f32>(spos, 0.0);
            cand.meta0.x = li;
            source_pdf = p_lights / f32(u.counts.y);
            cand.sample_norm_pdf = vec4<f32>(light.dir_range.xyz, source_pdf);
        } else if (pick < p_sun + p_lights + p_em) {
            let lo = sample_emissive_tri_idx(&rng);
            let em = emissive_tris[lo];
            let u2 = rand2(&rng);
            let su0 = sqrt(u2.x);
            let b0 = 1.0 - su0;
            let b1 = u2.y * su0;
            let b2 = 1.0 - b0 - b1;
            let spos = em.v0_area.xyz * b0 + em.v1_cdf.xyz * b1 + em.v2_pad.xyz * b2;
            let em_n = safe_normalize(cross(em.v1_cdf.xyz - em.v0_area.xyz, em.v2_pad.xyz - em.v0_area.xyz), vec3<f32>(0.0, 1.0, 0.0));
            let pdf_area = em.v2_pad.w / max(em.v0_area.w, 1e-8);
            source_pdf = p_em * pdf_area;
            cand.sample_pos_kind = vec4<f32>(spos, 1.0);
            cand.sample_norm_pdf = vec4<f32>(em_n, source_pdf);
            cand.meta0.x = lo;
        } else {
            let frame = build_onb(shad_eff);
            let wi = safe_normalize(frame * sample_cosine_hemisphere(rand2(&rng)), shad_eff);
            let pdf_sky = max(dot(shad_eff, wi), 1e-5) * INV_PI;
            source_pdf = p_sky * pdf_sky;
            cand.sample_pos_kind = vec4<f32>(wi, 3.0);
            cand.sample_norm_pdf = vec4<f32>(0.0, 0.0, 0.0, source_pdf);
        }

        let ev = eval_di_candidate(ph, mat, wo, cand);
        let w_cand = select(0.0, ev.target_p / source_pdf, source_pdf > 1e-10 && ev.target_p > 0.0);
        di_update(&res, cand, w_cand, ev.target_p, &rng);
    }

    di_finalize(&res);

    // Visibility test on selected initial sample
    if (res.meta0.y != 0u && res.weight_m_target.w > 0.0) {
        let ev = eval_di_candidate(ph, mat, wo, res);
        if (ev.target_p <= 0.0 || trace_shadow_ray(ph.world_pos_t.xyz + n_eff * 1e-3, ev.wi, ev.max_dist)) {
            res.weight_m_target.x = 0.0;
            res.weight_m_target.w = 0.0;
        }
    }

    di_curr[idx] = res;
}

@compute @workgroup_size(8, 8, 1)
fn restir_di_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    if (!di_surface_similar_temporal(vec2<i32>(px), qx)) {
        return;
    }

    let prev_idx = u32(qx.y) * w + u32(qx.x);
    var prev_res = di_prev[prev_idx];
    if (prev_res.weight_m_target.y <= 0.0) {
        return;
    }

    let m_cap = f32(max(u.pt_params.w, 1u));
    prev_res.weight_m_target.y = min(prev_res.weight_m_target.y, m_cap);

    var res = di_curr[idx];
    let uv = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat = unpack_material(ph.meta0.x, uv);
    let wo = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    var rng = pcg_seed(px, u.dims_frame.z, 313u);

    let ev_prev = eval_di_candidate(ph, mat, wo, prev_res);
    let w_prev = ev_prev.target_p * prev_res.weight_m_target.w * prev_res.weight_m_target.y;
    di_update(&res, prev_res, w_prev, ev_prev.target_p, &rng);
    di_finalize(&res);
    di_curr[idx] = res;
}

@compute @workgroup_size(8, 8, 1)
fn restir_di_spatial_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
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
        di_prev[idx] = di_curr[idx];
        return;
    }

    var rng = pcg_seed(px, u.dims_frame.z, 419u);
    var res = di_curr[idx];
    let uv = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    let mat = unpack_material(ph.meta0.x, uv);
    let wo = safe_normalize(u.camera_pos.xyz - ph.world_pos_t.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let n_eff = select(-ph.geom_norm_u.xyz, ph.geom_norm_u.xyz, dot(ph.geom_norm_u.xyz, wo) >= 0.0);

    // Spatial reuse with deferred single shadow ray on the winning candidate
    if (u.pt_flags.y != 0u && u.pt_flags.z > 0u) {
        let taps = min(u.pt_flags.z, 12u);
        let radius = max(u.pt_floats.x, 2.0);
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
            if (!di_surface_similar(vec2<i32>(px), qx)) {
                continue;
            }
            let q_idx = u32(qx.y) * w + u32(qx.x);
            var q_res = di_curr[q_idx];
            if (q_res.weight_m_target.y <= 0.0) {
                continue;
            }
            q_res.weight_m_target.y = min(q_res.weight_m_target.y, f32(max(u.pt_params.w, 1u)));
            let ev_q = eval_di_candidate(ph, mat, wo, q_res);
            var w_q = 0.0;
            if (ev_q.target_p > 0.0 && q_res.weight_m_target.w > 0.0) {
                w_q = ev_q.target_p * q_res.weight_m_target.w * q_res.weight_m_target.y;
            }
            let prev_w_sum = res.weight_m_target.x;
            let prev_idx_val = res.meta0.x;
            let prev_pos_val = res.sample_pos_kind;
            di_update(&res, q_res, w_q, ev_q.target_p, &rng);
            if (w_q > 0.0 && (res.weight_m_target.x > prev_w_sum) && (res.meta0.x != prev_idx_val || any(res.sample_pos_kind != prev_pos_val))) {
                winner_from_neighbor = true;
            }
        }
        di_finalize(&res);
        if (winner_from_neighbor && res.meta0.y != 0u && res.weight_m_target.w > 0.0) {
            let ev_win = eval_di_candidate(ph, mat, wo, res);
            if (ev_win.target_p <= 0.0 || trace_shadow_ray(ph.world_pos_t.xyz + n_eff * 1e-3, ev_win.wi, ev_win.max_dist)) {
                res.weight_m_target.x = 0.0;
                res.weight_m_target.w = 0.0;
            }
        }
    }

    di_prev[idx] = res;

    // Direct illumination from resampled reservoir
    var radiance = mat.emission;
    if (res.meta0.y != 0u && res.weight_m_target.w > 0.0 && mat.transmission < 0.99) {
        let ev = eval_di_candidate(ph, mat, wo, res);
        radiance = radiance + ev.radiance * res.weight_m_target.w;
    }

    // Multi-bounce Disney BSDF indirect illumination (plus glass/mirror primary bounce)
    let max_bounces = max(u.pt_params.x, 1u);
    if (max_bounces > 0u) {
        let samp0 = sample_disney_bsdf(mat, ph.shad_norm_v.xyz, ph.tangent.xyz, wo, ph.meta0.w != 0u, &rng);
        if (samp0.pdf > 1e-6 && max(samp0.weight.x, max(samp0.weight.y, samp0.weight.z)) > 0.0) {
            var throughput = samp0.weight;
            let offset_sign0 = select(-1.0, 1.0, dot(samp0.wi, n_eff) >= 0.0);
            var ray_orig = ph.world_pos_t.xyz + n_eff * (offset_sign0 * 1e-3);
            var ray_dir = samp0.wi;
            var prev_delta = samp0.is_delta || (mat.transmission > 0.5);
            var prev_pdf = samp0.pdf;
            var prev_shad_n = ph.shad_norm_v.xyz;
            let use_rr = u.sky_dof.w > 0.5;
            let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let sun_intensity = max(u.sun_dir_elev.w, 0.0);

            let p_suf = suffix_nee_probs();

            for (var b = 1u; b <= max_bounces; b = b + 1u) {
                let hit = trace_closest_ray(ray_orig, ray_dir, 1e20);
                if (hit.t < 0.0) {
                    if (b > 1u || prev_delta) {
                        if (prev_delta) {
                            radiance = radiance + throughput * eval_sky(ray_dir, true);
                        } else {
                            radiance = radiance + throughput * eval_sky(ray_dir, false);
                            if (sun_intensity > 0.0 && dot(ray_dir, sun_dir) >= COS_SUN_ANGLE) {
                                let pdf_sun = p_suf.x / SUN_SOLID_ANGLE;
                                let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity / SUN_SOLID_ANGLE);
                                radiance = radiance + throughput * sun_rad * power_heuristic(prev_pdf, pdf_sun);
                            }
                        }
                    }
                    break;
                }

                let h_mat = unpack_material(hit.material_id, hit.uv);
                if (luminance(h_mat.emission) > 0.0 && (b > 1u || prev_delta)) {
                    if (prev_delta) {
                        radiance = radiance + throughput * h_mat.emission;
                    } else {
                        let cos_em = abs(dot(hit.geom_normal, -ray_dir));
                        let pdf_em = emissive_hit_pdf_solid(h_mat.emission, hit.t, cos_em) * p_suf.z;
                        radiance = radiance + throughput * h_mat.emission * power_heuristic(prev_pdf, pdf_em);
                    }
                }

                if (b == max_bounces) {
                    break;
                }

                let h_wo = -ray_dir;
                let h_ff = hit.front_face != 0u;
                if (h_mat.transmission < 0.99) {
                    radiance = radiance + throughput * eval_nee_suffix_one(
                        hit.world_pos, hit.geom_normal, hit.shad_normal, hit.tangent.xyz, h_wo, h_mat, h_ff, &rng
                    );
                }

                let samp = sample_disney_bsdf(h_mat, hit.shad_normal, hit.tangent.xyz, h_wo, h_ff, &rng);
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

                let hn_eff = select(-hit.geom_normal, hit.geom_normal, dot(hit.geom_normal, h_wo) >= 0.0);
                let osign = select(-1.0, 1.0, dot(samp.wi, hn_eff) >= 0.0);
                ray_orig = hit.world_pos + hn_eff * (osign * 1e-3);
                ray_dir = samp.wi;
                prev_pdf = samp.pdf;
                prev_delta = samp.is_delta;
                prev_shad_n = hit.shad_normal;
            }
        }
    }

    let final_rad = clamp_radiance(radiance, u.pt_floats.y);
    textureStore(raw_radiance, vec2<i32>(px), vec4<f32>(final_rad, 1.0));
}
