// Reference Path Tracing integrators:
// - PathTracingNEE (all light groups + MIS)
// - PurePathTracing (single random light source sampling + MIS)

@group(1) @binding(0) var<storage, read> primary_hits: array<PrimaryHit>;
@group(1) @binding(1) var gb_pos_depth: texture_2d<f32>;
@group(1) @binding(2) var gb_norm_rough: texture_2d<f32>;
@group(1) @binding(3) var gb_albedo_metal: texture_2d<f32>;
@group(1) @binding(4) var gb_motion_inst: texture_2d<f32>;
@group(1) @binding(5) var raw_radiance: texture_storage_2d<rgba32float, write>;

fn trace_path_from_primary(px: vec2<u32>, ph: PrimaryHit, single_random_light_mis: bool, rng: ptr<function, u32>) -> vec3<f32> {
    if (ph.world_pos_t.w < 0.0) {
        let sky_dir = safe_normalize(ph.world_pos_t.xyz, u.camera_forward.xyz);
        return eval_sky(sky_dir, true);
    }

    let max_bounces = max(u.pt_params.x, 1u);
    let use_rr = u.sky_dof.w > 0.5;
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    let n_rand_sources = max(random_light_source_count(), 1u);
    let nee_light_prob = select(1.0, 1.0 / f32(n_rand_sources), single_random_light_mis);

    var pos = ph.world_pos_t.xyz;
    var geom_n = ph.geom_norm_u.xyz;
    var shad_n = ph.shad_norm_v.xyz;
    var tangent = ph.tangent.xyz;
    var uv = vec2<f32>(ph.geom_norm_u.w, ph.shad_norm_v.w);
    var mat = unpack_material(ph.meta0.x, uv);
    var front_face = ph.meta0.w != 0u;
    var wo = safe_normalize(u.camera_pos.xyz - pos, vec3<f32>(0.0, 0.0, 1.0));

    var radiance = mat.emission;
    var throughput = vec3<f32>(1.0);
    var prev_pdf = 1.0;
    var prev_nee_active = false;
    var prev_shad_eff = shad_n;

    for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
        let shad_eff = select(-shad_n, shad_n, dot(shad_n, wo) >= 0.0);
        let do_nee = mat.transmission < 0.99;
        if (do_nee) {
            if (single_random_light_mis) {
                radiance = radiance + throughput * eval_random_light_mis(pos, geom_n, shad_n, tangent, wo, mat, front_face, rng);
            } else {
                radiance = radiance + throughput * eval_nee_direct(pos, geom_n, shad_n, tangent, wo, mat, front_face, rng);
            }
        }

        let samp = sample_disney_bsdf(mat, shad_n, tangent, wo, front_face, rng);
        if (samp.pdf <= 1e-6 || max(samp.weight.x, max(samp.weight.y, samp.weight.z)) <= 0.0) {
            break;
        }
        throughput = throughput * samp.weight;
        if (!is_finite_vec3(throughput)) {
            break;
        }

        if (use_rr && bounce >= 2u) {
            let p_rr = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
            if (rand01(rng) > p_rr) {
                break;
            }
            throughput = throughput / p_rr;
        }

        let n_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
        let offset_sign = select(-1.0, 1.0, dot(samp.wi, n_eff) >= 0.0);
        let ray_origin = pos + n_eff * (offset_sign * 1e-3);
        let hit = trace_closest_ray(ray_origin, samp.wi, 1e20);

        prev_pdf = samp.pdf;
        prev_nee_active = do_nee && !samp.is_delta;
        prev_shad_eff = shad_eff;

        if (hit.t < 0.0) {
            if (!prev_nee_active) {
                radiance = radiance + throughput * eval_sky(samp.wi, true);
            } else {
                // Sky + Sun MIS matched against NEE sampling probability
                let sky_rad = eval_sky(samp.wi, false);
                let pdf_sky = max(dot(prev_shad_eff, samp.wi), 0.0) * INV_PI * nee_light_prob;
                let w_sky = power_heuristic(prev_pdf, pdf_sky);
                radiance = radiance + throughput * sky_rad * w_sky;

                if (sun_intensity > 0.0 && dot(samp.wi, sun_dir) >= COS_SUN_ANGLE) {
                    let pdf_sun = (1.0 / SUN_SOLID_ANGLE) * nee_light_prob;
                    let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity / SUN_SOLID_ANGLE);
                    let w_sun = power_heuristic(prev_pdf, pdf_sun);
                    radiance = radiance + throughput * sun_rad * w_sun;
                }
            }
            break;
        }

        let next_mat = unpack_material(hit.material_id, hit.uv);
        let em_lum = luminance(next_mat.emission);
        if (em_lum > 0.0) {
            if (!prev_nee_active) {
                radiance = radiance + throughput * next_mat.emission;
            } else {
                let cos_em = abs(dot(hit.geom_normal, -samp.wi));
                let pdf_em = emissive_hit_pdf_solid(next_mat.emission, hit.t, cos_em) * nee_light_prob;
                let w_em = power_heuristic(prev_pdf, pdf_em);
                radiance = radiance + throughput * next_mat.emission * w_em;
            }
        }

        pos = hit.world_pos;
        geom_n = hit.geom_normal;
        shad_n = hit.shad_normal;
        tangent = hit.tangent.xyz;
        uv = hit.uv;
        mat = next_mat;
        front_face = hit.front_face != 0u;
        wo = -samp.wi;
    }

    return radiance;
}

fn run_pathtrace(px: vec2<u32>, single_random_light_mis: bool) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (px.x >= w || px.y >= h) {
        return;
    }

    let idx = px.y * w + px.x;
    let ph = primary_hits[idx];
    let spp = max(u.pt_params.y, 1u);

    var acc = vec3<f32>(0.0);
    for (var s = 0u; s < spp; s = s + 1u) {
        var rng = pcg_seed(px, u.dims_frame.z, 101u + s * 37u);
        let sample_rad = trace_path_from_primary(px, ph, single_random_light_mis, &rng);
        acc = acc + clamp_radiance(sample_rad, u.pt_floats.y);
    }
    let avg = clamp_radiance(acc / f32(spp), u.pt_floats.y);
    textureStore(raw_radiance, vec2<i32>(px), vec4<f32>(avg, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn pt_nee_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    run_pathtrace(gid.xy, false);
}

@compute @workgroup_size(8, 8, 1)
fn pt_pure_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    run_pathtrace(gid.xy, true);
}
