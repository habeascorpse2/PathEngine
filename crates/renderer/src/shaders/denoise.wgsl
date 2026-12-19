// NRD ReLAX / SVGF++ Spatiotemporal Denoiser:
// Albedo Demodulation + Previous-Frame G-Buffer Bilinear Reprojection +
// Temporal & Spatial Variance Moments + Plane-Distance Variance-Guided À-Trous Wavelet.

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

struct AtrousParams {
    step_size: u32,
    iter_idx: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> atrous: AtrousParams;
@group(0) @binding(2) var gb_pos_depth: texture_2d<f32>;
@group(0) @binding(3) var gb_norm_rough: texture_2d<f32>;
@group(0) @binding(4) var gb_albedo_metal: texture_2d<f32>;
@group(0) @binding(5) var gb_motion_inst: texture_2d<f32>;
@group(0) @binding(6) var prev_gb_pos_depth: texture_2d<f32>;
@group(0) @binding(7) var prev_gb_norm_rough: texture_2d<f32>;
@group(0) @binding(8) var raw_radiance: texture_2d<f32>;
@group(0) @binding(9) var accum_prev: texture_2d<f32>;
@group(0) @binding(10) var moments_prev: texture_2d<f32>;
@group(0) @binding(11) var accum_curr: texture_storage_2d<rgba32float, write>;
@group(0) @binding(12) var moments_curr: texture_storage_2d<rgba32float, write>;
@group(0) @binding(13) var hdr_out: texture_storage_2d<rgba32float, write>;

fn lum_d(c: vec3<f32>) -> f32 {
    return max(0.0, dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

fn finite_rgb(v: vec3<f32>) -> vec3<f32> {
    let ok = all(v > vec3<f32>(-1e25)) && all(v < vec3<f32>(1e25));
    return select(vec3<f32>(0.0), max(v, vec3<f32>(0.0)), ok);
}

fn safe_demod_albedo(albedo_metal: vec4<f32>) -> vec3<f32> {
    let base = clamp(albedo_metal.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return max(base, vec3<f32>(0.12));
}

fn load_demod_raw(px: vec2<i32>) -> vec3<f32> {
    let raw = finite_rgb(textureLoad(raw_radiance, px, 0).rgb);
    let demod = safe_demod_albedo(textureLoad(gb_albedo_metal, px, 0));
    return raw / demod;
}

@compute @workgroup_size(8, 8, 1)
fn accum_progressive(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = vec2<i32>(gid.xy);
    let raw = finite_rgb(textureLoad(raw_radiance, px, 0).rgb);
    let accum_idx = u.dims_frame.w;
    let progressive = u.jitter_flags.w > 0.5;

    var res = raw;
    if (progressive && accum_idx > 0u) {
        let prev = finite_rgb(textureLoad(accum_prev, px, 0).rgb);
        let alpha = 1.0 / f32(accum_idx + 1u);
        res = mix(prev, raw, alpha);
    }

    let out = vec4<f32>(res, 1.0);
    textureStore(accum_curr, px, out);
    textureStore(hdr_out, px, out);
}

@compute @workgroup_size(8, 8, 1)
fn denoise_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = vec2<i32>(gid.xy);
    let raw = finite_rgb(textureLoad(raw_radiance, px, 0).rgb);
    let pd0 = textureLoad(gb_pos_depth, px, 0);

    if (pd0.w < 0.0) {
        let lum_sky = lum_d(raw);
        textureStore(accum_curr, px, vec4<f32>(raw, 1.0));
        textureStore(moments_curr, px, vec4<f32>(lum_sky, lum_sky * lum_sky, 1.0, 0.0));
        textureStore(hdr_out, px, vec4<f32>(raw, 0.0));
        return;
    }

    let nr0 = textureLoad(gb_norm_rough, px, 0);
    let demod0 = safe_demod_albedo(textureLoad(gb_albedo_metal, px, 0));
    let raw_demod = raw / demod0;
    let lum_raw = lum_d(raw_demod);

    // 3x3 bilateral neighborhood moments in demodulated space (anti-ghosting + spatial variance fallback)
    var m1_rgb = vec3<f32>(0.0);
    var m2_rgb = vec3<f32>(0.0);
    var m1_lum = 0.0;
    var m2_lum = 0.0;
    var n_count = 0.0;
    let max_coord = vec2<i32>(i32(w) - 1, i32(h) - 1);

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = clamp(px + vec2<i32>(dx, dy), vec2<i32>(0), max_coord);
            let npd = textureLoad(gb_pos_depth, np, 0);
            if (npd.w < 0.0) {
                continue;
            }
            let nnr = textureLoad(gb_norm_rough, np, 0);
            let depth_ok = abs(pd0.w - npd.w) / max(pd0.w, 0.1) < 0.15;
            let norm_ok = dot(nr0.xyz, nnr.xyz) > 0.80;
            if (depth_ok && norm_ok) {
                let c = load_demod_raw(np);
                let l = lum_d(c);
                m1_rgb = m1_rgb + c;
                m2_rgb = m2_rgb + c * c;
                m1_lum = m1_lum + l;
                m2_lum = m2_lum + l * l;
                n_count = n_count + 1.0;
            }
        }
    }

    let inv_n = 1.0 / max(n_count, 1.0);
    let mu = m1_rgb * inv_n;
    let var_rgb = max(m2_rgb * inv_n - mu * mu, vec3<f32>(0.0));
    let sigma = sqrt(var_rgb);
    let m1_sp = m1_lum * inv_n;
    let m2_sp = m2_lum * inv_n;
    let var_spatial = max(0.0, m2_sp - m1_sp * m1_sp);

    var out_demod = raw_demod;
    var hist_len = 1.0;
    var m1_out = lum_raw;
    var m2_out = lum_raw * lum_raw;

    if (u.history_flags.x != 0u) {
        let motion = textureLoad(gb_motion_inst, px, 0).xy;
        let curr_uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
        let prev_uv = curr_uv - motion;

        if (prev_uv.x >= 0.0 && prev_uv.x < 1.0 && prev_uv.y >= 0.0 && prev_uv.y < 1.0) {
            let prev_px_f = prev_uv * vec2<f32>(f32(w), f32(h)) - vec2<f32>(0.5);
            let p00 = vec2<i32>(floor(prev_px_f));
            let f = prev_px_f - floor(prev_px_f);
            let bw = array<f32, 4>(
                (1.0 - f.x) * (1.0 - f.y),
                f.x * (1.0 - f.y),
                (1.0 - f.x) * f.y,
                f.x * f.y
            );
            let offs = array<vec2<i32>, 4>(
                vec2<i32>(0, 0),
                vec2<i32>(1, 0),
                vec2<i32>(0, 1),
                vec2<i32>(1, 1)
            );

            var acc_rgb = vec3<f32>(0.0);
            var acc_mom = vec3<f32>(0.0); // m1, m2, hist
            var sum_w = 0.0;

            for (var t = 0u; t < 4u; t = t + 1u) {
                let q = p00 + offs[t];
                if (q.x < 0 || q.x >= i32(w) || q.y < 0 || q.y >= i32(h)) {
                    continue;
                }
                let prev_pd = textureLoad(prev_gb_pos_depth, q, 0);
                if (prev_pd.w < 0.0) {
                    continue;
                }
                let prev_nr = textureLoad(prev_gb_norm_rough, q, 0);
                let depth_ok = abs(pd0.w - prev_pd.w) / max(pd0.w, 0.1) < 0.12;
                let norm_ok = dot(nr0.xyz, prev_nr.xyz) > 0.85;
                if (depth_ok && norm_ok) {
                    let wt = bw[t];
                    let prev_col = textureLoad(accum_prev, q, 0);
                    let prev_m = textureLoad(moments_prev, q, 0);
                    acc_rgb = acc_rgb + finite_rgb(prev_col.rgb) * wt;
                    acc_mom = acc_mom + vec3<f32>(prev_m.x, prev_m.y, max(prev_col.a, 1.0)) * wt;
                    sum_w = sum_w + wt;
                }
            }

            if (sum_w > 1e-4) {
                let prev_rgb = acc_rgb / sum_w;
                let prev_m1 = acc_mom.x / sum_w;
                let prev_m2 = acc_mom.y / sum_w;
                let prev_hist = acc_mom.z / sum_w;

                let is_static = length(motion) < 1e-4;
                let clamp_k = select(1.75, 4.0, is_static);
                let margin = max(sigma * clamp_k, vec3<f32>(0.08 * lum_d(mu) + 0.04));
                let clamped_prev = clamp(prev_rgb, max(mu - margin, vec3<f32>(0.0)), mu + margin);

                hist_len = min(prev_hist + 1.0, 64.0);
                var alpha = max(0.06, 1.0 / hist_len);
                if (u.jitter_flags.w > 0.5 && is_static) {
                    alpha = max(0.02, 1.0 / f32(u.dims_frame.w + 1u));
                }

                out_demod = mix(clamped_prev, raw_demod, alpha);
                let mom_alpha = max(alpha, 0.10);
                m1_out = mix(prev_m1, lum_raw, mom_alpha);
                m2_out = mix(prev_m2, lum_raw * lum_raw, mom_alpha);
            }
        }
    }

    let var_temp = max(0.0, m2_out - m1_out * m1_out);
    let variance = mix(var_spatial, var_temp, clamp((hist_len - 1.0) / 4.0, 0.0, 1.0));

    textureStore(accum_curr, px, vec4<f32>(out_demod, hist_len));
    textureStore(moments_curr, px, vec4<f32>(m1_out, m2_out, hist_len, variance));
    textureStore(hdr_out, px, vec4<f32>(out_demod, variance));
}

@compute @workgroup_size(8, 8, 1)
fn denoise_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = vec2<i32>(gid.xy);
    let c0_full = textureLoad(accum_prev, px, 0);
    let c0 = finite_rgb(c0_full.rgb);
    let pd0 = textureLoad(gb_pos_depth, px, 0);

    if (pd0.w < 0.0) {
        textureStore(hdr_out, px, vec4<f32>(c0, 0.0));
        return;
    }

    let nr0 = textureLoad(gb_norm_rough, px, 0);
    let step = i32(max(atrous.step_size, 1u));
    let max_coord = vec2<i32>(i32(w) - 1, i32(h) - 1);

    // 3x3 Gaussian variance pre-filter on first À-Trous iteration (SVGF Sec 4.3)
    var var_center = max(c0_full.a, 0.0);
    if (atrous.iter_idx == 0u) {
        let gk = array<f32, 3>(0.25, 0.5, 0.25);
        var v_sum = 0.0;
        var vw_sum = 0.0;
        for (var vy = -1; vy <= 1; vy = vy + 1) {
            let gy = gk[vy + 1];
            for (var vx = -1; vx <= 1; vx = vx + 1) {
                let gx = gk[vx + 1];
                let vp = clamp(px + vec2<i32>(vx, vy), vec2<i32>(0), max_coord);
                let vpd = textureLoad(gb_pos_depth, vp, 0);
                if (vpd.w >= 0.0) {
                    let v = max(textureLoad(accum_prev, vp, 0).a, 0.0);
                    let gw = gx * gy;
                    v_sum = v_sum + v * gw;
                    vw_sum = vw_sum + gw;
                }
            }
        }
        var_center = select(var_center, v_sum / vw_sum, vw_sum > 1e-6);
    }

    let lum0 = lum_d(c0);
    let rough_scale = mix(0.55, 1.0, smoothstep(0.02, 0.16, nr0.w));
    let phi_l = (3.8 * sqrt(var_center) + 0.04) * rough_scale;
    let phi_z = max(pd0.w, 0.1) * 0.035 * f32(step) + 0.005;

    let k = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);

    var sum_rgb = vec3<f32>(0.0);
    var sum_var = 0.0;
    var sum_w = 0.0;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let ky = k[dy + 2];
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let kx = k[dx + 2];
            let qx = px + vec2<i32>(dx * step, dy * step);
            if (qx.x < 0 || qx.x >= i32(w) || qx.y < 0 || qx.y >= i32(h)) {
                continue;
            }

            let pd1 = textureLoad(gb_pos_depth, qx, 0);
            if (pd1.w < 0.0) {
                continue;
            }
            let nr1 = textureLoad(gb_norm_rough, qx, 0);
            let c1_full = textureLoad(accum_prev, qx, 0);
            let c1 = finite_rgb(c1_full.rgb);
            let lum1 = lum_d(c1);

            let w_n = pow(max(0.0, dot(nr0.xyz, nr1.xyz)), 64.0);
            let plane_dist = abs(dot(nr0.xyz, pd1.xyz - pd0.xyz));
            let w_z = exp(-plane_dist / phi_z);
            let w_r = exp(-abs(nr0.w - nr1.w) * 5.0);
            let w_l = exp(-abs(lum0 - lum1) / phi_l);
            let weight = kx * ky * w_n * w_z * w_r * w_l;

            sum_rgb = sum_rgb + c1 * weight;
            sum_var = sum_var + weight * weight * max(c1_full.a, 0.0);
            sum_w = sum_w + weight;
        }
    }

    let filtered = select(c0, sum_rgb / sum_w, sum_w > 1e-6);
    let out_var = select(var_center, sum_var / (sum_w * sum_w), sum_w > 1e-6);
    let is_final = (atrous.iter_idx + 1u) >= u.pt_flags.w;

    if (is_final) {
        let demod = safe_demod_albedo(textureLoad(gb_albedo_metal, px, 0));
        textureStore(hdr_out, px, vec4<f32>(finite_rgb(filtered * demod), 1.0));
    } else {
        textureStore(hdr_out, px, vec4<f32>(finite_rgb(filtered), out_var));
    }
}

// Clean-room REBLUR-inspired recurrent blur pass. Inputs are temporally accumulated,
// albedo-demodulated radiance; this pass performs edge-aware spatial blur and restores albedo.
@compute @workgroup_size(8, 8, 1)
fn reblur_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) { return; }

    let px = vec2<i32>(gid.xy);
    let center = textureLoad(accum_prev, px, 0);
    let pd0 = textureLoad(gb_pos_depth, px, 0);
    if (pd0.w < 0.0) {
        textureStore(hdr_out, px, vec4<f32>(finite_rgb(center.rgb), 1.0));
        return;
    }

    let nr0 = textureLoad(gb_norm_rough, px, 0);
    let max_coord = vec2<i32>(i32(w) - 1, i32(h) - 1);
    let spatial_scale = max(i32(atrous.step_size), 1);
    let kernel = array<f32, 3>(0.25, 0.5, 0.25);
    let lum0 = lum_d(center.rgb);
    let sigma = sqrt(max(center.a, 0.0));
    let phi_l = max(0.04, 2.5 * sigma + 0.03);
    let phi_z = max(0.002, pd0.w * 0.02);
    var sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let q = px + vec2<i32>(x, y) * spatial_scale;
            if (q.x < 0 || q.x > max_coord.x || q.y < 0 || q.y > max_coord.y) { continue; }
            let pd = textureLoad(gb_pos_depth, q, 0);
            if (pd.w < 0.0) { continue; }
            let nr = textureLoad(gb_norm_rough, q, 0);
            let sample_value = textureLoad(accum_prev, q, 0);
            let normal_w = pow(max(dot(nr0.xyz, nr.xyz), 0.0), 48.0);
            let plane = abs(dot(nr0.xyz, pd.xyz - pd0.xyz));
            let depth_w = exp(-plane / phi_z);
            let rough_w = exp(-abs(nr0.w - nr.w) * 4.0);
            let lum_w = exp(-abs(lum0 - lum_d(sample_value.rgb)) / phi_l);
            let kw = kernel[x + 1] * kernel[y + 1];
            let weight = kw * normal_w * depth_w * rough_w * lum_w;
            sum += finite_rgb(sample_value.rgb) * weight;
            weight_sum += weight;
        }
    }
    let demod = select(finite_rgb(center.rgb), sum / max(weight_sum, 1e-6), weight_sum > 1e-6);
    let is_final = (atrous.iter_idx + 1u) >= u.pt_flags.w;
    if (is_final) {
        let albedo = safe_demod_albedo(textureLoad(gb_albedo_metal, px, 0));
        textureStore(hdr_out, px, vec4<f32>(finite_rgb(demod * albedo), 1.0));
    } else {
        textureStore(hdr_out, px, vec4<f32>(finite_rgb(demod), center.a));
    }
}
