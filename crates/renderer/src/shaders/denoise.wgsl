// Progressive Accumulation + Spatiotemporal SVGF (Temporal Clamping + Edge-Avoiding A-Trous Wavelet).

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
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> atrous: AtrousParams;
@group(0) @binding(2) var gb_pos_depth: texture_2d<f32>;
@group(0) @binding(3) var gb_norm_rough: texture_2d<f32>;
@group(0) @binding(4) var gb_motion_inst: texture_2d<f32>;
@group(0) @binding(5) var raw_radiance: texture_2d<f32>;
@group(0) @binding(6) var accum_prev: texture_2d<f32>;
@group(0) @binding(7) var accum_curr: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var hdr_out: texture_storage_2d<rgba32float, write>;

fn lum_d(c: vec3<f32>) -> f32 {
    return max(0.0, dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

fn finite_rgb(v: vec3<f32>) -> vec3<f32> {
    let ok = all(v > vec3<f32>(-1e25)) && all(v < vec3<f32>(1e25));
    return select(vec3<f32>(0.0), max(v, vec3<f32>(0.0)), ok);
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

    if (pd0.w < 0.0 || u.history_flags.x == 0u) {
        let out = vec4<f32>(raw, 1.0);
        textureStore(accum_curr, px, out);
        textureStore(hdr_out, px, out);
        return;
    }

    let nr0 = textureLoad(gb_norm_rough, px, 0);
    let motion = textureLoad(gb_motion_inst, px, 0).xy;
    let curr_uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    let prev_uv = curr_uv - motion;

    // 3x3 neighborhood mean & std-dev for anti-ghosting clamping
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var count = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = clamp(px + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(i32(w) - 1, i32(h) - 1));
            let npd = textureLoad(gb_pos_depth, np, 0);
            if (npd.w >= 0.0) {
                let c = finite_rgb(textureLoad(raw_radiance, np, 0).rgb);
                m1 = m1 + c;
                m2 = m2 + c * c;
                count = count + 1.0;
            }
        }
    }
    let mu = m1 / max(count, 1.0);
    let var_rgb = max(m2 / max(count, 1.0) - mu * mu, vec3<f32>(0.0));
    let sigma = sqrt(var_rgb);

    var out_rgb = raw;
    var hist_len = 1.0;

    if (prev_uv.x >= 0.0 && prev_uv.x < 1.0 && prev_uv.y >= 0.0 && prev_uv.y < 1.0) {
        let qx = clamp(vec2<i32>(prev_uv * vec2<f32>(f32(w), f32(h))), vec2<i32>(0), vec2<i32>(i32(w) - 1, i32(h) - 1));
        let pd1 = textureLoad(gb_pos_depth, qx, 0);
        let nr1 = textureLoad(gb_norm_rough, qx, 0);
        let depth_ok = pd1.w >= 0.0 && (abs(pd0.w - pd1.w) / max(pd0.w, 1e-4) < 0.12);
        let norm_ok = dot(nr0.xyz, nr1.xyz) > 0.85;

        if (depth_ok && norm_ok) {
            let prev = textureLoad(accum_prev, qx, 0);
            let prev_rgb = finite_rgb(prev.rgb);
            let clamped_prev = clamp(prev_rgb, max(mu - 1.5 * sigma, vec3<f32>(0.0)), mu + 1.5 * sigma);
            hist_len = min(max(prev.a, 1.0) + 1.0, 64.0);
            var alpha = max(0.08, 1.0 / hist_len);
            if (u.jitter_flags.w > 0.5 && length(motion) < 1e-4) {
                alpha = max(0.02, 1.0 / f32(u.dims_frame.w + 1u));
            }
            out_rgb = mix(clamped_prev, raw, alpha);
        }
    }

    let out = vec4<f32>(out_rgb, hist_len);
    textureStore(accum_curr, px, out);
    textureStore(hdr_out, px, out);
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
        textureStore(hdr_out, px, vec4<f32>(c0, c0_full.a));
        return;
    }

    let nr0 = textureLoad(gb_norm_rough, px, 0);
    let lum0 = lum_d(c0);
    let step = i32(max(atrous.step_size, 1u));
    let k = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);

    var sum_rgb = vec3<f32>(0.0);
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
            let c1 = finite_rgb(textureLoad(accum_prev, qx, 0).rgb);
            let lum1 = lum_d(c1);

            let w_n = pow(max(0.0, dot(nr0.xyz, nr1.xyz)), 64.0);
            let w_z = exp(-abs(pd0.w - pd1.w) / (max(pd0.w, 0.1) * 0.08 * f32(step) + 1e-4));
            let w_l = exp(-abs(lum0 - lum1) / (0.35 + 0.25 * lum0 + 1e-4));
            let weight = kx * ky * w_n * w_z * w_l;

            sum_rgb = sum_rgb + c1 * weight;
            sum_w = sum_w + weight;
        }
    }

    let filtered = select(c0, sum_rgb / sum_w, sum_w > 1e-6);
    textureStore(hdr_out, px, vec4<f32>(finite_rgb(filtered), c0_full.a));
}
