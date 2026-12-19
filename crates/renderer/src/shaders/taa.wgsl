// Temporal Anti-Aliasing (TAA) resolve in Karis-compressed HDR space
// using unjittered motion vectors and 3x3 variance clipping.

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

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var gb_motion_inst: texture_2d<f32>;
@group(0) @binding(2) var hdr_curr: texture_2d<f32>;
@group(0) @binding(3) var taa_prev: texture_2d<f32>;
@group(0) @binding(4) var taa_out: texture_storage_2d<rgba32float, write>;

fn lum_t(c: vec3<f32>) -> f32 {
    return max(0.0, dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

fn finite_t(v: vec3<f32>) -> vec3<f32> {
    let ok = all(v > vec3<f32>(-1e25)) && all(v < vec3<f32>(1e25));
    return select(vec3<f32>(0.0), max(v, vec3<f32>(0.0)), ok);
}

fn to_karis(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + lum_t(c));
}

fn from_karis(c: vec3<f32>) -> vec3<f32> {
    return max(c, vec3<f32>(0.0)) / max(1.0 - lum_t(c), 1e-4);
}

@compute @workgroup_size(8, 8, 1)
fn taa_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = vec2<i32>(gid.xy);
    let curr = finite_t(textureLoad(hdr_curr, px, 0).rgb);

    if (u.history_flags.x == 0u) {
        textureStore(taa_out, px, vec4<f32>(curr, 1.0));
        return;
    }

    let max_coord = vec2<i32>(i32(w) - 1, i32(h) - 1);
    let motion = textureLoad(gb_motion_inst, px, 0).xy;
    let curr_uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    let prev_uv = curr_uv - motion;

    if (prev_uv.x < 0.0 || prev_uv.x >= 1.0 || prev_uv.y < 0.0 || prev_uv.y >= 1.0) {
        textureStore(taa_out, px, vec4<f32>(curr, 1.0));
        return;
    }

    let curr_k = to_karis(curr);
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = clamp(px + vec2<i32>(dx, dy), vec2<i32>(0), max_coord);
            let ck = to_karis(finite_t(textureLoad(hdr_curr, np, 0).rgb));
            m1 = m1 + ck;
            m2 = m2 + ck * ck;
        }
    }
    let mu = m1 * (1.0 / 9.0);
    let sigma = sqrt(max(m2 * (1.0 / 9.0) - mu * mu, vec3<f32>(0.0)));

    // Manual bilinear sample of previous TAA output in Karis space
    let prev_px_f = prev_uv * vec2<f32>(f32(w), f32(h)) - vec2<f32>(0.5);
    let p00 = vec2<i32>(floor(prev_px_f));
    let f = prev_px_f - floor(prev_px_f);
    let c00 = to_karis(finite_t(textureLoad(taa_prev, clamp(p00, vec2<i32>(0), max_coord), 0).rgb));
    let c10 = to_karis(finite_t(textureLoad(taa_prev, clamp(p00 + vec2<i32>(1, 0), vec2<i32>(0), max_coord), 0).rgb));
    let c01 = to_karis(finite_t(textureLoad(taa_prev, clamp(p00 + vec2<i32>(0, 1), vec2<i32>(0), max_coord), 0).rgb));
    let c11 = to_karis(finite_t(textureLoad(taa_prev, clamp(p00 + vec2<i32>(1, 1), vec2<i32>(0), max_coord), 0).rgb));
    let prev_k = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);

    let is_static = length(motion) < 1e-4;
    let clamp_k = select(1.25, 3.0, is_static);
    let lo = max(mu - sigma * clamp_k, vec3<f32>(0.0));
    let hi = mu + sigma * clamp_k;
    let clamped_prev = clamp(prev_k, lo, hi);

    let alpha = select(0.16, max(0.08, 1.0 / f32(min(u.dims_frame.w + 1u, 16u))), is_static);
    let resolved = finite_t(from_karis(mix(clamped_prev, curr_k, alpha)));
    textureStore(taa_out, px, vec4<f32>(resolved, 1.0));
}
