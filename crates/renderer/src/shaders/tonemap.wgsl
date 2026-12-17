// HDR -> LDR Tone Mapping (AgX, ACES Filmic, Reinhard) + Vignette + sRGB Encode.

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
@group(0) @binding(1) var hdr_in: texture_2d<f32>;
@group(0) @binding(2) var display_out: texture_storage_2d<rgba8unorm, write>;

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

@compute @workgroup_size(8, 8, 1)
fn tonemap_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = vec2<i32>(gid.xy);
    var hdr = textureLoad(hdr_in, px, 0).rgb;
    let ok = all(hdr > vec3<f32>(-1e25)) && all(hdr < vec3<f32>(1e25));
    hdr = select(vec3<f32>(0.0), max(hdr, vec3<f32>(0.0)), ok);

    let exposure = max(u.pt_floats.z, 0.0);
    hdr = hdr * exposure;

    // Subtle photographic vignette
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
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

    let srgb = linear_to_srgb(ldr);
    textureStore(display_out, px, vec4<f32>(srgb, 1.0));
}
