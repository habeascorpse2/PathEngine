// Lightweight utility compute kernels for ReSTIR-PT Enhanced.
// Kept separate from COMMON_WGSL and DISNEY_BSDF_WGSL so Naga/Vulkan pipeline
// compilation stays instantaneous at editor startup.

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

struct PathReservoir {
    rc_pos_valid: vec4<f32>,
    rc_norm_dist: vec4<f32>,
    rc_radiance_cos: vec4<f32>,
    prefix_rad_target: vec4<f32>,
    meta0: vec4<f32>,
    sample_identity: vec4<u32>,
    vector_weighted_sum: vec4<f32>,
    rc_depth: vec4<u32>,
    rc_suffix_dir: vec4<f32>,
    rc_shad_tangent: vec4<f32>,
    rc_tangent: vec4<f32>,
    rc_material: vec4<u32>,
};

struct ReplayQueue {
    active_count: atomic<u32>,
    dispatch_x: u32,
    dispatch_y: u32,
    dispatch_z: u32,
    replay_data: array<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(1) @binding(1) var<storage, read_write> pt_curr: array<PathReservoir>;
@group(1) @binding(2) var<storage, read_write> pt_prev: array<PathReservoir>;
@group(1) @binding(10) var<storage, read_write> enhanced_data: array<u32>;
@group(1) @binding(12) var<storage, read_write> replay_queue: ReplayQueue;

@compute @workgroup_size(8, 8, 1)
fn restir_pt_duplication_map(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = vec2<i32>(gid.xy);
    let idx = gid.y * w + gid.x;
    let cur = pt_prev[idx];
    let identity = cur.sample_identity.x;
    if (cur.sample_identity.w == 0u || cur.meta0.w <= 0.0) {
        enhanced_data[idx] = bitcast<u32>(0.0);
        return;
    }

    var duplicates = 0u;
    for (var dy = -8; dy <= 8; dy = dy + 1) {
        for (var dx = -8; dx <= 8; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = px + vec2<i32>(dx, dy);
            if (q.x < 0 || q.x >= i32(w) || q.y < 0 || q.y >= i32(h)) {
                continue;
            }
            let neighbor_idx = u32(q.y) * w + u32(q.x);
            let neighbor_res = pt_prev[neighbor_idx];
            if (neighbor_res.sample_identity.w > 0u && neighbor_res.meta0.w > 0.0
                && neighbor_res.sample_identity.x == identity) {
                duplicates += 1u;
            }
        }
    }
    enhanced_data[idx] = bitcast<u32>(f32(duplicates) / 288.0);
}

@compute @workgroup_size(1, 1, 1)
fn restir_pt_finalize_replay_queue(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let max_count = u.dims_frame.x * u.dims_frame.y;
    let clamped = min(atomicLoad(&replay_queue.active_count), max_count);
    replay_queue.dispatch_x = (clamped + 63u) / 64u;
    replay_queue.dispatch_y = 1u;
    replay_queue.dispatch_z = 1u;
}

@compute @workgroup_size(8, 8, 1)
fn restir_pt_spatial_pair_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    pt_prev[idx] = pt_curr[idx];
}
