// Primary ray generation, G-buffer output, and PrimaryHit cache.

@group(1) @binding(0) var<storage, read_write> primary_hits: array<PrimaryHit>;
@group(1) @binding(1) var gb_pos_depth: texture_storage_2d<rgba32float, write>;
@group(1) @binding(2) var gb_norm_rough: texture_storage_2d<rgba32float, write>;
@group(1) @binding(3) var gb_albedo_metal: texture_storage_2d<rgba32float, write>;
@group(1) @binding(4) var gb_motion_inst: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8, 1)
fn gbuffer_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_frame.x;
    let h = u.dims_frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let px = gid.xy;
    let idx = px.y * w + px.x;
    var rng = pcg_seed(px, u.dims_frame.z, 11u);

    let ndc_x = ((f32(px.x) + 0.5 + u.jitter_flags.x) / f32(w)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(px.y) + 0.5 + u.jitter_flags.y) / f32(h)) * 2.0;

    let near_clip = u.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let far_clip = u.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    let near_w = near_clip.xyz / max(abs(near_clip.w), 1e-6);
    let far_w = far_clip.xyz / max(abs(far_clip.w), 1e-6);

    var origin = u.camera_pos.xyz;
    var dir = safe_normalize(far_w - near_w, u.camera_forward.xyz);

    let aperture = max(u.sky_dof.y, 0.0);
    if (aperture > 1e-5) {
        let focus_dist = max(u.sky_dof.z, 0.05);
        let plane_cos = max(dot(dir, u.camera_forward.xyz), 0.1);
        let p_focus = origin + dir * (focus_dist / plane_cos);
        let u2 = rand2(&rng);
        let r = aperture * sqrt(u2.x);
        let phi = TWO_PI * u2.y;
        origin = origin + u.camera_right.xyz * (r * cos(phi)) + u.camera_up.xyz * (r * sin(phi));
        dir = safe_normalize(p_focus - origin, dir);
    }

    let hit = trace_primary_ray(origin, dir, 1e20);

    if (hit.t < 0.0) {
        var ph: PrimaryHit;
        ph.world_pos_t = vec4<f32>(dir, -1.0);
        ph.geom_norm_u = vec4<f32>(0.0);
        ph.shad_norm_v = vec4<f32>(0.0);
        ph.tangent = vec4<f32>(0.0);
        ph.meta0 = vec4<u32>(0u);
        primary_hits[idx] = ph;

        textureStore(gb_pos_depth, vec2<i32>(px), vec4<f32>(dir, -1.0));
        textureStore(gb_norm_rough, vec2<i32>(px), vec4<f32>(0.0, 1.0, 0.0, 1.0));
        textureStore(gb_albedo_metal, vec2<i32>(px), vec4<f32>(0.0));
        textureStore(gb_motion_inst, vec2<i32>(px), vec4<f32>(0.0));
        return;
    }

    let mat = unpack_material(hit.material_id, hit.uv);
    let inst = instances[hit.instance_id];
    let local_pos = (inst.world_to_local * vec4<f32>(hit.world_pos, 1.0)).xyz;
    let prev_world = (inst.prev_local_to_world * vec4<f32>(local_pos, 1.0)).xyz;
    let prev_clip = u.prev_view_proj * vec4<f32>(prev_world, 1.0);

    var motion_uv = vec2<f32>(0.0);
    var camera_motion_uv = vec2<f32>(0.0);
    let curr_clip = u.view_proj * vec4<f32>(hit.world_pos, 1.0);
    if (curr_clip.w > 1e-4 && prev_clip.w > 1e-4) {
        let curr_ndc = curr_clip.xy / curr_clip.w;
        let curr_uv_exact = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
        let prev_ndc = prev_clip.xy / prev_clip.w;
        let prev_uv_exact = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        motion_uv = curr_uv_exact - prev_uv_exact;
    }
    let prev_camera_clip = u.prev_view_proj * vec4<f32>(hit.world_pos, 1.0);
    if (curr_clip.w > 1e-4 && prev_camera_clip.w > 1e-4) {
        let curr_ndc = curr_clip.xy / curr_clip.w;
        let prev_camera_ndc = prev_camera_clip.xy / prev_camera_clip.w;
        let curr_uv_exact = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
        let prev_camera_uv = vec2<f32>(prev_camera_ndc.x * 0.5 + 0.5, 0.5 - prev_camera_ndc.y * 0.5);
        camera_motion_uv = curr_uv_exact - prev_camera_uv;
    }

    var ph: PrimaryHit;
    ph.world_pos_t = vec4<f32>(hit.world_pos, hit.t);
    ph.geom_norm_u = vec4<f32>(hit.geom_normal, hit.uv.x);
    ph.shad_norm_v = vec4<f32>(hit.shad_normal, hit.uv.y);
    ph.tangent = hit.tangent;
    ph.meta0 = vec4<u32>(hit.material_id, hit.instance_id, hit.tri_id, hit.front_face);
    primary_hits[idx] = ph;

    textureStore(gb_pos_depth, vec2<i32>(px), vec4<f32>(hit.world_pos, hit.t));
    textureStore(gb_norm_rough, vec2<i32>(px), vec4<f32>(hit.shad_normal, mat.roughness));
    textureStore(gb_albedo_metal, vec2<i32>(px), vec4<f32>(mat.base_color, mat.metallic));
    textureStore(gb_motion_inst, vec2<i32>(px), vec4<f32>(motion_uv, camera_motion_uv));
}
