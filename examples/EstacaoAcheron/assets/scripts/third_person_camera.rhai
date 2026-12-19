// Câmera em 3ª Pessoa dirigida por script Rhai (PathGame Studio)
// Obstruções próximas são tratadas pelo Culling de Oclusão da própria câmera (sem pulos bruscos).

let yaw = 0.0;
let pitch = -0.24;
let distance = 4.8;
let aim_blend = 0.0;
let initialized = false;

let cur_tx = 0.0;
let cur_ty = 1.55;
let cur_tz = 0.0;

let cur_px = 0.0;
let cur_py = 2.8;
let cur_pz = 4.8;

fn on_start(ctx) {
    initialized = false;
    aim_blend = 0.0;
}

fn on_update(ctx) {
    let dt = ctx.dt;
    let sensitivity = 0.0028;
    let min_pitch = -1.13;
    let max_pitch = 1.28;
    let min_dist = 2.4;
    let max_dist = 12.0;

    if is_cursor_locked() || is_mouse_down("Right") {
        yaw -= mouse_delta_x() * sensitivity;
        pitch = clamp(pitch - mouse_delta_y() * sensitivity, min_pitch, max_pitch);
    }

    let scroll = scroll_delta();
    if abs(scroll) > 0.0001 {
        distance = clamp(distance - scroll * 0.65, min_dist, max_dist);
    }

    let aiming = is_mouse_down("Right");
    let aim_goal = if aiming { 1.0 } else { 0.0 };
    let aim_k = if !initialized || dt <= 0.0 {
        1.0
    } else {
        clamp(1.0 - 1.0 / (1.0 + 12.0 * dt), 0.0, 1.0)
    };
    aim_blend = lerp(aim_blend, aim_goal, aim_k);

    let normal_fov = 58.0;
    let aim_fov = 42.0;
    let fov = lerp(normal_fov, aim_fov, aim_blend);
    let aim_dist = min(distance, 2.6);
    let eff_dist = lerp(distance, aim_dist, aim_blend);

    let sin_y = sin(yaw);
    let cos_y = cos(yaw);
    let sin_p = sin(pitch);
    let cos_p = cos(pitch);

    // Vetor frontal e lateral horizontais da câmera
    let fwd_x = -sin_y;
    let fwd_z = -cos_y;
    let right_x = cos_y;
    let right_z = -sin_y;

    // Direção de olhar em 3D
    let look_x = fwd_x * cos_p;
    let look_y = sin_p;
    let look_z = fwd_z * cos_p;

    let shoulder_x = 0.42;
    let shoulder_y = 1.52;

    let target_x = ctx.player_pos_x + right_x * shoulder_x;
    let target_y = ctx.player_pos_y + shoulder_y;
    let target_z = ctx.player_pos_z + right_z * shoulder_x;

    let desired_px = target_x - look_x * eff_dist;
    let desired_py = max(target_y - look_y * eff_dist, ctx.player_pos_y + 0.45);
    let desired_pz = target_z - look_z * eff_dist;

    if !initialized || dt <= 0.0 {
        cur_tx = target_x;
        cur_ty = target_y;
        cur_tz = target_z;
        cur_px = desired_px;
        cur_py = desired_py;
        cur_pz = desired_pz;
        initialized = true;
    } else {
        let follow_k = clamp(1.0 - 1.0 / (1.0 + 18.0 * dt), 0.0, 1.0);
        let pos_k = clamp(1.0 - 1.0 / (1.0 + 16.0 * dt), 0.0, 1.0);
        cur_tx = lerp(cur_tx, target_x, follow_k);
        cur_ty = lerp(cur_ty, target_y, follow_k);
        cur_tz = lerp(cur_tz, target_z, follow_k);
        cur_px = lerp(cur_px, desired_px, pos_k);
        cur_py = lerp(cur_py, desired_py, pos_k);
        cur_pz = lerp(cur_pz, desired_pz, pos_k);
    }

    set_pos(cur_px, cur_py, cur_pz);
    set_look_at(cur_tx, cur_ty, cur_tz);
    set_camera_fov(fov);
}
