// Controle em 3ª Pessoa dirigido por script (Aegis / Lyra)

fn on_update(ctx) {
    if !is_active_character() {
        return;
    }

    let fx = 0.0;
    let fz = 0.0;
    if is_key_down("W") {
        fx += ctx.cam_fwd_x;
        fz += ctx.cam_fwd_z;
    }
    if is_key_down("S") {
        fx -= ctx.cam_fwd_x;
        fz -= ctx.cam_fwd_z;
    }
    if is_key_down("D") {
        fx += ctx.cam_right_x;
        fz += ctx.cam_right_z;
    }
    if is_key_down("A") {
        fx -= ctx.cam_right_x;
        fz -= ctx.cam_right_z;
    }

    let mag = sqrt(fx * fx + fz * fz);
    let spd = if is_key_down("Shift") {
        ctx.sprint_speed
    } else {
        ctx.move_speed
    };

    let vx = if mag > 0.001 { (fx / mag) * spd } else { 0.0 };
    let vz = if mag > 0.001 { (fz / mag) * spd } else { 0.0 };
    let jump = is_key_just_pressed("Space");

    move_character(vx, vz, jump, true);
    set_hud(
        "▶ " + ctx.entity_name + " (Controlado via Script Rhai)",
        "WASD Mover | Shift Correr | Espaço Pular | E Interagir | Tab Trocar Personagem",
    );
}
