// Coletável de Power-Up ("super", "fire", "cat") que emerge de blocos ?

let KIND = "super";
let base_x = 0.0;
let base_y = 0.0;
let base_z = 0.0;
let collected = false;
let age = 0.0;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_y = ctx.pos_y;
    base_z = ctx.pos_z;
    if ctx.entity_name.contains("fire") {
        KIND = "fire";
    } else if ctx.entity_name.contains("cat") {
        KIND = "cat";
    } else {
        KIND = "super";
    }
}

fn on_update(ctx) {
    if collected {
        return;
    }

    age += ctx.dt;
    rotate_y(2.4 * ctx.dt);
    let hover = sin(age * 4.2) * 0.14;
    set_pos(base_x, base_y + hover, base_z);

    if ctx.distance_to_player < 1.15 {
        collected = true;
        set_global_str("grant_powerup", KIND);
        add_global("score", 1000.0);
        play_sound("powerup_get", 0.92);
        set_enabled(false);
    }
}
