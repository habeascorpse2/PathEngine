// Planta Piranha no Cano — emerge/submerge e interage via script Rhai

let base_x = 0.0;
let base_y = 1.4;
let base_z = 0.0;
let defeated = false;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_y = ctx.pos_y;
    base_z = ctx.pos_z;
}

fn on_update(ctx) {
    if defeated {
        return;
    }

    let cycle = sin(ctx.time * 1.5 + base_x * 0.7);
    let y = base_y + (if cycle > 0.0 { cycle * 0.75 } else { cycle * 0.25 });
    set_pos(base_x, y, base_z);
    rotate_y(0.6 * ctx.dt);

    if distance_to_prefix("Projetil_fireball_") < 1.05 {
        defeated = true;
        add_global("score", 300.0);
        play_sound("stomp", 0.85);
        set_enabled(false);
        return;
    }

    if cycle > 0.15 && ctx.distance_to_player < 0.95 {
        add_global("hit_player", 1.0);
    }
}
