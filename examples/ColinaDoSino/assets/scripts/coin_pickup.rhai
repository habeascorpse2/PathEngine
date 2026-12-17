// Moeda dourada colecionável via script Rhai

let base_x = 0.0;
let base_y = 0.75;
let base_z = 0.0;
let collected = false;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_y = ctx.pos_y;
    base_z = ctx.pos_z;
}

fn on_update(ctx) {
    if collected {
        return;
    }

    rotate_y(2.8 * ctx.dt);
    let y = base_y + 0.11 * sin(ctx.time * 3.2 + base_x + base_z);
    set_pos(base_x, y, base_z);

    if ctx.distance_to_player < 1.15 {
        collected = true;
        add_global("coins", 1.0);
        add_global("score", 100.0);
        play_sound("coin", 0.85);
        set_enabled(false);
    }
}
