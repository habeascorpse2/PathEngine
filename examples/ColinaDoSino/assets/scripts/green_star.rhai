// Estrela Verde colecionável (1 de 3 por fase) via script Rhai

let base_x = 0.0;
let base_y = 2.75;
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

    rotate_y(1.8 * ctx.dt);
    let bob = sin(ctx.time * 2.5 + base_x) * 0.16;
    set_pos(base_x, base_y + bob, base_z);

    let pulse = 0.5 + 0.5 * sin(ctx.time * 4.0);
    set_emission(0.15, 1.0, 0.35, 3.0 + pulse * 3.0);

    if ctx.distance_to_player < 1.35 {
        collected = true;
        add_global("stars", 1.0);
        add_global("score", 1000.0);
        play_sound("star_get", 0.95);
        set_enabled(false);
    }
}
