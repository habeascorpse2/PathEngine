// Trampolim / Mola impulsionadora via script Rhai

let base_x = 0.0;
let base_y = 0.13;
let base_z = 0.0;
let bounce_t = 0.0;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_y = ctx.pos_y;
    base_z = ctx.pos_z;
}

fn on_update(ctx) {
    if bounce_t > 0.0 {
        bounce_t -= ctx.dt;
        let sy = 1.0 + sin((bounce_t / 0.25) * 3.14159) * 0.55;
        set_scale(1.0, sy, 1.0);
        if bounce_t <= 0.0 {
            set_scale(1.0, 1.0, 1.0);
        }
    }

    let dx = abs(ctx.player_pos_x - base_x);
    let dz = abs(ctx.player_pos_z - base_z);
    let py = ctx.player_pos_y;
    if dx < 0.85 && dz < 0.85 && py >= (base_y - 0.2) && py <= (base_y + 0.75) && ctx.player_vy < 5.0 {
        set_player_vy(14.5);
        bounce_t = 0.25;
        play_sound("spring", 0.9);
    }
}
