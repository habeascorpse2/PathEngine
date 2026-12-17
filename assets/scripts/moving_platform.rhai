// Plataforma flutuante móvel com transporte do jogador via script Rhai
let AXIS_X = 1.0;
let AXIS_Z = 0.0;
let AMPLITUDE = 2.2;
let SPEED = 1.35;
let PHASE = 0.0;

let base_x = 0.0;
let base_y = 0.45;
let base_z = -17.6;
let prev_x = 0.0;
let prev_z = -17.6;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_y = ctx.pos_y;
    base_z = ctx.pos_z;
    prev_x = base_x;
    prev_z = base_z;
}

fn on_update(ctx) {
    let off = sin(ctx.time * SPEED + PHASE) * AMPLITUDE;
    let nx = base_x + AXIS_X * off;
    let nz = base_z + AXIS_Z * off;
    set_pos(nx, base_y, nz);

    let dx = nx - prev_x;
    let dz = nz - prev_z;
    prev_x = nx;
    prev_z = nz;

    if ctx.player_grounded && ctx.dt > 0.0001 {
        let on_top_x = abs(ctx.player_pos_x - nx) < 1.85;
        let on_top_z = abs(ctx.player_pos_z - nz) < 1.55;
        let on_top_y = ctx.player_pos_y >= (base_y + 0.1) && ctx.player_pos_y <= (base_y + 0.9);
        if on_top_x && on_top_z && on_top_y {
            set_global("carry_vx", dx / ctx.dt);
            set_global("carry_vz", dz / ctx.dt);
        }
    }
}
