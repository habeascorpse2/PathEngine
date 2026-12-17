// Bloco de Tijolo quebrável via script Rhai

let base_x = 0.0;
let base_y = 2.65;
let base_z = 0.0;
let broken = false;
let bump_timer = 0.0;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_y = ctx.pos_y;
    base_z = ctx.pos_z;
}

fn on_update(ctx) {
    if broken {
        return;
    }

    if bump_timer > 0.0 {
        bump_timer -= ctx.dt;
        let p = bump_timer / 0.18;
        let lift = sin(p * 3.14159) * 0.22;
        set_pos(base_x, base_y + lift, base_z);
        if bump_timer <= 0.0 {
            set_pos(base_x, base_y, base_z);
        }
    }

    let dx = abs(ctx.player_pos_x - base_x);
    let dz = abs(ctx.player_pos_z - base_z);
    let py = ctx.player_pos_y;
    let hit_below = dx < 0.78 && dz < 0.78 && py > (base_y - 1.55) && py < (base_y - 0.1) && ctx.player_vy > 0.2;
    let hit_gp = get_global("player_gp") > 0.5 && dx < 0.85 && dz < 0.85 && abs(py - (base_y + 0.48)) < 0.45;

    if hit_below || hit_gp {
        if hit_below {
            set_player_vy(-1.4);
        }
        if get_global("power_tier") > 0.5 || hit_gp {
            broken = true;
            add_global("score", 50.0);
            play_sound("brick_break", 0.85);
            set_enabled(false);
        } else {
            bump_timer = 0.18;
            play_sound("block_bump", 0.8);
        }
    }
}
