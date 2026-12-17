// Bloco de Interrogação (?) configurável via script Rhai
let REWARD = "coin"; // "coin", "super", "fire", "cat"

let base_x = 0.0;
let base_y = 2.65;
let base_z = 0.0;
let used = false;
let bump_timer = 0.0;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_y = ctx.pos_y;
    base_z = ctx.pos_z;
}

fn on_update(ctx) {
    if bump_timer > 0.0 {
        bump_timer -= ctx.dt;
        let p = bump_timer / 0.22;
        let lift = sin(p * 3.14159) * 0.26;
        set_pos(base_x, base_y + lift, base_z);
        if bump_timer <= 0.0 {
            set_pos(base_x, base_y, base_z);
        }
    }

    if used {
        return;
    }

    let dx = abs(ctx.player_pos_x - base_x);
    let dz = abs(ctx.player_pos_z - base_z);
    let py = ctx.player_pos_y;
    let hit_below = dx < 0.78 && dz < 0.78 && py > (base_y - 1.55) && py < (base_y - 0.1) && ctx.player_vy > 0.2;
    let hit_gp = get_global("player_gp") > 0.5 && dx < 0.85 && dz < 0.85 && abs(py - (base_y + 0.48)) < 0.45;

    if hit_below || hit_gp {
        used = true;
        bump_timer = 0.22;
        if hit_below {
            set_player_vy(-1.6);
        }
        set_color(0.46, 0.34, 0.22);
        set_metallic(0.2);
        set_roughness(0.55);

        if REWARD == "coin" {
            add_global("coins", 1.0);
            add_global("score", 100.0);
            play_sound("coin", 0.85);
        } else {
            let r = 0.95;
            let g = 0.15;
            let b = 0.15;
            if REWARD == "fire" {
                r = 1.0; g = 0.48; b = 0.08;
            } else if REWARD == "cat" {
                r = 1.0; g = 0.82; b = 0.12;
            }
            spawn_object(
                "powerup_" + REWARD,
                base_x, base_y + 1.0, base_z,
                0.0, 0.0, 0.0,
                r, g, b,
                0.34,
                25.0,
            );
            play_sound("powerup_spawn", 0.9);
        }
        play_sound("block_bump", 0.8);
    }
}
