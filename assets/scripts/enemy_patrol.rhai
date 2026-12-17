// Inimigo patrulheiro (Goombo / Koopino) totalmente em Rhai
let IS_KOOPINO = false;
let AXIS_X = 1.0;
let AXIS_Z = 0.0;
let RANGE = 2.4;

let base_x = 0.0;
let base_y = 0.0;
let base_z = 0.0;
let dir = 1.0;
let offset = 0.0;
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

    let spd = if IS_KOOPINO { 1.75 } else { 1.45 };
    offset += dir * spd * ctx.dt;
    if offset > RANGE {
        offset = RANGE;
        dir = -1.0;
    } else if offset < -RANGE {
        offset = -RANGE;
        dir = 1.0;
    }

    let ex = base_x + AXIS_X * offset;
    let ez = base_z + AXIS_Z * offset;
    let bob = abs(sin(ctx.time * 7.0 + base_x)) * 0.06;
    set_pos(ex, base_y + bob, ez);

    // Bola de fogo ou garra do Marco Gato
    let fb_dist = distance_to_prefix("Projetil_fireball_");
    let cat_hit = get_global("cat_swipe") > 0.0 && ctx.distance_to_player < 1.65;
    if fb_dist < 0.95 || cat_hit {
        defeated = true;
        add_global("score", 200.0);
        play_sound("stomp", 0.85);
        set_enabled(false);
        return;
    }

    let dx = ctx.player_pos_x - ex;
    let dz = ctx.player_pos_z - ez;
    let horiz = sqrt(dx * dx + dz * dz);
    let dy = ctx.player_pos_y - base_y;

    if horiz < 0.88 && dy > 0.55 && dy < 1.45 && ctx.player_vy < -0.1 {
        defeated = true;
        set_player_vy(9.2);
        add_global("score", 200.0);
        play_sound("stomp", 0.9);
        set_enabled(false);
    } else if horiz < 0.72 && dy >= -0.25 && dy <= 0.55 {
        add_global("hit_player", 1.0);
    }
}
