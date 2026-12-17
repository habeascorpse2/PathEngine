// Controlador completo de Marco — Colina do Sino (Fase 1-1) em Rhai

let start_x = 0.0;
let start_y = 0.79;
let start_z = 13.5;

let power_state = "normal";
let last_visual = "";
let invuln_timer = 0.0;
let fire_cd = 0.0;
let gp_phase = 0;
let gp_timer = 0.0;
let facing_x = 0.0;
let facing_z = -1.0;
let stage_time = 0.0;
let banner_timer = 0.0;

fn apply_power_visual(state_name) {
    if state_name == "normal" {
        set_scale(1.0, 1.0, 1.0);
        set_child_pbr("Marco_Cap", 0.90, 0.09, 0.11, 0.25);
        set_child_pbr("Marco_Shirt", 0.90, 0.09, 0.11, 0.35);
        set_child_pbr("Marco_Overalls", 0.11, 0.26, 0.85, 0.45);
        set_child_pbr("Marco_Gloves", 0.96, 0.96, 0.96, 0.35);
    } else if state_name == "super" {
        set_scale(1.18, 1.18, 1.18);
        set_child_pbr("Marco_Cap", 0.90, 0.09, 0.11, 0.25);
        set_child_pbr("Marco_Shirt", 0.90, 0.09, 0.11, 0.35);
        set_child_pbr("Marco_Overalls", 0.11, 0.26, 0.85, 0.45);
        set_child_pbr("Marco_Gloves", 0.96, 0.96, 0.96, 0.35);
    } else if state_name == "fire" {
        set_scale(1.18, 1.18, 1.18);
        set_child_pbr("Marco_Cap", 0.96, 0.96, 0.94, 0.22);
        set_child_pbr("Marco_Shirt", 0.96, 0.96, 0.94, 0.30);
        set_child_pbr("Marco_Overalls", 0.90, 0.11, 0.11, 0.40);
        set_child_pbr("Marco_Gloves", 0.98, 0.55, 0.15, 0.35);
    } else if state_name == "cat" {
        set_scale(1.18, 1.18, 1.18);
        set_child_pbr("Marco_Cap", 0.98, 0.78, 0.16, 0.30);
        set_child_pbr("Marco_Shirt", 0.98, 0.78, 0.16, 0.35);
        set_child_pbr("Marco_Overalls", 0.95, 0.65, 0.12, 0.45);
        set_child_pbr("Marco_Gloves", 0.98, 0.85, 0.30, 0.35);
    }
}

fn on_start(ctx) {
    start_x = ctx.pos_x;
    start_y = ctx.pos_y;
    start_z = ctx.pos_z;
    set_global("coins", 0.0);
    set_global("stars", 0.0);
    set_global("score", 0.0);
    set_global("lives", 3.0);
    set_global("hit_player", 0.0);
    set_global("goal_reached", 0.0);
    set_global("player_gp", 0.0);
    set_global("cat_swipe", 0.0);
    set_global("carry_vx", 0.0);
    set_global("carry_vz", 0.0);
    set_global("power_tier", 0.0);
    set_global_str("grant_powerup", "");
    clear_banner();
}

fn on_update(ctx) {
    if !is_active_character() {
        return;
    }

    if is_key_just_pressed("R") {
        reload_scene();
        return;
    }

    stage_time += ctx.dt;
    invuln_timer = if invuln_timer > ctx.dt { invuln_timer - ctx.dt } else { 0.0 };
    fire_cd = if fire_cd > ctx.dt { fire_cd - ctx.dt } else { 0.0 };

    let swipe_t = get_global("cat_swipe");
    if swipe_t > 0.0 {
        set_global("cat_swipe", if swipe_t > ctx.dt { swipe_t - ctx.dt } else { 0.0 });
    }

    // Receber power-up coletado
    let reward = get_global_str("grant_powerup");
    if reward != "" {
        set_global_str("grant_powerup", "");
        if reward == "super" && power_state == "normal" {
            power_state = "super";
        } else if reward == "fire" {
            power_state = "fire";
        } else if reward == "cat" {
            power_state = "cat";
        } else if power_state == "normal" {
            power_state = "super";
        }
    }

    // Receber dano de inimigo
    if get_global("hit_player") > 0.5 {
        set_global("hit_player", 0.0);
        if invuln_timer <= 0.0 {
            if power_state != "normal" {
                power_state = "normal";
                invuln_timer = 1.6;
                set_player_vy(6.0);
                play_sound("hurt", 0.85);
            } else {
                let lives = get_global("lives") - 1.0;
                set_global("lives", lives);
                invuln_timer = 1.8;
                play_sound("hurt", 0.90);
                teleport_player(start_x, start_y + 0.35, start_z);
                if lives <= 0.0 {
                    set_global("lives", 3.0);
                    set_global("score", 0.0);
                    set_banner("VIDAS ESGOTADAS", "Fase reiniciada no ponto inicial");
                    banner_timer = 2.0;
                }
            }
        }
    }

    if banner_timer > 0.0 {
        banner_timer -= ctx.dt;
        if banner_timer <= 0.0 && get_global("goal_reached") < 0.5 {
            clear_banner();
        }
    }

    if power_state != last_visual {
        apply_power_visual(power_state);
        last_visual = power_state;
        set_global("power_tier", if power_state == "normal" { 0.0 } else { 1.0 });
    }

    let power_label = if power_state == "super" {
        "Super Marco"
    } else if power_state == "fire" {
        "Flor de Fogo"
    } else if power_state == "cat" {
        "Gato (Super Sino)"
    } else {
        "Padrão"
    };

    let coins_i = int(get_global("coins"));
    let stars_i = int(get_global("stars"));
    let score_i = int(get_global("score"));
    let lives_i = int(get_global("lives"));
    let time_i = int(stage_time);

    let stars_txt = "";
    let s_idx = 0;
    while s_idx < 3 {
        stars_txt += if s_idx < stars_i { "★ " } else { "☆ " };
        s_idx += 1;
    }

    set_hud(
        "▶ Marco | Poder: " + power_label + " | Moedas: " + coins_i + " | Estrelas: " + stars_txt,
        "Pontos: " + score_i + " | Vidas: " + lives_i + " | Tempo: " + time_i + "s",
    );

    if get_global("goal_reached") > 0.5 {
        move_character(0.0, 0.0, false, false);
        return;
    }

    // Queda fora da ilha
    if ctx.player_pos_y < -4.0 {
        let lives = get_global("lives") - 1.0;
        set_global("lives", if lives <= 0.0 { 3.0 } else { lives });
        play_sound("hurt", 0.9);
        teleport_player(start_x, start_y + 0.35, start_z);
        return;
    }

    // Movimento relativo à câmera (Mouse & Teclado)
    let fx = 0.0;
    let fz = 0.0;
    if is_key_down("W") { fx += ctx.cam_fwd_x; fz += ctx.cam_fwd_z; }
    if is_key_down("S") { fx -= ctx.cam_fwd_x; fz -= ctx.cam_fwd_z; }
    if is_key_down("D") { fx += ctx.cam_right_x; fz += ctx.cam_right_z; }
    if is_key_down("A") { fx -= ctx.cam_right_x; fz -= ctx.cam_right_z; }

    let mag = sqrt(fx * fx + fz * fz);
    if mag > 0.01 {
        facing_x = fx / mag;
        facing_z = fz / mag;
    }

    let base_spd = if is_key_down("Shift") {
        let s = ctx.sprint_speed;
        if power_state == "cat" { s * 1.25 } else { s }
    } else {
        ctx.move_speed
    };

    let vx = if mag > 0.01 { facing_x * base_spd } else { 0.0 };
    let vz = if mag > 0.01 { facing_z * base_spd } else { 0.0 };
    let mut_jump = is_key_just_pressed("Space");

    // Salto Longo (Ctrl + Espaço no chão em movimento)
    if ctx.player_grounded && is_key_down("ctrl") && mut_jump && mag > 0.1 {
        vx = facing_x * (ctx.sprint_speed * 1.45);
        vz = facing_z * (ctx.sprint_speed * 1.45);
        set_player_vy(7.8);
    }

    // Ground Pound (Ctrl no ar)
    if !ctx.player_grounded && is_key_just_pressed("ctrl") && gp_phase == 0 {
        gp_phase = 1;
        gp_timer = 0.12;
        set_player_vy(0.5);
    }

    if gp_phase == 1 {
        gp_timer -= ctx.dt;
        vx = 0.0;
        vz = 0.0;
        set_player_vy(0.0);
        if gp_timer <= 0.0 {
            gp_phase = 2;
            set_global("player_gp", 1.0);
            set_player_vy(-18.5);
        }
    } else if gp_phase == 2 {
        vx = 0.0;
        vz = 0.0;
        if ctx.player_grounded {
            gp_phase = 3;
            gp_timer = 0.14;
            play_sound("land", 0.9);
        }
    } else if gp_phase == 3 {
        gp_timer -= ctx.dt;
        vx = 0.0;
        vz = 0.0;
        if gp_timer <= 0.0 {
            gp_phase = 0;
            set_global("player_gp", 0.0);
        }
    }

    // Habilidades dos Power-Ups (F ou Botão Esquerdo do Mouse)
    if (is_key_just_pressed("F") || is_mouse_just_pressed("left")) && fire_cd <= 0.0 {
        if power_state == "fire" {
            fire_cd = 0.35;
            spawn_object(
                "fireball",
                ctx.player_pos_x + facing_x * 0.65,
                ctx.player_pos_y + 0.80,
                ctx.player_pos_z + facing_z * 0.65,
                facing_x * 11.5,
                2.0,
                facing_z * 11.5,
                1.0, 0.38, 0.06,
                0.18,
                2.4,
            );
            play_sound("fireball", 0.85);
        } else if power_state == "cat" {
            fire_cd = 0.42;
            vx = facing_x * (ctx.sprint_speed * 1.4);
            vz = facing_z * (ctx.sprint_speed * 1.4);
            set_global("cat_swipe", 0.25);
            play_sound("spring", 0.65);
        }
    }

    let cvx = get_global("carry_vx");
    let cvz = get_global("carry_vz");
    set_global("carry_vx", 0.0);
    set_global("carry_vz", 0.0);

    move_character(vx + cvx, vz + cvz, mut_jump, true);
}
