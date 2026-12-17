// Mastro Final (Goal Flagpole) da Fase 1-1 em Rhai

let base_x = 0.0;
let base_y = 1.6;
let base_z = -39.5;
let cleared = false;

fn on_start(ctx) {
    base_x = ctx.pos_x;
    base_z = ctx.pos_z;
}

fn on_update(ctx) {
    if cleared {
        return;
    }

    let dx = abs(ctx.player_pos_x - base_x);
    let dz = abs(ctx.player_pos_z - base_z);
    if dx < 1.25 && dz < 1.25 && ctx.player_pos_y >= 1.2 {
        cleared = true;
        set_global("goal_reached", 1.0);
        let height_bonus = if ctx.player_pos_y > 4.5 {
            5000.0
        } else if ctx.player_pos_y > 3.0 {
            2000.0
        } else {
            800.0
        };
        let total = int(add_global("score", height_bonus));
        let stars_i = int(get_global("stars"));
        play_sound("victory", 0.95);
        set_banner(
            "★ FASE 1-1 CONCLUÍDA! ★",
            "Pontuação Final: " + total + " (Bônus Mastro: +" + int(height_bonus) + ") | Estrelas: " + stars_i + "/3 | R Reiniciar",
        );
    }
}
