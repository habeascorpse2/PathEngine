// Terminal holográfico RIG com interação por tecla E (override de quarentena)

let override_active = false;

fn on_update(ctx) {
    let pulse = 0.85 + 0.15 * sin(ctx.time * 5.2);
    if ctx.distance_to_player < 2.8 && is_key_just_pressed("E") {
        override_active = !override_active;
        play_sound("chime", 0.7);
        if override_active {
            log("[USG Acheron] Override de quarentena ATIVADO.");
        } else {
            log("[USG Acheron] Quarentena RESTAURADA.");
        }
    }
    if override_active {
        set_emission(0.18, 1.0, 0.55, 6.8 * pulse);
    } else {
        set_emission(0.10, 0.84, 1.0, 6.2 * pulse);
    }
}
