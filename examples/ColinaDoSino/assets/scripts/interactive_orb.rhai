// Interactive Orb: responds to player proximity + E key or physical collision.

fn activate_orb(reason) {
    set_color(0.20, 0.95, 0.78);
    set_emission(0.15, 0.92, 1.0, 6.5);
    set_roughness(0.10);
    set_metallic(0.85);
    apply_impulse(0.0, 5.5, 0.0);
    play_sound("chime", 0.9);
    log("Interactive orb activated (" + reason + ")");
}

fn on_start(ctx) {
    set_color(0.35, 0.45, 0.95);
    set_emission(0.20, 0.35, 0.95, 1.5);
    set_roughness(0.25);
    set_metallic(0.30);
}

fn on_update(ctx) {
    if ctx.distance_to_player < 2.8 && is_key_just_pressed("E") {
        activate_orb("interact:" + ctx.entity_name);
    }
}

fn on_collision(other_name, impact_speed) {
    activate_orb("collision:" + other_name + "@" + impact_speed);
}
