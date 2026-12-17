// Beacon Pulse: warm breathing lantern glow.

fn on_start(ctx) {
    set_color(1.0, 0.65, 0.25);
    set_roughness(0.35);
    log("Beacon online: " + ctx.entity_name);
}

fn on_update(ctx) {
    let breath = 0.5 + 0.5 * sin(ctx.time * 1.6);
    let r = 1.0;
    let g = lerp(0.42, 0.68, breath);
    let b = lerp(0.10, 0.26, breath);
    let strength = lerp(1.5, 6.5, breath);
    set_emission(r, g, b, strength);
}
