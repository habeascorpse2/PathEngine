// Floating Relic: gentle sinusoidal levitation, Y rotation, and pulsing cyan/violet emission.

fn on_start(ctx) {
    set_color(0.25, 0.85, 0.95);
    set_roughness(0.15);
    set_metallic(0.8);
    log("Floating relic awakened: " + ctx.entity_name);
}

fn on_update(ctx) {
    let bob = sin(ctx.time * 2.2) * 0.35 * ctx.dt;
    translate(0.0, bob, 0.0);
    rotate_y(0.9 * ctx.dt);

    let pulse = 0.5 + 0.5 * sin(ctx.time * 2.6);
    let r = lerp(0.10, 0.68, pulse);
    let g = lerp(0.90, 0.22, pulse);
    let b = 1.0;
    let strength = lerp(2.0, 5.0, pulse);
    set_emission(r, g, b, strength);
}
