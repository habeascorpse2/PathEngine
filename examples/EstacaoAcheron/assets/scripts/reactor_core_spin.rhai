// Núcleo de Singularidade do Reator — rotação contínua e pulso térmico de plasma

let base_y = 1.85;

fn on_start(ctx) {
    base_y = ctx.pos_y;
}

fn on_update(ctx) {
    rotate_y(0.95 * ctx.dt);
    let pulse = 0.5 + 0.5 * sin(ctx.time * 2.8);
    let r = lerp(1.0, 1.0, pulse);
    let g = lerp(0.38, 0.62, pulse);
    let b = lerp(0.08, 0.22, pulse);
    let strength = lerp(12.0, 22.0, pulse);
    set_emission(r, g, b, strength);
    let bob = sin(ctx.time * 1.9) * 0.06;
    set_pos(ctx.pos_x, base_y + bob, ctx.pos_z);
}
