// Lâmpada fluorescente com falha elétrica estilo horror industrial (Dead Space)

let phase = 0.0;

fn on_start(ctx) {
    phase = ctx.pos_z * 1.7 + ctx.pos_x * 2.3;
}

fn on_update(ctx) {
    let t = ctx.time + phase;
    let w1 = sin(t * 21.0);
    let w2 = sin(t * 47.0 + 1.3);
    let gate = sin(t * 1.35);
    let strength = 15.0;
    if gate < -0.55 {
        if w1 * w2 > 0.15 {
            strength = 1.2;
        } else {
            strength = 9.5;
        }
    } else if w2 > 0.92 {
        strength = 5.0;
    }
    set_emission(0.76, 0.92, 1.0, strength);
}
