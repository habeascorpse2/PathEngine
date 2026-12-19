// Sinalizador de quarentena vermelho pulsante

fn on_update(ctx) {
    let strobe = 0.5 + 0.5 * sin(ctx.time * 4.4);
    let intensity = 0.8 + strobe * strobe * 16.0;
    set_emission(1.0, 0.07, 0.06, intensity);
}
