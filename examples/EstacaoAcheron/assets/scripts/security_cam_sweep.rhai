// Câmera de vigilância CCTV fazendo varredura lenta do corredor

let base_yaw = 0.0;
let initialized = false;

fn on_start(ctx) {
    initialized = true;
}

fn on_update(ctx) {
    let sweep = sin(ctx.time * 0.55 + ctx.pos_x * 2.1) * 0.42;
    set_rotation_y(base_yaw + sweep);
}
