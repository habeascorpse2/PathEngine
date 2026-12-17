//! Dedicated Floating Audio Studio & Mixer Window.

use egui::{Color32, RichText, ScrollArea, Slider, TextEdit, Ui, Vec2};
use engine_core::EntityId;
use scene::AudioComp;

use crate::asset_manager::import_any_asset;
use crate::engine_state::EngineState;

/// Persistent UI state for the floating Audio Studio & Mixer window.
#[derive(Debug, Clone)]
pub struct AudioWindowState {
    pub selected_clip: String,
    pub preview_volume: f32,
    pub preview_pitch: f32,
    pub search: String,
    pub status: Option<String>,
}

impl Default for AudioWindowState {
    fn default() -> Self {
        Self {
            selected_clip: "coin".to_string(),
            preview_volume: 0.75,
            preview_pitch: 1.0,
            search: String::new(),
            status: None,
        }
    }
}

/// Renders the dedicated floating Audio Studio & Mixer window.
pub fn draw_audio_window(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut EngineState,
    audio_state: &mut AudioWindowState,
) {
    if !*open {
        return;
    }

    let screen_max = ctx.content_rect().size() - Vec2::splat(24.0);
    egui::Window::new("Estúdio de Áudio & Mixer")
        .id(egui::Id::unique("studio_win_audio"))
        .open(open)
        .default_size([720.0, 480.0])
        .min_size([520.0, 320.0])
        .max_size(screen_max)
        .vscroll(false)
        .hscroll(false)
        .resizable(true)
        .collapsible(true)
        .show(ctx, |ui| {
            draw_audio_window_contents(ui, state, audio_state);
        });
}

fn draw_audio_window_contents(
    ui: &mut Ui,
    state: &mut EngineState,
    audio_state: &mut AudioWindowState,
) {
    // Master Mixer Bar
    ui.horizontal_wrapped(|ui| {
        let active_badge = if state.audio.is_output_active() {
            RichText::new("● Saída Ativa").color(Color32::from_rgb(120, 235, 160))
        } else {
            RichText::new("○ Headless").color(Color32::GRAY)
        };
        ui.label(active_badge);
        ui.separator();

        let mut master = state.audio.master_volume();
        if ui
            .add(Slider::new(&mut master, 0.0..=1.5).text("Master"))
            .changed()
        {
            state.audio.set_master_volume(master);
        }
        let mut muted = state.audio.is_muted();
        if ui.checkbox(&mut muted, "Mudo").changed() {
            state.audio.set_muted(muted);
        }
        ui.label(
            RichText::new(format!("Vozes: {}", state.audio.active_voice_count()))
                .monospace()
                .color(Color32::from_rgb(175, 210, 235)),
        );
        if ui.button("⏹ Parar Tudo").clicked() {
            state.audio.stop_all();
        }
        if ui.button("+ Importar .WAV...").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Áudio WAV", &["wav"])
                .pick_file()
            {
                match import_any_asset(&path, state) {
                    Ok(msg) => {
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            audio_state.selected_clip = stem.to_string();
                        }
                        audio_state.status = Some(msg);
                    }
                    Err(err) => audio_state.status = Some(err),
                }
            }
        }
    });

    if let Some(msg) = &audio_state.status {
        ui.label(RichText::new(msg).size(11.5).color(Color32::from_rgb(160, 225, 185)));
    }
    ui.separator();

    let max_rect = ui.available_rect_before_wrap();
    let total_w = max_rect.width().max(320.0);
    let total_h = max_rect.height().max(120.0);
    let left_w = (total_w * 0.42).clamp(180.0, 300.0);
    let sep_w = 12.0;
    let right_w = (total_w - left_w - sep_w).max(120.0);

    let left_rect = egui::Rect::from_min_size(max_rect.min, Vec2::new(left_w, total_h));
    let right_rect = egui::Rect::from_min_size(
        egui::pos2(max_rect.min.x + left_w + sep_w, max_rect.min.y),
        Vec2::new(right_w, total_h),
    );
    ui.painter().vline(
        max_rect.min.x + left_w + sep_w * 0.5,
        max_rect.y_range(),
        egui::Stroke::new(1.0, Color32::from_rgb(44, 50, 62)),
    );

    // LEFT: Sound Bank
    ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
        ui.set_clip_rect(left_rect.intersect(ui.clip_rect()));
        ui.label(RichText::new("Banco de Clipes").strong());
        ui.add(
            TextEdit::singleline(&mut audio_state.search)
                .desired_width((left_w - 8.0).max(80.0))
                .hint_text("Buscar áudio..."),
        );

        let filter = audio_state.search.trim().to_ascii_lowercase();
        let clips = state.audio.available_clips();
        let clips_h = ui.available_height().max(48.0);
        ScrollArea::vertical()
            .id_salt("audio_win_clips_scroll")
            .max_height(clips_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for clip_name in clips {
                    if !filter.is_empty() && !clip_name.to_ascii_lowercase().contains(&filter) {
                        continue;
                    }
                    let selected = audio_state.selected_clip == clip_name;
                    ui.horizontal(|ui| {
                        if ui.small_button("▶").clicked() {
                            audio_state.selected_clip = clip_name.clone();
                            state.audio.play_2d(
                                &clip_name,
                                audio_state.preview_volume,
                                audio_state.preview_pitch,
                                false,
                            );
                        }
                        if ui
                            .selectable_label(selected, format!("♪ {clip_name}"))
                            .clicked()
                        {
                            audio_state.selected_clip = clip_name;
                        }
                    });
                }
            });
    });

    // RIGHT: Clip Preview & Scene Audio Emitters
    ui.scope_builder(egui::UiBuilder::new().max_rect(right_rect), |ui| {
        ui.set_clip_rect(right_rect.intersect(ui.clip_rect()));
        ui.label(
            RichText::new(format!("Clipe Selecionado: ♪ {}", audio_state.selected_clip))
                .strong()
                .color(Color32::from_rgb(130, 220, 255)),
        );
        ui.add(Slider::new(&mut audio_state.preview_volume, 0.0..=1.5).text("Volume Preview"));
        ui.add(Slider::new(&mut audio_state.preview_pitch, 0.5..=2.0).text("Pitch"));
        ui.horizontal_wrapped(|ui| {
            if ui.button("▶ Tocar 2D").clicked() {
                state.audio.play_2d(
                    &audio_state.selected_clip,
                    audio_state.preview_volume,
                    audio_state.preview_pitch,
                    false,
                );
            }
            if let Some(sel_id) = state.selected_entity {
                if ui.button("Anexar ao Objeto Selecionado").clicked() {
                    if let Some(n) = state.scene.get_mut(sel_id) {
                        n.audio = Some(AudioComp {
                            clip_name: audio_state.selected_clip.clone(),
                            volume: audio_state.preview_volume,
                            pitch: audio_state.preview_pitch,
                            looping: false,
                            spatial_3d: true,
                            min_distance: 1.5,
                            max_distance: 30.0,
                            playing: true,
                        });
                    }
                    audio_state.status = Some("Emissor de áudio anexado ao selecionado.".to_string());
                }
            }
        });

        ui.separator();
        ui.label(RichText::new("Emissores de Áudio na Cena (tocam no Play)").strong());

        let mut emitter_ids: Vec<EntityId> = state
            .scene
            .nodes()
            .iter()
            .filter_map(|(&id, n)| n.audio.as_ref().map(|_| id))
            .collect();
        emitter_ids.sort_unstable();

        let emitters_h = ui.available_height().max(48.0);
        ScrollArea::vertical()
            .id_salt("audio_win_emitters_scroll")
            .max_height(emitters_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if emitter_ids.is_empty() {
                    ui.label(
                        RichText::new("Nenhum objeto com AudioComp na cena.")
                            .color(Color32::GRAY),
                    );
                    return;
                }
                for eid in emitter_ids {
                    let Some((ename, mut comp)) = state
                        .scene
                        .get(eid)
                        .and_then(|n| n.audio.clone().map(|a| (n.name.clone(), a)))
                    else {
                        continue;
                    };
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(state.selected_entity == Some(eid), format!("♪ {ename}"))
                                .clicked()
                            {
                                state.select_entity(Some(eid));
                            }
                            ui.label(
                                RichText::new(&comp.clip_name)
                                    .monospace()
                                    .color(Color32::from_rgb(175, 225, 195)),
                            );
                            if ui.small_button("▶ Testar").clicked() && !comp.clip_name.is_empty() {
                                let pos = state.scene.world_position(eid);
                                if comp.spatial_3d {
                                    state.audio.play_3d(
                                        &comp.clip_name,
                                        pos,
                                        comp.volume,
                                        comp.pitch,
                                        false,
                                        comp.min_distance,
                                        comp.max_distance,
                                    );
                                } else {
                                    state.audio.play_2d(&comp.clip_name, comp.volume, comp.pitch, false);
                                }
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut comp.playing, "Play Auto");
                            ui.checkbox(&mut comp.looping, "Loop");
                            ui.checkbox(&mut comp.spatial_3d, "3D");
                            ui.add(Slider::new(&mut comp.volume, 0.0..=1.5).text("Vol"));
                        });
                    });
                    if let Some(n) = state.scene.get_mut(eid) {
                        n.audio = Some(comp);
                    }
                }
            });
    });

    ui.allocate_space(Vec2::new(total_w, total_h));
}
