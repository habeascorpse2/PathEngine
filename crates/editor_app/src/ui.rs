//! Studio editor & Play Mode HUD built with `egui 0.38.1`.

use std::path::PathBuf;
use std::sync::Arc;

use audio::BUILTIN_CLIP_NAMES;
use egui::{
    load::SizedTexture, Area, CentralPanel, Color32, ComboBox, CornerRadius, DragValue, FontData,
    FontDefinitions, FontFamily, Frame, Id, Image, Key, Margin, Panel, Pos2, Rect, RichText,
    ScrollArea, Sense, Slider, Stroke, TextEdit, Ui, Vec2,
};
use engine_core::{
    DenoiserMode, DisneyMaterial, IntegratorMode, LightData, LightKind, MaterialPresetCategory,
    ToneMapMode, ViewportRenderMode,
};
use glam::{EulerRot, Quat, Vec3};
use renderer::RendererStats;
use scene::{
    apply_prefab_overrides, revert_prefab_instance, unpack_prefab, AudioComp, BodyKind,
    ColliderShape, FurComp, PhysicsComp, ScriptComp,
};
use scripting::LogLevel;

use crate::anim_editor::{
    draw_animation_editor, draw_skeleton_overlay, AnimationEditorState,
};
use crate::asset_manager::{
    active_assets_dir, default_example_project_dir, draw_asset_manager, import_any_asset,
    open_folder_in_file_manager, project_assets_abs_dir, AssetAction, AssetManagerState,
};
use crate::audio_window::{draw_audio_window, AudioWindowState};
use crate::dnd::{draw_active_drag_tooltip, StudioDragPayload};
use crate::engine_state::{valid_parent_candidates, EngineState, ScenePreset, SpawnPrimitiveKind};
use crate::fur::remove_fur_from_entity;
use crate::gizmo::{
    draw_gizmo_toolbar, draw_transform_gizmo, handle_gizmo_shortcuts, ray_plane_intersection,
    viewport_pos_to_ray, GizmoState,
};
use crate::hierarchy::{draw_hierarchy_panel, HierarchyAction, HierarchyState};
use crate::material_editor::{
    apply_preset_to_entity_unique, draw_material_editor_window, load_material_json,
    make_entity_material_unique, MaterialEditorState,
};
use crate::script_editor::{draw_script_editor_window, ScriptEditorState};

/// Active tab in the right-hand Inspector panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InspectorTab {
    #[default]
    Object,
    RenderPathTracer,
}

/// Active workspace tab in the bottom Studio dock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BottomTab {
    #[default]
    Assets,
    Animation,
    Console,
}

/// Persistent UI state not stored inside [`EngineState`].
#[derive(Debug, Clone)]
pub struct StudioUiState {
    pub inspector_tab: InspectorTab,
    pub bottom_tab: BottomTab,
    pub window_scripts_open: bool,
    pub window_materials_open: bool,
    pub window_audio_open: bool,
    pub window_render_options_open: bool,
    pub inspector_preset_cat: MaterialPresetCategory,
    pub inspector_preset_idx: usize,
    pub show_info_logs: bool,
    pub show_warn_logs: bool,
    pub show_error_logs: bool,
    pub hierarchy: HierarchyState,
    pub gizmo: GizmoState,
    pub anim_editor: AnimationEditorState,
    pub script_editor: ScriptEditorState,
    pub material_editor: MaterialEditorState,
    pub audio_window: AudioWindowState,
    pub asset_manager: AssetManagerState,
}

impl Default for StudioUiState {
    fn default() -> Self {
        Self {
            inspector_tab: InspectorTab::Object,
            bottom_tab: BottomTab::Assets,
            window_scripts_open: false,
            window_materials_open: false,
            window_audio_open: false,
            window_render_options_open: false,
            inspector_preset_cat: MaterialPresetCategory::All,
            inspector_preset_idx: 0,
            show_info_logs: true,
            show_warn_logs: true,
            show_error_logs: true,
            hierarchy: HierarchyState::default(),
            gizmo: GizmoState::default(),
            anim_editor: AnimationEditorState::default(),
            script_editor: ScriptEditorState::default(),
            material_editor: MaterialEditorState::default(),
            audio_window: AudioWindowState::default(),
            asset_manager: AssetManagerState::default(),
        }
    }
}

/// Per-frame UI output used by [`crate::app`] to coordinate viewport resizing,
/// cursor locking, camera input gating, and GPU readback screenshots.
#[derive(Debug, Clone)]
pub struct UiFrameOutput {
    pub viewport_rect: Rect,
    pub desired_render_size: [u32; 2],
    pub viewport_hovered: bool,
    pub viewport_clicked_in_play: bool,
    pub gizmo_consumed_pointer: bool,
    pub pick_ndc: Option<[f32; 2]>,
    pub request_screenshot: Option<PathBuf>,
}

impl Default for UiFrameOutput {
    fn default() -> Self {
        Self {
            viewport_rect: Rect::NOTHING,
            desired_render_size: [0, 0],
            viewport_hovered: false,
            viewport_clicked_in_play: false,
            gizmo_consumed_pointer: false,
            pick_ndc: None,
            request_screenshot: None,
        }
    }
}

/// Loads TrueType UI, monospace, and symbol fonts from standard system locations
/// because `egui 0.38.1` is built without `epaint_default_fonts`.
pub fn load_studio_fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();

    let mut try_add_font = |key: &str, candidates: &[&str], families: &[FontFamily]| {
        for path in candidates {
            if let Ok(bytes) = std::fs::read(path) {
                fonts
                    .font_data
                    .insert(key.to_owned(), Arc::new(FontData::from_owned(bytes)));
                for family in families {
                    fonts
                        .families
                        .entry(family.clone())
                        .or_default()
                        .push(key.to_owned());
                }
                return true;
            }
        }
        false
    };

    try_add_font(
        "studio_sans",
        &[
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        ],
        &[FontFamily::Proportional],
    );
    try_add_font(
        "studio_mono",
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/noto/NotoMono-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ],
        &[FontFamily::Monospace],
    );
    try_add_font(
        "studio_symbols_dejavu",
        &["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
        &[FontFamily::Proportional, FontFamily::Monospace],
    );
    try_add_font(
        "studio_symbols_noto",
        &["/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf"],
        &[FontFamily::Proportional, FontFamily::Monospace],
    );
    try_add_font(
        "studio_symbols2_noto",
        &["/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf"],
        &[FontFamily::Proportional, FontFamily::Monospace],
    );

    fonts
}

/// Applies the dark PathGame Studio visual theme and fonts to `ctx`.
pub fn configure_studio_theme(ctx: &egui::Context) {
    ctx.set_fonts(load_studio_fonts());
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(22, 24, 30);
    visuals.panel_fill = Color32::from_rgb(20, 22, 28);
    visuals.faint_bg_color = Color32::from_rgb(28, 31, 39);
    visuals.extreme_bg_color = Color32::from_rgb(13, 15, 19);
    visuals.selection.bg_fill = Color32::from_rgb(38, 108, 154);
    visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(100, 210, 255));
    ctx.set_visuals(visuals);
}

/// Renders the complete PathGame Studio interface and returns viewport interaction metadata.
pub fn draw_studio_ui(
    ui: &mut Ui,
    state: &mut EngineState,
    ui_state: &mut StudioUiState,
    viewport_tex_id: egui::TextureId,
    render_tex_size: [u32; 2],
    stats: RendererStats,
    adapter_name: &str,
) -> UiFrameOutput {
    let mut out = UiFrameOutput::default();

    draw_top_panel(ui, state, ui_state, stats, adapter_name, &mut out);
    draw_bottom_panel(ui, state, ui_state);
    draw_left_panel(ui, state, ui_state);
    draw_right_panel(ui, state, ui_state);
    draw_center_viewport(
        ui,
        state,
        ui_state,
        viewport_tex_id,
        render_tex_size,
        stats,
        &mut out,
    );

    // Floating dedicated tool windows (Scripts, Materiais, Áudio)
    draw_script_editor_window(
        ui.ctx(),
        &mut ui_state.window_scripts_open,
        state,
        &mut ui_state.script_editor,
    );
    draw_material_editor_window(
        ui.ctx(),
        &mut ui_state.window_materials_open,
        state,
        &mut ui_state.material_editor,
    );
    draw_audio_window(
        ui.ctx(),
        &mut ui_state.window_audio_open,
        state,
        &mut ui_state.audio_window,
    );
    draw_render_options_window(
        ui.ctx(),
        &mut ui_state.window_render_options_open,
        state,
    );

    // Floating drag-and-drop badge across panels
    draw_active_drag_tooltip(ui.ctx());

    out
}

fn refresh_after_project_change(state: &EngineState, ui_state: &mut StudioUiState) {
    ui_state.asset_manager.refresh_disk_assets();
    ui_state.script_editor.refresh_disk_scripts();
    ui_state.anim_editor.target_entity = state
        .scene
        .get(state.active_character)
        .map(|_| state.active_character);
}

fn draw_top_panel(
    ui: &mut Ui,
    state: &mut EngineState,
    ui_state: &mut StudioUiState,
    stats: RendererStats,
    adapter_name: &str,
    out: &mut UiFrameOutput,
) {
    Panel::top("top_bar")
        .frame(
            Frame::side_top_panel(ui.style())
                .inner_margin(Margin::symmetric(10, 5))
                .fill(Color32::from_rgb(17, 19, 25)),
        )
        .show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.label(
                    RichText::new("PathGame Studio")
                        .strong()
                        .color(Color32::from_rgb(102, 218, 255)),
                );
                ui.separator();

                ui.menu_button("Arquivo", |ui| {
                    if ui.button("Novo Projeto...").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            match state.create_new_project(&dir) {
                                Ok(_) => refresh_after_project_change(state, ui_state),
                                Err(err) => state.console.error("Projeto", err),
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Abrir Projeto...").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            match state.open_project_dir(&dir) {
                                Ok(_) => refresh_after_project_change(state, ui_state),
                                Err(err) => state.console.error("Projeto", err),
                            }
                        }
                        ui.close();
                    }
                    if ui
                        .button("Abrir Projeto de Exemplo (Colina do Sino)")
                        .clicked()
                    {
                        if let Some(example_dir) = default_example_project_dir() {
                            match state.open_project_dir(&example_dir) {
                                Ok(_) => refresh_after_project_change(state, ui_state),
                                Err(err) => state.console.error("Projeto", err),
                            }
                        } else {
                            state.console.warn(
                                "Projeto",
                                "Pasta 'examples/ColinaDoSino' não encontrada.",
                            );
                        }
                        ui.close();
                    }
                    if state.project_dir.is_some()
                        && ui.button("Fechar Projeto (Em Branco)").clicked()
                    {
                        state.close_project();
                        refresh_after_project_change(state, ui_state);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Importar Modelo 3D (FBX / GLB / GLTF)...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Modelos 3D (FBX, glTF, GLB)", &["fbx", "glb", "gltf"])
                            .pick_file()
                        {
                            if let Err(err) = state.import_model_file(&path) {
                                state.console.error("Importar", err);
                            } else if state.selected_entity.is_some() {
                                ui_state.anim_editor.target_entity = state.selected_entity;
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Abrir Cena JSON...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Cena PathGame JSON", &["json"])
                            .pick_file()
                        {
                            if let Err(err) = state.load_scene_file(&path) {
                                state.console.error("Cena", err);
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Salvar Cena JSON...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Cena PathGame JSON", &["json"])
                            .set_file_name("minha_cena.json")
                            .save_file()
                        {
                            match state.save_scene_file(&path) {
                                Ok(()) => state
                                    .console
                                    .info("Cena", format!("Cena salva em {}", path.display())),
                                Err(err) => state.console.error("Cena", err),
                            }
                        }
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Capturar PNG...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Imagem PNG", &["png"])
                            .set_file_name("pathgame_capture.png")
                            .save_file()
                        {
                            out.request_screenshot = Some(path);
                        }
                        ui.close();
                    }
                    if ui.button("Abrir Pasta do Projeto (assets/)").clicked() {
                        if let Some(abs) = project_assets_abs_dir() {
                            open_folder_in_file_manager(&abs);
                        } else {
                            state.console.warn(
                                "Projeto",
                                "Nenhum projeto aberto. Abra ou crie um projeto primeiro.",
                            );
                        }
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Resetar Cena Atual").clicked() {
                        state.reset_to_showcase();
                        ui_state.asset_manager.refresh_disk_assets();
                        ui_state.script_editor.refresh_disk_scripts();
                        ui.close();
                    }
                });

                ui.menu_button("Cena", |ui| {
                    ui.label(RichText::new("Carregar Preset:").size(11.5).color(Color32::GRAY));
                    for preset in [
                        ScenePreset::Empty,
                        ScenePreset::World1_1,
                        ScenePreset::PrismaticCourtyard,
                    ] {
                        if ui
                            .selectable_label(state.scene_preset == preset, preset.display_name())
                            .clicked()
                        {
                            state.load_preset(preset);
                            refresh_after_project_change(state, ui_state);
                            ui.close();
                        }
                    }
                    ui.separator();
                    ui.menu_button("Criar Objeto", |ui| {
                        for (lbl, kind) in [
                            ("Cubo", SpawnPrimitiveKind::Cube),
                            ("Esfera", SpawnPrimitiveKind::Sphere),
                            ("Cápsula", SpawnPrimitiveKind::Capsule),
                            ("Plano", SpawnPrimitiveKind::Plane),
                            ("Luz Pontual", SpawnPrimitiveKind::PointLight),
                            ("Luz de Área", SpawnPrimitiveKind::AreaLight),
                            ("Luz Direcional", SpawnPrimitiveKind::DirectionalLight),
                            ("Emissor de Áudio", SpawnPrimitiveKind::AudioEmitter),
                            ("Objeto Vazio", SpawnPrimitiveKind::Empty),
                        ] {
                            if ui.button(lbl).clicked() {
                                state.spawn_primitive(kind);
                                ui.close();
                            }
                        }
                    });
                });

                ui.menu_button("Renderização", |ui| {
                    if ui
                        .selectable_label(
                            ui_state.window_render_options_open,
                            "⚙ Opções de Renderização (Path Tracer & Janela Play)...",
                        )
                        .clicked()
                    {
                        ui_state.window_render_options_open = !ui_state.window_render_options_open;
                        ui.close();
                    }
                    ui.separator();
                    ui.label(
                        RichText::new("Editor: Rasterização Rápida | Play: Path Tracer")
                            .size(11.0)
                            .color(Color32::from_rgb(130, 220, 255)),
                    );
                    ui.menu_button("Integrador (Play)", |ui| {
                        for &mode in IntegratorMode::all() {
                            if ui
                                .selectable_label(
                                    state.render_config.integrator == mode,
                                    mode.display_name(),
                                )
                                .clicked()
                            {
                                state.render_config.integrator = mode;
                                ui.close();
                            }
                        }
                    });
                    ui.menu_button("Resolução da Janela Play", |ui| {
                        for &(lbl, w, h) in &[
                            ("360p (640×360)", 640u32, 360u32),
                            ("500p (888×500 — Padrão)", 888, 500),
                            ("720p (1280×720)", 1280, 720),
                            ("1080p (1920×1080)", 1920, 1080),
                        ] {
                            let is_curr = state.render_config.play_window_width == w
                                && state.render_config.play_window_height == h;
                            if ui.selectable_label(is_curr, lbl).clicked() {
                                state.render_config.play_window_width = w;
                                state.render_config.play_window_height = h;
                                ui.close();
                            }
                        }
                    });
                    ui.menu_button("Denoiser (Play)", |ui| {
                        let effective = state.render_config.effective_denoiser();
                        for &dm in DenoiserMode::all() {
                            if ui.selectable_label(effective == dm, dm.display_name()).clicked() {
                                state.render_config.denoiser_mode = dm;
                                state.render_config.enable_denoiser = dm != DenoiserMode::Off;
                                ui.close();
                            }
                        }
                    });
                    ui.checkbox(
                        &mut state.render_config.progressive_accumulate,
                        "Acumulação Progressiva (Play)",
                    );
                    ui.separator();
                    if ui.button("Restaurar Padrão ReSTIR (Papers)").clicked() {
                        state.render_config.apply_restir_paper_defaults();
                        ui.close();
                    }
                });

                ui.menu_button("Janelas", |ui| {
                    if ui
                        .selectable_label(ui_state.window_materials_open, "Editor de Materiais (Disney PBR)")
                        .clicked()
                    {
                        ui_state.window_materials_open = !ui_state.window_materials_open;
                        ui.close();
                    }
                    if ui
                        .selectable_label(ui_state.window_scripts_open, "Editor de Scripts (Rhai)")
                        .clicked()
                    {
                        ui_state.window_scripts_open = !ui_state.window_scripts_open;
                        if ui_state.window_scripts_open {
                            if let Some(sel) = state.selected_entity {
                                let _ = ui_state.script_editor.open_entity(&state.scene, sel);
                            }
                        }
                        ui.close();
                    }
                    if ui
                        .selectable_label(ui_state.window_audio_open, "Estúdio de Áudio & Mixer")
                        .clicked()
                    {
                        ui_state.window_audio_open = !ui_state.window_audio_open;
                        ui.close();
                    }
                    if ui
                        .selectable_label(ui_state.window_render_options_open, "Opções de Renderização")
                        .clicked()
                    {
                        ui_state.window_render_options_open = !ui_state.window_render_options_open;
                        ui.close();
                    }
                    ui.separator();
                    for (lbl, tab) in [
                        ("Aba: Projeto (Assets)", BottomTab::Assets),
                        ("Aba: Animação & Esqueleto", BottomTab::Animation),
                        ("Aba: Console", BottomTab::Console),
                    ] {
                        if ui
                            .selectable_label(ui_state.bottom_tab == tab, lbl)
                            .clicked()
                        {
                            ui_state.bottom_tab = tab;
                            ui.close();
                        }
                    }
                });

                ui.separator();

                // Compact Play / Pause / Stop buttons
                if !state.play_mode {
                    if ui
                        .button(RichText::new("▶ Play (F5)").color(Color32::from_rgb(110, 235, 145)))
                        .clicked()
                    {
                        state.enter_play_mode();
                    }
                } else {
                    let pause_lbl = if state.paused { "▶ Retomar" } else { "⏸ Pausar" };
                    if ui.button(pause_lbl).clicked() {
                        state.paused = !state.paused;
                    }
                    if ui
                        .button(RichText::new("⏹ Parar (F5)").color(Color32::from_rgb(255, 120, 110)))
                        .clicked()
                    {
                        state.exit_play_mode();
                    }
                }

                ui.separator();
                let fps = if state.last_frame_ms > 0.01 {
                    1000.0 / state.last_frame_ms
                } else {
                    0.0
                };
                let status_txt = if state.play_mode {
                    format!(
                        "{fps:.0} FPS | Play: {}×{} ({}, SPP {})",
                        state.render_config.play_window_width,
                        state.render_config.play_window_height,
                        state.render_config.integrator.display_name(),
                        stats.accum_frames
                    )
                } else {
                    format!(
                        "{fps:.0} FPS ({:.1} ms) | {adapter_name} | Editor: Raster | Play: {}p",
                        state.last_frame_ms, state.render_config.play_window_height
                    )
                };
                ui.label(
                    RichText::new(status_txt)
                        .monospace()
                        .size(11.5)
                        .color(Color32::from_rgb(175, 200, 220)),
                );
            });
        });
}

fn draw_left_panel(ui: &mut Ui, state: &mut EngineState, ui_state: &mut StudioUiState) {
    Panel::left("object_tree_panel")
        .default_size(265.0)
        .size_range(190.0..=440.0)
        .show(ui, |ui| {
            if draw_hierarchy_panel(ui, state, &mut ui_state.hierarchy)
                == HierarchyAction::PrefabSaved
            {
                ui_state.asset_manager.refresh_disk_assets();
            }
        });
}

fn draw_right_panel(ui: &mut Ui, state: &mut EngineState, ui_state: &mut StudioUiState) {
    Panel::right("inspector_panel")
        .default_size(345.0)
        .size_range(260.0..=520.0)
        .show(ui, |ui| {
            ui.heading("Inspetor");
            ui.separator();

            ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    draw_object_inspector_tab(ui, state, ui_state);
                });
        });
}

fn draw_object_inspector_tab(
    ui: &mut Ui,
    state: &mut EngineState,
    ui_state: &mut StudioUiState,
) {
    let Some(sel_id) = state.selected_entity else {
        ui.label("Selecione um objeto na Árvore de Objetos ou clique no Viewport 3D.");
        return;
    };
    let Some(snapshot) = state.scene.get(sel_id).cloned() else {
        state.selected_entity = None;
        return;
    };

    let mut transform_changed = false;
    let mut physics_changed = false;
    let mut scene_changed = false;

    // Prefab linkage banner (Unity style)
    if let Some(ref src) = snapshot.prefab_source {
        Frame::NONE
            .fill(Color32::from_rgb(24, 46, 68))
            .corner_radius(CornerRadius::same(5))
            .stroke(Stroke::new(1.0, Color32::from_rgb(80, 175, 235)))
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!("◆ Prefab: {src}"))
                        .size(11.5)
                        .color(Color32::from_rgb(135, 215, 255)),
                );
                ui.horizontal(|ui| {
                    if ui.small_button("Aplicar").clicked() {
                        match apply_prefab_overrides(&mut state.scene, sel_id) {
                            Ok(p) => {
                                ui_state.asset_manager.refresh_disk_assets();
                                state.console.info("Prefab", format!("Salvo em '{}'.", p.display()));
                            }
                            Err(err) => state.console.error("Prefab", err),
                        }
                    }
                    if ui.small_button("Reverter").clicked() {
                        match revert_prefab_instance(&mut state.scene, sel_id) {
                            Ok(nid) => {
                                state.physics.sync_from_scene(&state.scene);
                                state.scene_needs_full_rebuild = true;
                                state.select_entity(Some(nid));
                            }
                            Err(err) => state.console.error("Prefab", err),
                        }
                    }
                    if ui.small_button("Desvincular").clicked() {
                        unpack_prefab(&mut state.scene, sel_id);
                    }
                });
            });
        ui.add_space(4.0);
    } else if ui.small_button("◆ Salvar Objeto como Prefab").clicked() {
        if let Some(dir) = active_assets_dir().map(|d| d.join("Prefabs")) {
            if state.save_entity_as_prefab(sel_id, &dir).is_ok() {
                ui_state.asset_manager.refresh_disk_assets();
            }
        } else {
            state
                .console
                .warn("Prefab", "Abra ou crie um projeto antes de salvar prefabs.");
        }
    }

    // Playable character control inside Inspector
    if let Some(ref ch) = snapshot.character {
        ui.horizontal(|ui| {
            let mut active_flag = ch.active;
            if ui.checkbox(&mut active_flag, "Personagem Ativo no Play").changed() && active_flag {
                state.switch_active_character(sel_id);
            }
        });
    }

    // Basic metadata
    let mut name_buf = snapshot.name.clone();
    let mut enabled = snapshot.enabled;
    ui.horizontal(|ui| {
        ui.checkbox(&mut enabled, "Ativo");
        if ui.text_edit_singleline(&mut name_buf).changed() {
            if let Some(n) = state.scene.get_mut(sel_id) {
                n.name = name_buf;
            }
        }
    });
    if enabled != snapshot.enabled {
        if let Some(n) = state.scene.get_mut(sel_id) {
            n.enabled = enabled;
        }
        physics_changed = true;
        scene_changed = true;
    }

    // Reparent selector
    let parent_label = snapshot
        .parent
        .and_then(|pid| state.scene.get(pid))
        .map(|p| p.name.clone())
        .unwrap_or_else(|| "(Raiz)".to_string());
    let mut chosen_parent = snapshot.parent;
    let candidates = valid_parent_candidates(&state.scene, sel_id);
    ui.horizontal(|ui| {
        ui.label("Pai:");
        ComboBox::from_id_salt(("reparent_combo", sel_id.0))
            .selected_text(parent_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut chosen_parent, None, "(Raiz)");
                for (cid, cname) in &candidates {
                    ui.selectable_value(&mut chosen_parent, Some(*cid), cname);
                }
            });
    });
    if chosen_parent != snapshot.parent {
        if let Err(err) = state.scene.reparent(sel_id, chosen_parent) {
            state.console.warn("Cena", err);
        } else {
            transform_changed = true;
        }
    }

    ui.separator();

    // Transform editor
    ui.collapsing("Transform", |ui| {
        let mut pos = snapshot.local_transform.position;
        let (ry, rx, rz) = snapshot.local_transform.rotation.to_euler(EulerRot::YXZ);
        let mut euler_deg = Vec3::new(rx.to_degrees(), ry.to_degrees(), rz.to_degrees());
        let orig_euler = euler_deg;
        let mut scale = snapshot.local_transform.scale;

        ui.horizontal(|ui| {
            ui.label("Posição: ");
            transform_changed |= edit_vec3_drags(ui, &mut pos, 0.05);
        });
        ui.horizontal(|ui| {
            ui.label("Rotação°:");
            let rot_edited = edit_vec3_drags(ui, &mut euler_deg, 0.5);
            if rot_edited && (euler_deg - orig_euler).length_squared() > 1e-6 {
                let new_rot = Quat::from_euler(
                    EulerRot::YXZ,
                    euler_deg.y.to_radians(),
                    euler_deg.x.to_radians(),
                    euler_deg.z.to_radians(),
                );
                if let Some(n) = state.scene.get_mut(sel_id) {
                    n.local_transform.rotation = new_rot.normalize();
                }
                transform_changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Escala:  ");
            transform_changed |= edit_vec3_drags(ui, &mut scale, 0.02);
        });

        if let Some(n) = state.scene.get_mut(sel_id) {
            n.local_transform.position = pos;
            n.local_transform.scale = scale.max(Vec3::splat(0.001));
        }
    });

    // Per-object Disney PBR Material & Categorized Preset Picker
    if let Some(mr) = snapshot.mesh_renderer {
        ui.collapsing("Material (Disney PBR)", |ui| {
            if let Some(mat) = state.scene.get_material(mr.material_id).cloned() {
                let share_count = state
                    .scene
                    .nodes()
                    .values()
                    .filter(|n| n.mesh_renderer.is_some_and(|m| m.material_id == mr.material_id))
                    .count();
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(&mat.name).strong());
                    if share_count > 1 {
                        ui.label(
                            RichText::new(format!("(compartilhado: {share_count})"))
                                .size(11.0)
                                .color(Color32::from_rgb(245, 200, 100)),
                        );
                        if ui.small_button("Tornar Exclusivo").clicked() {
                            if let Some(new_id) = make_entity_material_unique(&mut state.scene, sel_id) {
                                ui_state.material_editor.selected_material = Some(new_id);
                                scene_changed = true;
                            }
                        }
                    }
                    if ui.small_button("Abrir Editor Completo").clicked() {
                        ui_state.material_editor.selected_material = Some(mr.material_id);
                        ui_state.window_materials_open = true;
                    }
                });

                // Quick preset category + preset selector + unique apply
                ui.horizontal(|ui| {
                    ui.label("Preset:");
                    ComboBox::from_id_salt(("insp_mat_cat", sel_id.0))
                        .selected_text(ui_state.inspector_preset_cat.label())
                        .width(105.0)
                        .show_ui(ui, |ui| {
                            for &cat in MaterialPresetCategory::all() {
                                ui.selectable_value(&mut ui_state.inspector_preset_cat, cat, cat.label());
                            }
                        });
                });
                let filtered: Vec<_> = DisneyMaterial::preset_catalog()
                    .iter()
                    .filter(|e| {
                        ui_state.inspector_preset_cat == MaterialPresetCategory::All
                            || e.category == ui_state.inspector_preset_cat
                    })
                    .collect();
                if ui_state.inspector_preset_idx >= filtered.len() {
                    ui_state.inspector_preset_idx = 0;
                }
                ui.horizontal(|ui| {
                    let pname = filtered
                        .get(ui_state.inspector_preset_idx)
                        .map(|e| e.name)
                        .unwrap_or("Vidro Claro");
                    ComboBox::from_id_salt(("insp_mat_preset", sel_id.0))
                        .selected_text(pname)
                        .width(165.0)
                        .show_ui(ui, |ui| {
                            for (i, e) in filtered.iter().enumerate() {
                                ui.selectable_value(&mut ui_state.inspector_preset_idx, i, e.name);
                            }
                        });
                    if ui.small_button("Aplicar Preset").clicked() {
                        if let Some(entry) = filtered.get(ui_state.inspector_preset_idx) {
                            let built = (entry.build)();
                            if let Some(new_mid) =
                                apply_preset_to_entity_unique(&mut state.scene, sel_id, &built)
                            {
                                ui_state.material_editor.selected_material = Some(new_mid);
                                scene_changed = true;
                            }
                        }
                    }
                });

                // Per-object quick overrides
                let active_mid = state
                    .scene
                    .get(sel_id)
                    .and_then(|n| n.mesh_renderer)
                    .map(|m| m.material_id)
                    .unwrap_or(mr.material_id);
                if let Some(mut edited) = state.scene.get_material(active_mid).cloned() {
                    let before = edited.clone();
                    ui.horizontal(|ui| {
                        ui.label("Cor Base:");
                        ui.color_edit_button_rgb(&mut edited.base_color);
                    });
                    ui.add(Slider::new(&mut edited.metallic, 0.0..=1.0).text("Metallic"));
                    ui.add(Slider::new(&mut edited.roughness, 0.01..=1.0).text("Roughness"));
                    ui.add(Slider::new(&mut edited.transmission, 0.0..=1.0).text("Transparência"));
                    ui.add(Slider::new(&mut edited.ior, 1.0..=2.5).text("IOR"));
                    ui.add(Slider::new(&mut edited.clearcoat, 0.0..=1.0).text("Clearcoat"));
                    ui.add(Slider::new(&mut edited.emission_strength, 0.0..=30.0).text("Emissão"));
                    if edited != before {
                        if let Some(target_m) = state.scene.get_material_mut(active_mid) {
                            *target_m = edited;
                            scene_changed = true;
                        }
                    }
                }
            }
        });
    }

    // Procedural Fur / Hair (`Pelos`) Editor
    if snapshot.mesh_renderer.is_some() {
        if let Some(mut fur) = snapshot.fur.clone() {
            ui.collapsing("Pelos / Fur Procedural", |ui| {
                let mut changed = false;
                changed |= ui.checkbox(&mut fur.enabled, "Ativo").changed();
                changed |= ui
                    .add(Slider::new(&mut fur.strand_count, 32..=2500).text("Qtd. Fios"))
                    .changed();
                changed |= ui
                    .add(Slider::new(&mut fur.length, 0.02..=1.2).text("Tamanho (Comp.)"))
                    .changed();
                changed |= ui
                    .add(Slider::new(&mut fur.thickness, 0.002..=0.08).text("Espessura"))
                    .changed();
                let mut segs_u32 = fur.segments as u32;
                if ui.add(Slider::new(&mut segs_u32, 2..=8).text("Segmentos")).changed() {
                    fur.segments = segs_u32 as u8;
                    changed = true;
                }
                ui.separator();
                changed |= ui.checkbox(&mut fur.gravity_enabled, "Gravidade nos Pelos").changed();
                if fur.gravity_enabled {
                    changed |= ui
                        .add(Slider::new(&mut fur.gravity_strength, 0.0..=3.0).text("Força Gravidade"))
                        .changed();
                }
                changed |= ui
                    .add(Slider::new(&mut fur.stiffness, 0.05..=1.0).text("Rigidez"))
                    .changed();
                ui.separator();
                changed |= ui.checkbox(&mut fur.animation_enabled, "Animação (Vento / Balanço)").changed();
                if fur.animation_enabled {
                    changed |= ui
                        .add(Slider::new(&mut fur.wind_strength, 0.0..=2.0).text("Intensidade"))
                        .changed();
                    changed |= ui
                        .add(Slider::new(&mut fur.wind_speed, 0.2..=8.0).text("Velocidade"))
                        .changed();
                }
                changed |= ui
                    .add(Slider::new(&mut fur.randomness, 0.0..=1.0).text("Aleatoriedade"))
                    .changed();
                ui.horizontal(|ui| {
                    ui.label("Cor Base:");
                    changed |= ui.color_edit_button_rgb(&mut fur.root_color).changed();
                    ui.label("Ponta:");
                    changed |= ui.color_edit_button_rgb(&mut fur.tip_color).changed();
                });
                changed |= ui
                    .add(Slider::new(&mut fur.roughness, 0.05..=1.0).text("Roughness"))
                    .changed();
                changed |= ui
                    .add(Slider::new(&mut fur.sheen, 0.0..=1.0).text("Sheen"))
                    .changed();

                if changed {
                    if let Some(n) = state.scene.get_mut(sel_id) {
                        n.fur = Some(fur);
                    }
                }
                if ui.small_button("Remover Pelos").clicked() {
                    remove_fur_from_entity(state, sel_id);
                }
            });
        } else if ui.small_button("+ Adicionar Pelos (Fur)").clicked() {
            if let Some(n) = state.scene.get_mut(sel_id) {
                n.fur = Some(FurComp::default());
            }
            scene_changed = true;
        }
    }

    // Light editor
    ui.separator();
    if let Some(mut light) = snapshot.light {
        ui.collapsing("Luz (LightData)", |ui| {
            let mut kind_idx = match light.kind {
                LightKind::Point => 0,
                LightKind::AreaQuad { .. } => 1,
                LightKind::Spot => 2,
                LightKind::Directional => 3,
            };
            let prev_kind_idx = kind_idx;
            ComboBox::from_id_salt(("light_kind", sel_id.0))
                .selected_text(match kind_idx {
                    0 => "Point",
                    1 => "AreaQuad",
                    2 => "Spot",
                    _ => "Directional",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut kind_idx, 0, "Point");
                    ui.selectable_value(&mut kind_idx, 1, "AreaQuad");
                    ui.selectable_value(&mut kind_idx, 2, "Spot");
                    ui.selectable_value(&mut kind_idx, 3, "Directional");
                });
            if kind_idx != prev_kind_idx {
                light.kind = match kind_idx {
                    0 => LightKind::Point,
                    1 => LightKind::AreaQuad {
                        width: 2.0,
                        height: 2.0,
                    },
                    2 => LightKind::Spot,
                    _ => LightKind::Directional,
                };
            }
            if let LightKind::AreaQuad {
                ref mut width,
                ref mut height,
            } = light.kind
            {
                ui.horizontal(|ui| {
                    ui.label("Largura / Altura:");
                    ui.add(DragValue::new(width).speed(0.05).range(0.1..=20.0));
                    ui.add(DragValue::new(height).speed(0.05).range(0.1..=20.0));
                });
            }
            ui.horizontal(|ui| {
                ui.label("Cor:");
                ui.color_edit_button_rgb(&mut light.color);
            });
            ui.add(Slider::new(&mut light.intensity, 0.0..=100.0).text("Intensidade"));
            ui.add(Slider::new(&mut light.range, 1.0..=100.0).text("Alcance"));
            if matches!(light.kind, LightKind::Spot) {
                ui.add(Slider::new(&mut light.inner_cone, 0.05..=1.4).text("Cone Interno"));
                ui.add(Slider::new(&mut light.outer_cone, 0.1..=1.55).text("Cone Externo"));
            }
            if let Some(n) = state.scene.get_mut(sel_id) {
                if n.light != Some(light) {
                    n.light = Some(light);
                    scene_changed = true;
                }
            }
            if ui.small_button("Remover Luz").clicked() {
                if let Some(n) = state.scene.get_mut(sel_id) {
                    n.light = None;
                }
                scene_changed = true;
            }
        });
    } else if ui.small_button("+ Adicionar Luz").clicked() {
        if let Some(n) = state.scene.get_mut(sel_id) {
            n.light = Some(LightData::default());
        }
        scene_changed = true;
    }

    // Physics editor
    if let Some(mut phys) = snapshot.physics {
        ui.collapsing("Física (Rapier3D)", |ui| {
            ComboBox::from_id_salt(("body_kind", sel_id.0))
                .selected_text(format!("{:?}", phys.body_kind))
                .show_ui(ui, |ui| {
                    for bk in [
                        BodyKind::Static,
                        BodyKind::Dynamic,
                        BodyKind::Kinematic,
                        BodyKind::Character,
                    ] {
                        ui.selectable_value(&mut phys.body_kind, bk, format!("{bk:?}"));
                    }
                });

            let mut shape_idx = match phys.shape {
                ColliderShape::Box { .. } => 0,
                ColliderShape::Sphere { .. } => 1,
                ColliderShape::Capsule { .. } => 2,
                ColliderShape::TriMesh => 3,
            };
            let prev_shape = shape_idx;
            ComboBox::from_id_salt(("shape_kind", sel_id.0))
                .selected_text(match shape_idx {
                    0 => "Box",
                    1 => "Sphere",
                    2 => "Capsule",
                    _ => "TriMesh",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut shape_idx, 0, "Box");
                    ui.selectable_value(&mut shape_idx, 1, "Sphere");
                    ui.selectable_value(&mut shape_idx, 2, "Capsule");
                    ui.selectable_value(&mut shape_idx, 3, "TriMesh");
                });
            if shape_idx != prev_shape {
                phys.shape = match shape_idx {
                    0 => ColliderShape::Box {
                        half_extents: [0.5, 0.5, 0.5],
                    },
                    1 => ColliderShape::Sphere { radius: 0.5 },
                    2 => ColliderShape::Capsule {
                        half_height: 0.5,
                        radius: 0.35,
                    },
                    _ => ColliderShape::TriMesh,
                };
            }

            match &mut phys.shape {
                ColliderShape::Box { half_extents } => {
                    ui.horizontal(|ui| {
                        ui.label("HalfExtents:");
                        for axis in half_extents.iter_mut() {
                            ui.add(DragValue::new(axis).speed(0.02).range(0.02..=50.0));
                        }
                    });
                }
                ColliderShape::Sphere { radius } => {
                    ui.add(Slider::new(radius, 0.05..=10.0).text("Raio"));
                }
                ColliderShape::Capsule {
                    half_height,
                    radius,
                } => {
                    ui.add(Slider::new(half_height, 0.05..=5.0).text("Meia Altura"));
                    ui.add(Slider::new(radius, 0.05..=5.0).text("Raio"));
                }
                ColliderShape::TriMesh => {
                    ui.label("Usa a malha associada para colisão exata.");
                }
            }

            ui.add(Slider::new(&mut phys.mass, 0.0..=200.0).text("Massa"));
            ui.add(Slider::new(&mut phys.friction, 0.0..=2.0).text("Atrito"));
            ui.add(Slider::new(&mut phys.restitution, 0.0..=1.0).text("Restituição"));

            if let Some(n) = state.scene.get_mut(sel_id) {
                if n.physics != Some(phys) {
                    n.physics = Some(phys);
                    physics_changed = true;
                }
            }
            if ui.small_button("Remover Física").clicked() {
                if let Some(n) = state.scene.get_mut(sel_id) {
                    n.physics = None;
                }
                physics_changed = true;
            }
        });
    } else if ui.small_button("+ Adicionar Física").clicked() {
        if let Some(n) = state.scene.get_mut(sel_id) {
            n.physics = Some(PhysicsComp::default());
        }
        physics_changed = true;
    }

    // Animator info & clip selector
    if let Some(mut anim) = snapshot.animator.clone() {
        ui.collapsing("Animador Esquelético", |ui| {
            let skel_name = state
                .scene
                .get_skeleton(anim.skeleton_id)
                .map(|s| format!("{} ({} ossos)", s.name, s.joints.len()))
                .unwrap_or_else(|| "Desconhecido".to_string());
            ui.label(format!("Esqueleto: {skel_name}"));

            let current_clip_name = anim
                .clip_ids
                .get(anim.current_clip)
                .and_then(|&cid| state.scene.get_clip(cid))
                .map(|c| c.name.clone())
                .unwrap_or_else(|| "Nenhum".to_string());

            let prev_clip = anim.current_clip;
            ComboBox::from_id_salt(("anim_clip", sel_id.0))
                .selected_text(current_clip_name)
                .show_ui(ui, |ui| {
                    for (idx, &cid) in anim.clip_ids.iter().enumerate() {
                        let cname = state
                            .scene
                            .get_clip(cid)
                            .map(|c| c.name.clone())
                            .unwrap_or_else(|| format!("Clip {idx}"));
                        ui.selectable_value(&mut anim.current_clip, idx, cname);
                    }
                });
            let mut dirty_anim = anim.current_clip != prev_clip;
            dirty_anim |= ui.checkbox(&mut anim.playing, "Reproduzindo").changed();
            dirty_anim |= ui
                .add(Slider::new(&mut anim.speed, 0.0..=3.0).text("Velocidade"))
                .changed();

            let max_dur = anim
                .clip_ids
                .get(anim.current_clip)
                .and_then(|&cid| state.scene.get_clip(cid))
                .map(|c| c.duration.max(0.01))
                .unwrap_or(1.0);
            dirty_anim |= ui
                .add(Slider::new(&mut anim.time, 0.0..=max_dur).text("Tempo (s)"))
                .changed();

            if dirty_anim {
                if let Some(n) = state.scene.get_mut(sel_id) {
                    n.animator = Some(anim);
                }
                animation::evaluate_and_apply_animator(&mut state.scene, sel_id);
                for cid in state.scene.descendants(sel_id) {
                    if let Some(dyn_id) = state
                        .scene
                        .get(cid)
                        .and_then(|n| n.mesh_renderer)
                        .and_then(|mr| mr.dynamic_mesh)
                    {
                        state.mark_mesh_dirty(dyn_id);
                    }
                }
            }
            if ui
                .button("Abrir na Aba Animação & Esqueleto")
                .clicked()
            {
                ui_state.anim_editor.target_entity = Some(sel_id);
                ui_state.bottom_tab = BottomTab::Animation;
            }
        });
    }

    // Audio editor
    if let Some(mut audio_comp) = snapshot.audio.clone() {
        ui.collapsing("Áudio Espacial", |ui| {
            ComboBox::from_id_salt(("audio_clip", sel_id.0))
                .selected_text(if audio_comp.clip_name.is_empty() {
                    "(Escolher)"
                } else {
                    audio_comp.clip_name.as_str()
                })
                .show_ui(ui, |ui| {
                    for &builtin in &BUILTIN_CLIP_NAMES {
                        ui.selectable_value(
                            &mut audio_comp.clip_name,
                            builtin.to_string(),
                            builtin,
                        );
                    }
                });
            ui.add(Slider::new(&mut audio_comp.volume, 0.0..=2.0).text("Volume"));
            ui.add(Slider::new(&mut audio_comp.pitch, 0.25..=2.5).text("Pitch"));
            ui.checkbox(&mut audio_comp.spatial_3d, "Espacial 3D");
            ui.checkbox(&mut audio_comp.looping, "Loop");
            ui.checkbox(&mut audio_comp.playing, "Tocando");
            if audio_comp.spatial_3d {
                ui.add(Slider::new(&mut audio_comp.min_distance, 0.2..=20.0).text("Dist. Mín"));
                ui.add(Slider::new(&mut audio_comp.max_distance, 2.0..=100.0).text("Dist. Máx"));
            }
            if ui.button("Testar Som").clicked() && !audio_comp.clip_name.is_empty() {
                if audio_comp.spatial_3d {
                    let pos = state.scene.world_position(sel_id);
                    state.audio.play_3d(
                        &audio_comp.clip_name,
                        pos,
                        audio_comp.volume,
                        audio_comp.pitch,
                        false,
                        audio_comp.min_distance,
                        audio_comp.max_distance,
                    );
                } else {
                    state.audio.play_2d(
                        &audio_comp.clip_name,
                        audio_comp.volume,
                        audio_comp.pitch,
                        false,
                    );
                }
            }
            if ui.small_button("Abrir Janela de Áudio").clicked() {
                ui_state.audio_window.selected_clip = audio_comp.clip_name.clone();
                ui_state.window_audio_open = true;
            }
            if let Some(n) = state.scene.get_mut(sel_id) {
                n.audio = Some(audio_comp);
            }
            if ui.small_button("Remover Áudio").clicked() {
                if let Some(n) = state.scene.get_mut(sel_id) {
                    n.audio = None;
                }
            }
        });
    } else if ui.small_button("+ Adicionar Áudio").clicked() {
        if let Some(n) = state.scene.get_mut(sel_id) {
            n.audio = Some(AudioComp {
                clip_name: "chime".to_string(),
                ..Default::default()
            });
        }
    }

    // Script editor with Hot-Reload
    if let Some(mut script) = snapshot.script.clone() {
        ui.collapsing("Script Rhai", |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut script.enabled, "Habilitado");
                ui.text_edit_singleline(&mut script.name);
            });

            if let Some(compiled) = state.scripts.scripts().get(&sel_id) {
                if let Some(err) = &compiled.last_error {
                    ui.colored_label(Color32::from_rgb(255, 110, 100), err);
                }
            }

            ui.add(
                TextEdit::multiline(&mut state.script_edit_buf)
                    .code_editor()
                    .desired_rows(10)
                    .desired_width(f32::INFINITY),
            );

            let mut remove_script = false;
            ui.horizontal(|ui| {
                if ui
                    .button(RichText::new("Aplicar Hot-Reload").color(Color32::from_rgb(120, 230, 160)))
                    .clicked()
                {
                    script.source = state.script_edit_buf.clone();
                    let sname = script.name.clone();
                    let ssrc = script.source.clone();
                    if let Some(n) = state.scene.get_mut(sel_id) {
                        n.script = Some(script.clone());
                    }
                    if state
                        .scripts
                        .reload_script(sel_id, &sname, &ssrc, &mut state.console)
                    {
                        state.console.info(
                            "Script",
                            format!("Hot-reload aplicado com sucesso em '{sname}'."),
                        );
                    }
                }
                if ui.small_button("Abrir Janela de Scripts").clicked() {
                    ui_state.script_editor.open_entity(&state.scene, sel_id);
                    ui_state.window_scripts_open = true;
                }
                if ui.small_button("Remover Script").clicked() {
                    if let Some(n) = state.scene.get_mut(sel_id) {
                        n.script = None;
                    }
                    state.script_edit_buf.clear();
                    remove_script = true;
                }
            });

            if !remove_script {
                if let Some(n) = state.scene.get_mut(sel_id) {
                    if let Some(existing) = n.script.as_mut() {
                        existing.name = script.name;
                        existing.enabled = script.enabled;
                    }
                }
            }
        });
    } else if ui.small_button("+ Adicionar Script Rhai").clicked() {
        let template = "fn on_start(ctx) {\n    log(\"Iniciado: \" + ctx.entity_name);\n}\n\nfn on_update(ctx) {\n    rotate_y(0.6 * ctx.dt);\n}\n";
        state.script_edit_buf = template.to_string();
        if let Some(n) = state.scene.get_mut(sel_id) {
            n.script = Some(ScriptComp {
                name: "custom_script".to_string(),
                source: template.to_string(),
                enabled: true,
            });
        }
    }

    if transform_changed {
        state.scene.propagate_transforms();
        state.physics.sync_from_scene(&state.scene);
        state.scene_needs_full_rebuild = true;
    } else if physics_changed {
        state.physics.sync_from_scene(&state.scene);
    }
    if scene_changed {
        state.scene_needs_full_rebuild = true;
    }
}

fn edit_vec3_drags(ui: &mut Ui, v: &mut Vec3, speed: f32) -> bool {
    let mut changed = false;
    changed |= ui.add(DragValue::new(&mut v.x).speed(speed).prefix("X:")).changed();
    changed |= ui.add(DragValue::new(&mut v.y).speed(speed).prefix("Y:")).changed();
    changed |= ui.add(DragValue::new(&mut v.z).speed(speed).prefix("Z:")).changed();
    changed
}

fn draw_render_options_window(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut EngineState,
) {
    if !*open {
        return;
    }
    let screen_max = ctx.content_rect().size() - Vec2::splat(24.0);
    egui::Window::new("Opções de Renderização")
        .id(Id::unique("studio_win_render_options"))
        .open(open)
        .default_size([460.0, 560.0])
        .min_size([360.0, 320.0])
        .max_size(screen_max)
        .vscroll(false)
        .hscroll(false)
        .resizable(true)
        .collapsible(true)
        .show(ctx, |ui| {
            let max_rect = ui.available_rect_before_wrap();
            let w = max_rect.width().max(240.0);
            let h = max_rect.height().max(120.0);
            ui.scope_builder(egui::UiBuilder::new().max_rect(max_rect), |ui| {
                ui.set_clip_rect(max_rect.intersect(ui.clip_rect()));
                let scroll_h = ui.available_height().max(80.0);
                ScrollArea::vertical()
                    .id_salt("render_options_win_scroll")
                    .max_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_render_config_tab(ui, state);
                    });
            });
            ui.allocate_space(Vec2::new(w, h));
        });
}

fn draw_render_config_tab(ui: &mut Ui, state: &mut EngineState) {
    let cfg = &mut state.render_config;

    ui.label(RichText::new("Pipeline de Renderização").strong());
    ui.label(
        RichText::new("Editor: Rasterização fluida | Play Mode: Path Tracer completo em janela dedicada")
            .size(11.5)
            .color(Color32::from_rgb(130, 220, 255)),
    );
    ui.separator();

    ui.label(RichText::new("Janela do Play Mode (Padrão 500p)").strong());
    ui.horizontal_wrapped(|ui| {
        for &(lbl, pw, ph) in &[
            ("360p (640×360)", 640u32, 360u32),
            ("500p (888×500)", 888, 500),
            ("720p (1280×720)", 1280, 720),
            ("1080p (1920×1080)", 1920, 1080),
        ] {
            let active = cfg.play_window_width == pw && cfg.play_window_height == ph;
            if ui.selectable_label(active, lbl).clicked() {
                cfg.play_window_width = pw;
                cfg.play_window_height = ph;
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label("Largura:");
        ui.add(DragValue::new(&mut cfg.play_window_width).speed(8.0).range(320..=3840));
        ui.label("Altura:");
        ui.add(DragValue::new(&mut cfg.play_window_height).speed(8.0).range(240..=2160));
    });
    if ui.button("Restaurar Padrões ReSTIR (Papers)").clicked() {
        cfg.apply_restir_paper_defaults();
    }
    ui.separator();

    ui.label(RichText::new("Integrador & Qualidade (Path Tracer)").strong());
    ComboBox::from_id_salt("inspector_integrator")
        .selected_text(cfg.integrator.display_name())
        .show_ui(ui, |ui| {
            for &mode in IntegratorMode::all() {
                ui.selectable_value(&mut cfg.integrator, mode, mode.display_name());
            }
        });
    if cfg.integrator == IntegratorMode::PurePathTracing {
        ui.label(
            RichText::new("MIS com sampling de 1 fonte de luz aleatória por bounce (Power Heuristic)")
                .size(11.0)
                .color(Color32::from_rgb(155, 225, 195)),
        );
    }
    ui.add(Slider::new(&mut cfg.max_bounces, 1..=12).text("Max Bounces"));
    ui.add(Slider::new(&mut cfg.spp_per_frame, 1..=16).text("SPP / Frame"));
    ui.add(Slider::new(&mut cfg.resolution_scale, 0.5..=1.0).text("Escala Resolução"));

    ui.separator();
    ui.label(RichText::new("ReSTIR-DI / ReSTIR-PT").strong());
    ui.checkbox(&mut cfg.restir_temporal, "ReSTIR Temporal");
    ui.checkbox(&mut cfg.restir_spatial, "ReSTIR Espacial");
    ui.add(Slider::new(&mut cfg.restir_m_cap, 1..=64).text("M-Cap"));
    ui.add(Slider::new(&mut cfg.restir_spatial_taps, 1..=12).text("Spatial Taps"));
    ui.add(Slider::new(&mut cfg.restir_spatial_radius, 4.0..=64.0).text("Spatial Radius (px)"));

    ui.separator();
    ui.label(RichText::new("Denoiser & Acumulação").strong());
    let mut selected_den = cfg.effective_denoiser();
    ComboBox::from_id_salt("inspector_denoiser_mode")
        .selected_text(selected_den.display_name())
        .show_ui(ui, |ui| {
            for &dm in DenoiserMode::all() {
                ui.selectable_value(&mut selected_den, dm, dm.display_name());
            }
        });
    if selected_den != cfg.effective_denoiser() {
        cfg.denoiser_mode = selected_den;
        cfg.enable_denoiser = selected_den != DenoiserMode::Off;
    }
    if cfg.effective_denoiser() == DenoiserMode::OptixAi {
        if renderer::PathTracerRenderer::is_optix_available() {
            ui.label(
                RichText::new("✓ NVIDIA OptiX AI disponível na GPU (HDR + Albedo + Normais)")
                    .size(11.0)
                    .color(Color32::from_rgb(120, 235, 155)),
            );
        } else {
            ui.label(
                RichText::new("⚠ NVIDIA OptiX indisponível neste dispositivo (usará SVGF)")
                    .size(11.0)
                    .color(Color32::from_rgb(245, 200, 100)),
            );
        }
    } else if cfg.effective_denoiser() == DenoiserMode::Svgf {
        ui.add(Slider::new(&mut cfg.denoise_iterations, 1..=8).text("À-Trous Iterações"));
    }
    ui.checkbox(&mut cfg.progressive_accumulate, "Acumulação Progressiva");
    ui.checkbox(&mut cfg.russian_roulette, "Russian Roulette");
    ui.add(Slider::new(&mut cfg.firefly_clamp, 1.0..=100.0).text("Firefly Clamp"));

    ui.separator();
    ui.label(RichText::new("Tone Mapping & Céu Físico").strong());
    ui.add(Slider::new(&mut cfg.exposure, 0.1..=5.0).text("Exposição"));
    ComboBox::from_id_salt("inspector_tonemap")
        .selected_text(cfg.tonemap.display_name())
        .show_ui(ui, |ui| {
            for &tm in ToneMapMode::all() {
                ui.selectable_value(&mut cfg.tonemap, tm, tm.display_name());
            }
        });
    ui.add(Slider::new(&mut cfg.sun_elevation_deg, 1.0..=89.0).text("Elevação Sol (°)"));
    ui.add(Slider::new(&mut cfg.sun_azimuth_deg, 0.0..=360.0).text("Azimute Sol (°)"));
    ui.add(Slider::new(&mut cfg.sun_intensity, 0.0..=20.0).text("Intensidade Sol"));
    ui.add(Slider::new(&mut cfg.sky_intensity, 0.0..=5.0).text("Intensidade Céu"));

    ui.separator();
    ui.label(RichText::new("Profundidade de Campo (DoF)").strong());
    ui.add(Slider::new(&mut cfg.dof_aperture, 0.0..=0.25).text("Abertura"));
    ui.add(Slider::new(&mut cfg.dof_focus_dist, 0.5..=30.0).text("Distância Foco"));
}

fn draw_bottom_panel(ui: &mut Ui, state: &mut EngineState, ui_state: &mut StudioUiState) {
    Panel::bottom("studio_bottom_dock")
        .default_size(240.0)
        .size_range(120.0..=520.0)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(
                    &mut ui_state.bottom_tab,
                    BottomTab::Assets,
                    RichText::new("Projeto (Assets)").strong(),
                );
                ui.selectable_value(
                    &mut ui_state.bottom_tab,
                    BottomTab::Animation,
                    RichText::new("Animação & Esqueleto").strong(),
                );
                ui.selectable_value(
                    &mut ui_state.bottom_tab,
                    BottomTab::Console,
                    RichText::new("Console").strong(),
                );

                ui.separator();
                let mut vol = state.audio.master_volume();
                if ui
                    .add(Slider::new(&mut vol, 0.0..=1.5).text("Áudio"))
                    .changed()
                {
                    state.audio.set_master_volume(vol);
                }
                let mut muted = state.audio.is_muted();
                if ui.checkbox(&mut muted, "Mudo").changed() {
                    state.audio.set_muted(muted);
                }
            });

            ui.separator();

            match ui_state.bottom_tab {
                BottomTab::Assets => {
                    if let Some(action) = draw_asset_manager(
                        ui,
                        state,
                        &mut ui_state.asset_manager,
                        &mut ui_state.script_editor,
                        &mut ui_state.anim_editor,
                    ) {
                        match action {
                            AssetAction::OpenScriptFile(_) => {
                                ui_state.window_scripts_open = true;
                            }
                            AssetAction::OpenMaterialFile(path) => {
                                match load_material_json(&path) {
                                    Ok(mat) => {
                                        let mid = state.scene.add_material(mat);
                                        ui_state.material_editor.selected_material = Some(mid);
                                        ui_state.window_materials_open = true;
                                        state.scene_needs_full_rebuild = true;
                                    }
                                    Err(err) => state.console.error("Material", err),
                                }
                            }
                            AssetAction::OpenAudioFile(clip_name) => {
                                ui_state.audio_window.selected_clip = clip_name;
                                ui_state.window_audio_open = true;
                            }
                            AssetAction::OpenAnimationEntity(eid) => {
                                ui_state.anim_editor.target_entity = Some(eid);
                                ui_state.bottom_tab = BottomTab::Animation;
                            }
                            AssetAction::OpenProjectDialog => {
                                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                    match state.open_project_dir(&dir) {
                                        Ok(_) => refresh_after_project_change(state, ui_state),
                                        Err(err) => state.console.error("Projeto", err),
                                    }
                                }
                            }
                            AssetAction::NewProjectDialog => {
                                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                    match state.create_new_project(&dir) {
                                        Ok(_) => refresh_after_project_change(state, ui_state),
                                        Err(err) => state.console.error("Projeto", err),
                                    }
                                }
                            }
                            AssetAction::OpenExampleProject => {
                                if let Some(dir) = default_example_project_dir() {
                                    match state.open_project_dir(&dir) {
                                        Ok(_) => refresh_after_project_change(state, ui_state),
                                        Err(err) => state.console.error("Projeto", err),
                                    }
                                }
                            }
                        }
                    }
                }
                BottomTab::Animation => {
                    draw_animation_editor(ui, state, &mut ui_state.anim_editor);
                }
                BottomTab::Console => {
                    draw_console_subpanel(ui, state, ui_state);
                }
            }
        });
}

fn draw_console_subpanel(ui: &mut Ui, state: &mut EngineState, ui_state: &mut StudioUiState) {
    ui.horizontal_wrapped(|ui| {
        ui.toggle_value(&mut ui_state.show_info_logs, "Info");
        ui.toggle_value(&mut ui_state.show_warn_logs, "Warn");
        ui.toggle_value(&mut ui_state.show_error_logs, "Error");
        if ui.small_button("Limpar").clicked() {
            state.console.clear();
        }

        ui.separator();
        if ui.small_button("+ Cubo").clicked() {
            state.spawn_primitive(SpawnPrimitiveKind::Cube);
        }
        if ui.small_button("+ Esfera").clicked() {
            state.spawn_primitive(SpawnPrimitiveKind::Sphere);
        }
        if ui.small_button("+ Luz").clicked() {
            state.spawn_primitive(SpawnPrimitiveKind::PointLight);
        }

        ui.separator();
        ui.add(
            TextEdit::singleline(&mut state.import_path_buf)
                .desired_width(210.0)
                .hint_text("Caminho .glb / .gltf"),
        );
        if ui.small_button("Importar").clicked() {
            let path = PathBuf::from(state.import_path_buf.trim());
            if let Err(err) = state.import_gltf_file(&path) {
                state.console.error("glTF", err);
            }
        }
    });

    ui.separator();

    ScrollArea::vertical()
        .stick_to_bottom(true)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for entry in state.console.entries() {
                let visible = match entry.level {
                    LogLevel::Info => ui_state.show_info_logs,
                    LogLevel::Warn => ui_state.show_warn_logs,
                    LogLevel::Error => ui_state.show_error_logs,
                };
                if !visible {
                    continue;
                }
                let (lvl_tag, color) = match entry.level {
                    LogLevel::Info => ("INFO", Color32::from_rgb(175, 215, 235)),
                    LogLevel::Warn => ("WARN", Color32::from_rgb(245, 200, 90)),
                    LogLevel::Error => ("ERR ", Color32::from_rgb(255, 115, 105)),
                };
                ui.label(
                    RichText::new(format!(
                        "[{:6.2}s] [{lvl_tag}] [{}] {}",
                        entry.timestamp_sec, entry.source, entry.message
                    ))
                    .monospace()
                    .size(11.5)
                    .color(color),
                );
            }
        });
}

fn draw_center_viewport(
    ui: &mut Ui,
    state: &mut EngineState,
    ui_state: &mut StudioUiState,
    viewport_tex_id: egui::TextureId,
    render_tex_size: [u32; 2],
    stats: RendererStats,
    out: &mut UiFrameOutput,
) {
    CentralPanel::no_frame().show(ui, |ui| {
        let avail = ui.available_size();
        let avail_w = avail.x.max(1.0);
        let avail_h = avail.y.max(1.0);
        let ppp = ui.ctx().pixels_per_point();
        let scale = state.render_config.resolution_scale.clamp(0.5, 1.0);
        out.desired_render_size = [
            ((avail_w * ppp * scale).round() as u32).max(16),
            ((avail_h * ppp * scale).round() as u32).max(16),
        ];
        state.viewport_aspect = (avail_w / avail_h).max(1e-3);

        let tex_size = Vec2::new(
            render_tex_size[0].max(1) as f32,
            render_tex_size[1].max(1) as f32,
        );
        let img = Image::from_texture(SizedTexture::new(viewport_tex_id, tex_size))
            .fit_to_exact_size(Vec2::new(avail_w, avail_h))
            .sense(Sense::click_and_drag());
        let resp = ui.add(img);

        out.viewport_rect = resp.rect;
        out.viewport_hovered = resp.hovered();

        if state.play_mode {
            Area::new(Id::unique("editor_play_running_overlay"))
                .fixed_pos(Pos2::new(resp.rect.center().x - 165.0, resp.rect.center().y - 38.0))
                .show(ui.ctx(), |ui| {
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(12, 16, 24, 215))
                        .corner_radius(CornerRadius::same(10))
                        .stroke(Stroke::new(1.5, Color32::from_rgb(95, 205, 255)))
                        .inner_margin(Margin::symmetric(16, 12))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "▶ Jogo em execução (Janela Play {}×{} — Path Tracer)",
                                    state.render_config.play_window_width,
                                    state.render_config.play_window_height
                                ))
                                .strong()
                                .color(Color32::from_rgb(120, 235, 160)),
                            );
                            if ui.button("⏹ Parar Play Mode (F5)").clicked() {
                                state.exit_play_mode();
                            }
                        });
                });
        } else {
            let cam = state.current_camera_state();
            handle_gizmo_shortcuts(ui.ctx(), state, &mut ui_state.gizmo, resp.hovered());
            draw_gizmo_toolbar(ui.ctx(), resp.rect, &mut ui_state.gizmo, state);

            // Drop Prefab / GLB / Material directly onto 3D Viewport!
            if resp.hovered() && egui::DragAndDrop::payload::<StudioDragPayload>(ui.ctx()).is_some() {
                ui.painter().rect_stroke(
                    resp.rect,
                    0.0,
                    Stroke::new(2.0, Color32::from_rgb(95, 205, 255)),
                    egui::StrokeKind::Inside,
                );
            }
            if let Some(payload) = resp.dnd_release_payload::<StudioDragPayload>() {
                let drop_pos_2d = ui.input(|i| i.pointer.hover_pos()).unwrap_or(resp.rect.center());
                let ray = viewport_pos_to_ray(&cam, resp.rect, drop_pos_2d);
                let hit = state.physics.raycast_pick_entity(ray, 200.0);
                let world_pos = hit
                    .map(|(_, p, _)| p)
                    .or_else(|| ray_plane_intersection(ray, Vec3::ZERO, Vec3::Y))
                    .unwrap_or(Vec3::new(0.0, 0.5, 0.0));
                match &*payload {
                    StudioDragPayload::AssetFile { path, .. } => {
                        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                        if fname.ends_with(".prefab.json") {
                            let _ = state.instantiate_prefab_file(path, None, Some(world_pos));
                        } else if fname.ends_with(".fbx")
                            || fname.ends_with(".glb")
                            || fname.ends_with(".gltf")
                        {
                            if let Ok(nid) = state.import_model_file(path) {
                                if let Some(n) = state.scene.get_mut(nid) {
                                    n.local_transform.position = world_pos;
                                }
                                state.scene.propagate_transforms();
                                state.physics.sync_from_scene(&state.scene);
                            }
                        } else {
                            if let Some((hit_eid, _, _)) = hit {
                                state.select_entity(Some(hit_eid));
                            }
                            let _ = import_any_asset(path, state);
                        }
                    }
                    StudioDragPayload::SceneMaterial { id: mat_id, .. } => {
                        if let Some((hit_eid, _, _)) = hit {
                            if let Some(mr) = state.scene.get_mut(hit_eid).and_then(|n| n.mesh_renderer.as_mut()) {
                                mr.material_id = *mat_id;
                                state.scene_needs_full_rebuild = true;
                                state.select_entity(Some(hit_eid));
                            }
                        }
                    }
                    StudioDragPayload::SceneEntity { .. } => {}
                }
            }

            let alt_down = ui.input(|i| i.modifiers.alt);
            let click_pos = (resp.clicked() && !alt_down)
                .then(|| resp.interact_pointer_pos())
                .flatten();

            let show_overlay = ui_state.anim_editor.show_skeleton_overlay
                && (ui_state.bottom_tab == BottomTab::Animation
                    || ui_state.anim_editor.always_show_skeleton);

            let skel_res = if show_overlay && !ui_state.gizmo.is_dragging() {
                draw_skeleton_overlay(
                    ui.ctx(),
                    resp.rect,
                    &cam,
                    state,
                    &mut ui_state.anim_editor,
                    ui_state.gizmo.mode,
                    click_pos,
                    resp.hovered(),
                )
            } else {
                Default::default()
            };

            let gizmo_res = draw_transform_gizmo(
                ui.ctx(),
                resp.rect,
                &cam,
                state,
                &mut ui_state.gizmo,
                resp.hovered() && !skel_res.consumed_pointer,
            );
            out.gizmo_consumed_pointer = gizmo_res.consumed_pointer || skel_res.consumed_pointer;

            // Editor picking on clean LMB click without Alt-orbit (when not hitting gizmo or bone)
            if !gizmo_res.consumed_pointer && !skel_res.consumed_pointer {
                if let Some(pos) = click_pos {
                    let u = ((pos.x - resp.rect.min.x) / resp.rect.width().max(1.0)) * 2.0 - 1.0;
                    let v = 1.0 - ((pos.y - resp.rect.min.y) / resp.rect.height().max(1.0)) * 2.0;
                    out.pick_ndc = Some([u, v]);
                }
            }
            let _ = stats;
            draw_editor_viewport_hint(ui.ctx(), resp.rect, state);

            if state.project_dir.is_none() && state.scene.nodes().is_empty() {
                Area::new(Id::unique("editor_blank_welcome_overlay"))
                    .fixed_pos(Pos2::new(
                        resp.rect.center().x - 210.0,
                        resp.rect.center().y - 95.0,
                    ))
                    .show(ui.ctx(), |ui| {
                        Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(16, 20, 28, 228))
                            .corner_radius(CornerRadius::same(12))
                            .stroke(Stroke::new(1.5, Color32::from_rgb(80, 175, 230)))
                            .inner_margin(Margin::symmetric(20, 16))
                            .show(ui, |ui| {
                                ui.set_width(380.0);
                                ui.label(
                                    RichText::new("PathGame Studio — Editor em Branco")
                                        .strong()
                                        .size(16.0)
                                        .color(Color32::from_rgb(115, 220, 255)),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new("Nenhum projeto aberto. Crie um novo projeto, abra uma pasta existente ou explore o projeto de exemplo em examples/ColinaDoSino.")
                                        .size(12.0)
                                        .color(Color32::LIGHT_GRAY),
                                );
                                ui.add_space(10.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("Novo Projeto...").clicked() {
                                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                            match state.create_new_project(&dir) {
                                                Ok(_) => refresh_after_project_change(state, ui_state),
                                                Err(err) => state.console.error("Projeto", err),
                                            }
                                        }
                                    }
                                    if ui.button("Abrir Projeto...").clicked() {
                                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                            match state.open_project_dir(&dir) {
                                                Ok(_) => refresh_after_project_change(state, ui_state),
                                                Err(err) => state.console.error("Projeto", err),
                                            }
                                        }
                                    }
                                    if default_example_project_dir().is_some()
                                        && ui
                                            .button(
                                                RichText::new("Abrir Projeto de Exemplo (Colina do Sino)")
                                                    .strong()
                                                    .color(Color32::from_rgb(120, 240, 165)),
                                            )
                                            .clicked()
                                    {
                                        if let Some(dir) = default_example_project_dir() {
                                            match state.open_project_dir(&dir) {
                                                Ok(_) => refresh_after_project_change(state, ui_state),
                                                Err(err) => state.console.error("Projeto", err),
                                            }
                                        }
                                    }
                                });
                            });
                    });
            }
        }
    });

    // Ensure Tab key doesn't steal focus during Play Mode
    if state.play_mode && ui.input(|i| i.key_pressed(Key::Tab)) {
        ui.ctx().memory_mut(|m| m.surrender_focus(Id::NULL));
    }
}

fn draw_play_mode_hud(
    ctx: &egui::Context,
    rect: Rect,
    state: &EngineState,
    stats: RendererStats,
) {
    let char_name = state
        .scene
        .get(state.active_character)
        .and_then(|n| n.character.as_ref())
        .map(|c| c.display_name.as_str())
        .unwrap_or("Personagem");

    let mode_summary = match state.render_config.viewport_mode {
        ViewportRenderMode::Raster => "Modo: Rasterização".to_string(),
        ViewportRenderMode::PathTracer => format!(
            "Integrador: {} | Denoiser: {} | SPP: {}",
            state.render_config.integrator.display_name(),
            state.render_config.effective_denoiser().display_name(),
            stats.accum_frames
        ),
    };
    let lock_hint = if state.input.is_cursor_locked() {
        "Mouse Travado (Esc para soltar)"
    } else {
        "Clique no Viewport para controlar câmera"
    };

    Area::new(Id::unique("play_mode_hud_top"))
        .fixed_pos(Pos2::new(rect.min.x + 14.0, rect.min.y + 12.0))
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 16, 24, 195))
                .corner_radius(CornerRadius::same(8))
                .stroke(Stroke::new(1.0, Color32::from_rgb(70, 175, 225)))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    if let (Some(line1), Some(line2)) =
                        (&state.script_hud_line1, &state.script_hud_line2)
                    {
                        ui.label(
                            RichText::new(line1)
                                .strong()
                                .size(14.0)
                                .color(Color32::from_rgb(255, 220, 115)),
                        );
                        ui.label(
                            RichText::new(format!("{line2} | {mode_summary} | {lock_hint}"))
                                .size(12.0)
                                .color(Color32::from_rgb(185, 235, 200)),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!("▶ PLAY | {char_name}"))
                                .strong()
                                .size(14.0)
                                .color(Color32::from_rgb(255, 220, 115)),
                        );
                        ui.label(
                            RichText::new(format!("{mode_summary} | {lock_hint}"))
                                .size(12.0)
                                .color(Color32::from_rgb(185, 220, 245)),
                        );
                    }
                });
        });

    if let Some((title, subtitle)) = &state.script_banner {
        Area::new(Id::unique("world1_1_victory_banner"))
            .fixed_pos(Pos2::new(rect.center().x - 190.0, rect.center().y - 60.0))
            .interactable(false)
            .show(ctx, |ui| {
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(15, 25, 20, 225))
                    .corner_radius(CornerRadius::same(12))
                    .stroke(Stroke::new(2.0, Color32::from_rgb(110, 245, 145)))
                    .inner_margin(Margin::symmetric(20, 14))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(title)
                                .strong()
                                .size(22.0)
                                .color(Color32::from_rgb(255, 225, 95)),
                        );
                        ui.label(
                            RichText::new(subtitle)
                                .size(13.5)
                                .color(Color32::WHITE),
                        );
                        ui.label(
                            RichText::new("F5 Voltar ao Editor")
                                .size(12.0)
                                .color(Color32::from_rgb(175, 230, 195)),
                        );
                    });
            });
    }

    let controls_text = if state.platformer.is_some() {
        "WASD Mover | Shift Correr | Espaço Pular | Ctrl+Espaço Salto Longo | Ctrl no Ar Ground Pound | F/Clique Poder | R Reiniciar | Esc Soltar"
    } else {
        "WASD Mover | Shift Correr | Espaço Pular | E Interagir | Esc Soltar Mouse"
    };

    Area::new(Id::unique("play_mode_hud_controls"))
        .fixed_pos(Pos2::new(rect.min.x + 14.0, (rect.max.y - 42.0).max(rect.min.y + 70.0)))
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 16, 24, 185))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(controls_text)
                            .size(11.5)
                            .color(Color32::from_rgb(225, 235, 245)),
                    );
                });
        });
}

fn draw_editor_viewport_hint(ctx: &egui::Context, rect: Rect, state: &EngineState) {
    let mode_text = "Rasterização (Editor) · F5 Jogar em Path Tracer";
    let scene_label = state.scene_preset.display_name();
    Area::new(Id::unique("editor_viewport_hint"))
        .fixed_pos(Pos2::new(rect.min.x + 12.0, rect.min.y + 10.0))
        .interactable(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(14, 17, 23, 175))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{scene_label} | {mode_text} | LMB Selecionar | RMB+WASD/QE Voar | Alt+LMB/MMB Orbitar | Scroll Zoom",
                        ))
                        .size(11.5)
                        .color(Color32::from_rgb(195, 215, 230)),
                    );
                });
        });
}

/// Renders the dedicated Play Mode window content (full-frame Path Tracer image + HUD overlay)
/// and returns `(desired_render_size, clicked_to_lock_cursor)`.
pub fn draw_play_window_ui(
    ui: &mut Ui,
    state: &mut EngineState,
    viewport_tex_id: egui::TextureId,
    render_tex_size: [u32; 2],
    stats: RendererStats,
) -> ([u32; 2], bool) {
    let mut desired_render_size = render_tex_size;
    let mut clicked = false;

    CentralPanel::no_frame().show(ui, |ui| {
        let avail = ui.available_size();
        let avail_w = avail.x.max(1.0);
        let avail_h = avail.y.max(1.0);
        let ppp = ui.ctx().pixels_per_point();
        let scale = state.render_config.resolution_scale.clamp(0.5, 1.0);
        desired_render_size = [
            ((avail_w * ppp * scale).round() as u32).max(16),
            ((avail_h * ppp * scale).round() as u32).max(16),
        ];
        state.viewport_aspect = (avail_w / avail_h).max(1e-3);

        let tex_size = Vec2::new(
            render_tex_size[0].max(1) as f32,
            render_tex_size[1].max(1) as f32,
        );
        let img = Image::from_texture(SizedTexture::new(viewport_tex_id, tex_size))
            .fit_to_exact_size(Vec2::new(avail_w, avail_h))
            .sense(Sense::click());
        let resp = ui.add(img);
        if resp.clicked() {
            clicked = true;
        }
        draw_play_mode_hud(ui.ctx(), resp.rect, state, stats);
    });

    if ui.input(|i| i.key_pressed(Key::Tab)) {
        ui.ctx().memory_mut(|m| m.surrender_focus(Id::NULL));
    }

    (desired_render_size, clicked)
}
