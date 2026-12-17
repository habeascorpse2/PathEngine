//! Dedicated Floating Disney Principled PBR Material Editor Window & `.mat.json` disk presets.

use std::path::{Path, PathBuf};

use egui::{
    Color32, ComboBox, RichText, ScrollArea, Sense, Slider, Stroke, TextEdit, Ui, Vec2,
};
use engine_core::{DisneyMaterial, EntityId, MaterialId, MaterialPresetCategory, TextureId};
use scene::SceneGraph;

use crate::asset_manager::{active_assets_dir, import_texture_file, scan_assets_dir, DiskAssetKind};
use crate::dnd::StudioDragPayload;
use crate::engine_state::EngineState;

pub const MATERIAL_EXTENSION: &str = "mat.json";

fn active_materials_dir() -> Option<PathBuf> {
    active_assets_dir().map(|d| d.join("Materials"))
}

/// Persistent UI state for the Floating Material Editor window.
#[derive(Debug, Clone)]
pub struct MaterialEditorState {
    pub selected_material: Option<MaterialId>,
    pub search: String,
    pub category: MaterialPresetCategory,
    pub new_preset_idx: usize,
    pub status: Option<String>,
}

impl Default for MaterialEditorState {
    fn default() -> Self {
        Self {
            selected_material: Some(MaterialId(0)),
            search: String::new(),
            category: MaterialPresetCategory::All,
            new_preset_idx: 0,
            status: None,
        }
    }
}

/// Applies `preset` onto `entity` as a dedicated exclusive [`DisneyMaterial`] copy so editing it
/// never mutates other objects or the preset definition itself.
pub fn apply_preset_to_entity_unique(
    scene: &mut SceneGraph,
    entity: EntityId,
    preset: &DisneyMaterial,
) -> Option<MaterialId> {
    let entity_name = scene.get(entity)?.name.clone();
    let mut mat = preset.clone();
    mat.name = format!("{} ({entity_name})", preset.name);
    let mid = scene.add_material(mat);
    if let Some(mr) = scene.get_mut(entity).and_then(|n| n.mesh_renderer.as_mut()) {
        mr.material_id = mid;
        Some(mid)
    } else {
        None
    }
}

/// Clones `entity`'s current material into an exclusive material slot if it is shared with other
/// entities or presets, returning its new exclusive `MaterialId`.
pub fn make_entity_material_unique(scene: &mut SceneGraph, entity: EntityId) -> Option<MaterialId> {
    let (entity_name, mat_id) = {
        let node = scene.get(entity)?;
        (node.name.clone(), node.mesh_renderer?.material_id)
    };
    let mut mat = scene.get_material(mat_id)?.clone();
    mat.name = format!("{} [{}]", mat.name, entity_name);
    let new_id = scene.add_material(mat);
    if let Some(mr) = scene.get_mut(entity).and_then(|n| n.mesh_renderer.as_mut()) {
        mr.material_id = new_id;
    }
    Some(new_id)
}

/// Ensures starter realistic Disney PBR `.mat.json` files exist inside `dir`.
pub fn ensure_starter_materials_in(dir: &Path) {
    let has_existing = scan_assets_dir(dir)
        .into_iter()
        .any(|e| e.kind == DiskAssetKind::Material);
    if has_existing {
        return;
    }
    let _ = std::fs::create_dir_all(dir);
    let starters = [
        ("Ouro_Puro.mat.json", DisneyMaterial::gold()),
        ("Aco_Escovado.mat.json", DisneyMaterial::brushed_steel()),
        (
            "Pintura_Automotiva_Vermelha.mat.json",
            DisneyMaterial::clearcoat_paint([0.62, 0.04, 0.04]),
        ),
        ("Vidro_Cristal.mat.json", DisneyMaterial::crystal_glass()),
        ("Marmore_Branco.mat.json", DisneyMaterial::stone_marble()),
        (
            "Veludo_Real.mat.json",
            DisneyMaterial::velvet_cloth([0.36, 0.06, 0.48]),
        ),
    ];
    for (fname, mat) in starters {
        let _ = save_material_json(&mat, &dir.join(fname));
    }
}

/// Ensures starter `.mat.json` files exist for the active project (no-op when blank).
pub fn ensure_starter_materials() {
    if let Some(dir) = active_materials_dir() {
        ensure_starter_materials_in(&dir);
    }
}

/// Saves a [`DisneyMaterial`] to disk as `.mat.json`.
pub fn save_material_json(mat: &DisneyMaterial, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Falha ao criar pasta '{}': {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(mat)
        .map_err(|e| format!("Falha ao serializar material: {e}"))?;
    std::fs::write(path, json)
        .map_err(|e| format!("Falha ao salvar '{}': {e}", path.display()))
}

/// Loads a [`DisneyMaterial`] from disk.
pub fn load_material_json(path: &Path) -> Result<DisneyMaterial, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Falha ao ler '{}': {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("Material inválido '{}': {e}", path.display()))
}

/// Creates a material from preset name via [`DisneyMaterial::preset_by_name`].
fn preset_by_name(name: &str) -> DisneyMaterial {
    DisneyMaterial::preset_by_name(name).unwrap_or_default()
}

/// Renders the dedicated floating Disney PBR Material Editor window.
pub fn draw_material_editor_window(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut EngineState,
    mat_state: &mut MaterialEditorState,
) {
    if !*open {
        return;
    }

    // Auto-follow selected object's material if user hasn't picked a valid one.
    if mat_state
        .selected_material
        .is_none_or(|mid| state.scene.get_material(mid).is_none())
    {
        mat_state.selected_material = state
            .selected_entity
            .and_then(|eid| state.scene.get(eid))
            .and_then(|n| n.mesh_renderer)
            .map(|mr| mr.material_id)
            .or_else(|| (!state.scene.materials.is_empty()).then_some(MaterialId(0)));
    }

    let screen_max = ctx.content_rect().size() - Vec2::splat(24.0);
    egui::Window::new("Editor de Materiais (Disney PBR)")
        .id(egui::Id::unique("studio_win_materials"))
        .open(open)
        .default_size([780.0, 560.0])
        .min_size([560.0, 360.0])
        .max_size(screen_max)
        .vscroll(false)
        .hscroll(false)
        .resizable(true)
        .collapsible(true)
        .show(ctx, |ui| {
            draw_material_editor_contents(ui, state, mat_state);
        });
}

fn draw_material_editor_contents(
    ui: &mut Ui,
    state: &mut EngineState,
    mat_state: &mut MaterialEditorState,
) {
    let max_rect = ui.available_rect_before_wrap();
    let total_w = max_rect.width().max(320.0);
    let total_h = max_rect.height().max(180.0);
    let left_w = (total_w * 0.34).clamp(190.0, 270.0);
    let sep_w = 12.0;
    let right_w = (total_w - left_w - sep_w).max(120.0);

    let left_rect = egui::Rect::from_min_size(max_rect.min, Vec2::new(left_w, total_h));
    let right_rect = egui::Rect::from_min_size(
        egui::pos2(max_rect.min.x + left_w + sep_w, max_rect.min.y),
        Vec2::new(right_w, total_h),
    );
    let sep_x = max_rect.min.x + left_w + sep_w * 0.5;
    ui.painter().vline(
        sep_x,
        max_rect.y_range(),
        Stroke::new(1.0, Color32::from_rgb(44, 50, 62)),
    );

    // LEFT: Scene Materials list & Disk .mat.json presets
    ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
        ui.set_clip_rect(left_rect.intersect(ui.clip_rect()));
        ui.label(
            RichText::new(format!("Materiais na Cena ({})", state.scene.materials.len()))
                .strong()
                .color(Color32::from_rgb(130, 220, 255)),
        );
        ui.add(
            TextEdit::singleline(&mut mat_state.search)
                .desired_width((left_w - 8.0).max(80.0))
                .hint_text("Filtrar materiais..."),
        );
        ui.horizontal(|ui| {
            ui.label("Cat:");
            ComboBox::from_id_salt("mat_win_cat_filter")
                .selected_text(mat_state.category.label())
                .width((left_w - 42.0).max(90.0))
                .show_ui(ui, |ui| {
                    for &cat in MaterialPresetCategory::all() {
                        ui.selectable_value(&mut mat_state.category, cat, cat.label());
                    }
                });
        });

        let catalog: Vec<_> = DisneyMaterial::preset_catalog()
            .iter()
            .filter(|e| {
                mat_state.category == MaterialPresetCategory::All
                    || e.category == mat_state.category
            })
            .collect();
        if mat_state.new_preset_idx >= catalog.len() {
            mat_state.new_preset_idx = 0;
        }

        ui.horizontal(|ui| {
            let pname = catalog
                .get(mat_state.new_preset_idx)
                .map(|e| e.name)
                .unwrap_or("Vidro Claro");
            ComboBox::from_id_salt("mat_win_new_preset")
                .selected_text(pname)
                .width((left_w - 72.0).max(90.0))
                .show_ui(ui, |ui| {
                    for (idx, entry) in catalog.iter().enumerate() {
                        ui.selectable_value(&mut mat_state.new_preset_idx, idx, entry.name);
                    }
                });
            if ui.button("+ Novo").clicked() {
                let new_mat = preset_by_name(pname);
                let id = state.scene.add_material(new_mat);
                mat_state.selected_material = Some(id);
                state.scene_needs_full_rebuild = true;
                mat_state.status = Some(format!("Material '{pname}' criado ({id:?})."));
            }
        });
        if let Some(sel_id) = state.selected_entity {
            let pname = catalog
                .get(mat_state.new_preset_idx)
                .map(|e| e.name)
                .unwrap_or("Vidro Claro");
            if ui
                .small_button("Aplicar Preset ao Objeto (Cópia Única)")
                .clicked()
            {
                let preset = preset_by_name(pname);
                if let Some(mid) = apply_preset_to_entity_unique(&mut state.scene, sel_id, &preset) {
                    mat_state.selected_material = Some(mid);
                    state.scene_needs_full_rebuild = true;
                    mat_state.status = Some(format!("Preset '{pname}' aplicado exclusivamente ({mid:?})."));
                } else {
                    mat_state.status = Some("O objeto selecionado não possui MeshRenderer.".to_string());
                }
            }
        }

        ui.separator();

        let rem_h = ui.available_height().max(110.0);
        let top_scroll_h = (rem_h * 0.54).max(60.0);
        let filter = mat_state.search.trim().to_ascii_lowercase();
        ScrollArea::vertical()
            .id_salt("mat_win_list_scroll")
            .max_height(top_scroll_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for idx in 0..state.scene.materials.len() {
                    let m = &state.scene.materials[idx];
                    if !filter.is_empty() && !m.name.to_ascii_lowercase().contains(&filter) {
                        continue;
                    }
                    let mid = MaterialId(idx as u32);
                    let selected = mat_state.selected_material == Some(mid);
                    let c = m.base_color;
                    let swatch = Color32::from_rgb(
                        (c[0].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                        (c[1].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                        (c[2].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                    );
                    let row_resp = ui
                        .horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                            ui.painter().rect_filled(r, 3.0, swatch);
                            ui.painter().rect_stroke(
                                r,
                                3.0,
                                Stroke::new(1.0, Color32::from_rgb(60, 70, 85)),
                                egui::StrokeKind::Outside,
                            );
                            let lbl = format!("{} (M:{:.1} R:{:.2})", m.name, m.metallic, m.roughness);
                            ui.add(
                                egui::Button::selectable(selected, lbl)
                                    .sense(Sense::click_and_drag()),
                            )
                        })
                        .inner;
                    if row_resp.clicked() {
                        mat_state.selected_material = Some(mid);
                    }
                    if row_resp.drag_started() {
                        egui::DragAndDrop::set_payload(
                            ui.ctx(),
                            StudioDragPayload::SceneMaterial {
                                id: mid,
                                name: m.name.clone(),
                            },
                        );
                    }
                }
            });

        ui.separator();
        ui.label(RichText::new("Arquivos (.mat.json)").strong());
        let disk_scroll_h = ui.available_height().max(48.0);
        let disk_mats = active_materials_dir()
            .map(|d| scan_assets_dir(&d))
            .unwrap_or_default();
        ScrollArea::vertical()
            .id_salt("mat_win_disk_scroll")
            .max_height(disk_scroll_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for entry in disk_mats {
                    if entry.kind != DiskAssetKind::Material {
                        continue;
                    }
                    if ui
                        .selectable_label(false, format!("● {}", entry.name))
                        .on_hover_text("Clique para carregar este material na cena")
                        .clicked()
                    {
                        match load_material_json(&entry.path) {
                            Ok(loaded) => {
                                let id = state.scene.add_material(loaded);
                                mat_state.selected_material = Some(id);
                                state.scene_needs_full_rebuild = true;
                                mat_state.status = Some(format!("Carregado '{}'.", entry.name));
                            }
                            Err(err) => {
                                mat_state.status = Some(err);
                            }
                        }
                    }
                }
            });
    });

    // RIGHT: Full Disney BSDF Properties & Texture Slots
    ui.scope_builder(egui::UiBuilder::new().max_rect(right_rect), |ui| {
        ui.set_clip_rect(right_rect.intersect(ui.clip_rect()));
        let Some(mat_id) = mat_state.selected_material else {
            ui.label("Selecione um material à esquerda.");
            return;
        };
        let Some(mut mat) = state.scene.get_material(mat_id).cloned() else {
            ui.label("Material não encontrado.");
            return;
        };

        ui.horizontal_wrapped(|ui| {
            if let Some(sel_id) = state.selected_entity {
                if ui
                    .button(
                        RichText::new("Aplicar ao Objeto Selecionado")
                            .color(Color32::from_rgb(120, 235, 160)),
                    )
                    .clicked()
                {
                    if let Some(mr) = state
                        .scene
                        .get_mut(sel_id)
                        .and_then(|n| n.mesh_renderer.as_mut())
                    {
                        mr.material_id = mat_id;
                        state.scene_needs_full_rebuild = true;
                        mat_state.status = Some(format!("Aplicado '{}' ao selecionado.", mat.name));
                    } else {
                        mat_state.status = Some("O objeto selecionado não possui MeshRenderer.".to_string());
                    }
                }
                if ui
                    .button("Tornar Exclusivo do Objeto")
                    .on_hover_text("Cria uma cópia só para este objeto para você ajustar sem afetar os outros")
                    .clicked()
                {
                    if let Some(new_id) = make_entity_material_unique(&mut state.scene, sel_id) {
                        mat_state.selected_material = Some(new_id);
                        state.scene_needs_full_rebuild = true;
                        mat_state.status = Some(format!("Cópia exclusiva criada ({new_id:?})."));
                    }
                }
            }
            if ui.button("Salvar .mat.json em Assets").clicked() {
                if let Some(mat_dir) = active_materials_dir() {
                    let clean: String = mat
                        .name
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                        .collect();
                    let fname = format!("{}.mat.json", if clean.is_empty() { "Material" } else { &clean });
                    let save_path = mat_dir.join(&fname);
                    match save_material_json(&mat, &save_path) {
                        Ok(()) => {
                            mat_state.status = Some(format!("Salvo em '{}'.", save_path.display()));
                        }
                        Err(err) => mat_state.status = Some(err),
                    }
                } else {
                    mat_state.status = Some(
                        "Abra ou crie um projeto antes de salvar materiais em disco.".to_string(),
                    );
                }
            }
        });

        if let Some(msg) = &mat_state.status {
            ui.label(RichText::new(msg).size(11.5).color(Color32::from_rgb(160, 225, 185)));
        }
        ui.separator();

        let props_h = ui.available_height().max(80.0);
        ScrollArea::vertical()
            .id_salt(("mat_win_inspector", mat_id.0))
            .max_height(props_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Nome:");
                    ui.add(TextEdit::singleline(&mut mat.name).desired_width(140.0));
                    ui.label("Base Color:");
                    ui.color_edit_button_rgb(&mut mat.base_color);
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Presets Rápidos:");
                    for entry in DisneyMaterial::preset_catalog() {
                        if (mat_state.category == MaterialPresetCategory::All
                            || entry.category == mat_state.category)
                            && ui.small_button(entry.name).clicked()
                        {
                            let keep_name = mat.name.clone();
                            mat = (entry.build)();
                            if keep_name.starts_with("Marco_") {
                                mat.name = keep_name;
                            }
                        }
                    }
                });
                ui.separator();

                ui.add(Slider::new(&mut mat.metallic, 0.0..=1.0).text("Metallic"));
                ui.add(Slider::new(&mut mat.roughness, 0.01..=1.0).text("Roughness"));
                ui.add(Slider::new(&mut mat.specular, 0.0..=1.0).text("Specular"));
                ui.add(Slider::new(&mut mat.specular_tint, 0.0..=1.0).text("Specular Tint"));
                ui.add(Slider::new(&mut mat.subsurface, 0.0..=1.0).text("Subsurface"));
                ui.add(Slider::new(&mut mat.anisotropic, 0.0..=1.0).text("Anisotropic"));
                ui.add(Slider::new(&mut mat.sheen, 0.0..=1.0).text("Sheen"));
                ui.add(Slider::new(&mut mat.sheen_tint, 0.0..=1.0).text("Sheen Tint"));
                ui.add(Slider::new(&mut mat.clearcoat, 0.0..=1.0).text("Clearcoat"));
                ui.add(Slider::new(&mut mat.clearcoat_roughness, 0.01..=1.0).text("Clearcoat Roughness"));
                ui.add(Slider::new(&mut mat.ior, 1.0..=2.5).text("IOR"));
                ui.add(Slider::new(&mut mat.transmission, 0.0..=1.0).text("Transmission"));

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Emission:");
                    ui.color_edit_button_rgb(&mut mat.emission);
                });
                ui.add(Slider::new(&mut mat.emission_strength, 0.0..=50.0).text("Emission Strength"));
                ui.add(Slider::new(&mut mat.normal_scale, 0.0..=3.0).text("Normal Scale"));

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Mapas de Textura PBR").strong());
                    if ui.small_button("+ Importar Textura PNG/JPG...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Imagens", &["png", "jpg", "jpeg", "tga", "bmp"])
                            .pick_file()
                        {
                            match import_texture_file(&path, &mut state.scene, true) {
                                Ok(tid) => {
                                    mat.base_color_tex = Some(tid);
                                    state.scene_needs_full_rebuild = true;
                                    mat_state.status = Some(format!("Textura aplicada ao Albedo ({tid:?})."));
                                }
                                Err(err) => mat_state.status = Some(err),
                            }
                        }
                    }
                });

                let tex_names: Vec<String> =
                    state.scene.textures.iter().map(|t| t.name.clone()).collect();
                draw_tex_slot_combo(ui, "Albedo (BaseColor):", ("mat_tex_albedo", mat_id.0), &mut mat.base_color_tex, &tex_names);
                draw_tex_slot_combo(ui, "Normal Map:", ("mat_tex_normal", mat_id.0), &mut mat.normal_tex, &tex_names);
                draw_tex_slot_combo(ui, "Metallic/Roughness:", ("mat_tex_mr", mat_id.0), &mut mat.metallic_roughness_tex, &tex_names);
                draw_tex_slot_combo(ui, "Emissive Map:", ("mat_tex_emissive", mat_id.0), &mut mat.emissive_tex, &tex_names);
            });

        if let Some(target_mat) = state.scene.get_material_mut(mat_id) {
            if *target_mat != mat {
                let tex_changed = target_mat.base_color_tex != mat.base_color_tex
                    || target_mat.normal_tex != mat.normal_tex
                    || target_mat.metallic_roughness_tex != mat.metallic_roughness_tex
                    || target_mat.emissive_tex != mat.emissive_tex;
                *target_mat = mat;
                if tex_changed {
                    state.scene_needs_full_rebuild = true;
                }
            }
        }
    });

    ui.allocate_space(Vec2::new(total_w, total_h));
}

fn draw_tex_slot_combo(
    ui: &mut Ui,
    label: &str,
    salt: (&str, u32),
    slot: &mut Option<TextureId>,
    tex_names: &[String],
) {
    let curr_label = slot
        .and_then(|tid| tex_names.get(tid.0 as usize))
        .cloned()
        .unwrap_or_else(|| "(Nenhuma)".to_string());
    ui.horizontal(|ui| {
        ui.label(label);
        ComboBox::from_id_salt(salt)
            .selected_text(curr_label)
            .width(190.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(slot, None, "(Nenhuma)");
                for (i, tname) in tex_names.iter().enumerate() {
                    ui.selectable_value(slot, Some(TextureId(i as u32)), tname);
                }
            });
    });
}
