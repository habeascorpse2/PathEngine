//! Unity-style Scene Object Hierarchy with Prefab links, inline renaming, Create menus,
//! and bidirectional Drag-and-Drop (reparenting, dropping Prefabs/GLBs/Materials/Scripts).

use egui::{
    collapsing_header::CollapsingState, Color32, Frame, Id, Key, Margin, RichText, ScrollArea,
    Sense, Stroke, TextEdit, Ui,
};
use engine_core::EntityId;
use scene::{apply_prefab_overrides, revert_prefab_instance, unpack_prefab, SceneGraph};

use crate::asset_manager::{import_texture_file, DiskAssetKind};
use crate::dnd::StudioDragPayload;
use crate::engine_state::{EngineState, SpawnPrimitiveKind};
use crate::material_editor::load_material_json;
use crate::script_editor::attach_script_to_entity;

/// Persistent UI state for the Unity-style Scene Hierarchy.
#[derive(Debug, Clone, Default)]
pub struct HierarchyState {
    pub renaming_entity: Option<EntityId>,
    pub rename_buf: String,
    pub expand_all_override: Option<bool>,
}

/// Optional cross-window action requested from Hierarchy interactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HierarchyAction {
    None,
    PrefabSaved,
}

fn node_or_descendant_matches(scene: &SceneGraph, id: EntityId, filter_lower: &str) -> bool {
    if filter_lower.is_empty() {
        return true;
    }
    let Some(node) = scene.get(id) else {
        return false;
    };
    if node.name.to_ascii_lowercase().contains(filter_lower) {
        return true;
    }
    node.children
        .iter()
        .any(|&cid| node_or_descendant_matches(scene, cid, filter_lower))
}

fn node_icon_and_color(scene: &SceneGraph, id: EntityId, is_enabled: bool) -> (&'static str, Color32) {
    let Some(node) = scene.get(id) else {
        return ("□", Color32::GRAY);
    };
    if !is_enabled {
        return ("○", Color32::from_rgb(105, 110, 120));
    }
    if node.prefab_source.is_some() {
        return ("◆", Color32::from_rgb(105, 198, 255));
    }
    if node.character.is_some() {
        return ("★", Color32::from_rgb(255, 215, 110));
    }
    if node.camera.is_some() {
        return ("◉", Color32::from_rgb(100, 225, 255));
    }
    if node.light.is_some() {
        return ("☀", Color32::from_rgb(255, 200, 95));
    }
    if node.animator.is_some() {
        return ("◎", Color32::from_rgb(130, 235, 195));
    }
    if node.audio.is_some() {
        return ("♪", Color32::from_rgb(145, 230, 130));
    }
    if node.mesh_renderer.is_some() {
        return ("▤", Color32::from_rgb(210, 222, 238));
    }
    ("□", Color32::from_rgb(160, 170, 185))
}

fn handle_drop_onto_entity(
    state: &mut EngineState,
    target_parent: Option<EntityId>,
    payload: StudioDragPayload,
) -> HierarchyAction {
    match payload {
        StudioDragPayload::SceneEntity { id, .. } => {
            if target_parent != Some(id) {
                if let Err(err) = state.scene.reparent(id, target_parent) {
                    state.console.warn("Hierarquia", err);
                } else {
                    state.scene.propagate_transforms();
                    state.scene.sync_prev_transforms();
                    state.scene_needs_full_rebuild = true;
                }
            }
            HierarchyAction::None
        }
        StudioDragPayload::AssetFile { path, .. } => {
            let ext_lower = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            if ext_lower.ends_with(".prefab.json") {
                let spawn_pos = if target_parent.is_some() {
                    Some(glam::Vec3::ZERO)
                } else {
                    None
                };
                if let Err(err) = state.instantiate_prefab_file(&path, target_parent, spawn_pos) {
                    state.console.error("Prefab", err);
                }
            } else if ext_lower.ends_with(".glb") || ext_lower.ends_with(".gltf") {
                match state.import_gltf_file(&path) {
                    Ok(nid) => {
                        if let Some(pid) = target_parent {
                            let _ = state.scene.reparent(nid, Some(pid));
                            if let Some(n) = state.scene.get_mut(nid) {
                                n.local_transform.position = glam::Vec3::ZERO;
                            }
                            state.scene.propagate_transforms();
                        }
                    }
                    Err(err) => state.console.error("glTF", err),
                }
            } else if ext_lower.ends_with(".rhai") {
                if let Some(eid) = target_parent.or(state.selected_entity) {
                    if let Ok(src) = std::fs::read_to_string(&path) {
                        let stem = path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("script")
                            .to_string();
                        attach_script_to_entity(state, eid, stem, src);
                    }
                }
            } else if ext_lower.ends_with(".mat.json") {
                if let Some(eid) = target_parent.or(state.selected_entity) {
                    match load_material_json(&path) {
                        Ok(mat) => {
                            let mid = state.scene.add_material(mat);
                            if let Some(mr) = state
                                .scene
                                .get_mut(eid)
                                .and_then(|n| n.mesh_renderer.as_mut())
                            {
                                mr.material_id = mid;
                                state.scene_needs_full_rebuild = true;
                            }
                        }
                        Err(err) => state.console.error("Material", err),
                    }
                }
            } else if matches!(
                DiskAssetKind::from_path(&path),
                Some(DiskAssetKind::Texture)
            ) {
                if let Some(eid) = target_parent.or(state.selected_entity) {
                    if let Ok(tid) = import_texture_file(&path, &mut state.scene, true) {
                        if let Some(mid) = state
                            .scene
                            .get(eid)
                            .and_then(|n| n.mesh_renderer)
                            .map(|mr| mr.material_id)
                        {
                            if let Some(m) = state.scene.get_material_mut(mid) {
                                m.base_color_tex = Some(tid);
                            }
                            state.scene_needs_full_rebuild = true;
                        }
                    }
                }
            }
            HierarchyAction::None
        }
        StudioDragPayload::SceneMaterial { id: mat_id, .. } => {
            if let Some(eid) = target_parent {
                if let Some(mr) = state
                    .scene
                    .get_mut(eid)
                    .and_then(|n| n.mesh_renderer.as_mut())
                {
                    mr.material_id = mat_id;
                    state.scene_needs_full_rebuild = true;
                }
            }
            HierarchyAction::None
        }
    }
}

/// Renders the Unity-style Scene Hierarchy inside the left panel.
pub fn draw_hierarchy_panel(
    ui: &mut Ui,
    state: &mut EngineState,
    hier_state: &mut HierarchyState,
) -> HierarchyAction {
    let mut action = HierarchyAction::None;

    ui.horizontal(|ui| {
        ui.heading("Hierarquia");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("−")
                .on_hover_text("Recolher todos os grupos")
                .clicked()
            {
                hier_state.expand_all_override = Some(false);
            }
            if ui
                .small_button("+")
                .on_hover_text("Expandir todos os grupos")
                .clicked()
            {
                hier_state.expand_all_override = Some(true);
            }
        });
    });

    ui.horizontal(|ui| {
        ui.add(
            TextEdit::singleline(&mut state.search_filter)
                .desired_width(135.0)
                .hint_text("Filtrar objetos..."),
        );
        if !state.search_filter.is_empty() && ui.small_button("×").clicked() {
            state.search_filter.clear();
        }

        ui.menu_button("+ Criar ▾", |ui| {
            let items = [
                ("Objeto Vazio", SpawnPrimitiveKind::Empty),
                ("Cubo", SpawnPrimitiveKind::Cube),
                ("Esfera", SpawnPrimitiveKind::Sphere),
                ("Cápsula", SpawnPrimitiveKind::Capsule),
                ("Plano", SpawnPrimitiveKind::Plane),
                ("Luz Pontual", SpawnPrimitiveKind::PointLight),
                ("Luz de Área", SpawnPrimitiveKind::AreaLight),
                ("Luz Direcional", SpawnPrimitiveKind::DirectionalLight),
                ("Câmera", SpawnPrimitiveKind::Camera),
                ("Emissor de Áudio", SpawnPrimitiveKind::AudioEmitter),
            ];
            for (label, kind) in items {
                if ui.button(label).clicked() {
                    let parent = state.selected_entity;
                    let new_id = state.spawn_primitive(kind);
                    if let Some(pid) = parent {
                        let _ = state.scene.reparent(new_id, Some(pid));
                        if let Some(n) = state.scene.get_mut(new_id) {
                            n.local_transform.position = glam::Vec3::ZERO;
                        }
                        state.scene.propagate_transforms();
                    }
                    ui.close();
                }
            }
        });
    });

    // Quick toolbar for selected entity
    if let Some(sel) = state.selected_entity {
        if state.scene.get(sel).is_some() {
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("Duplicar").clicked() {
                    if let Some(dup) = state.scene.duplicate_subtree(sel) {
                        state.scene.propagate_transforms();
                        state.scene.sync_prev_transforms();
                        state.physics.sync_from_scene(&state.scene);
                        state.scene_needs_full_rebuild = true;
                        state.select_entity(Some(dup));
                    }
                }
                if ui.small_button("Excluir").clicked() {
                    state.scene.delete_node_recursive(sel);
                    state.scene.propagate_transforms();
                    state.physics.sync_from_scene(&state.scene);
                    state.scene_needs_full_rebuild = true;
                    state.select_entity(None);
                }
                if ui
                    .small_button("◆ Prefab")
                    .on_hover_text("Salvar objeto selecionado na pasta Prefabs do projeto")
                    .clicked()
                {
                    if let Some(dir) = crate::asset_manager::active_assets_dir().map(|d| d.join("Prefabs")) {
                        match state.save_entity_as_prefab(sel, &dir) {
                            Ok(_) => action = HierarchyAction::PrefabSaved,
                            Err(err) => state.console.error("Prefab", err),
                        }
                    } else {
                        state.console.warn("Prefab", "Abra ou crie um projeto antes de salvar prefabs.");
                    }
                }
            });
        }
    }

    ui.separator();

    // F2 rename shortcut when focused inside hierarchy
    if !state.play_mode
        && !ui.ctx().egui_wants_keyboard_input()
        && ui.input(|i| i.key_pressed(Key::F2))
    {
        if let Some(sel) = state.selected_entity {
            if let Some(n) = state.scene.get(sel) {
                hier_state.renaming_entity = Some(sel);
                hier_state.rename_buf = n.name.clone();
            }
        }
    }

    // Unity Scene Header row (also acts as Root drop zone)
    let scene_header_frame = Frame::NONE
        .fill(Color32::from_rgb(26, 30, 39))
        .inner_margin(Margin::symmetric(6, 4))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 52, 68)));
    let (root_drop_resp, dropped_on_root) = ui.dnd_drop_zone::<StudioDragPayload, ()>(scene_header_frame, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("⊞ Cena: {}", state.scene_preset.display_name()))
                    .strong()
                    .size(12.0)
                    .color(Color32::from_rgb(185, 225, 250)),
            );
        });
    });
    if let Some(payload) = dropped_on_root {
        let act = handle_drop_onto_entity(state, None, (*payload).clone());
        if act != HierarchyAction::None {
            action = act;
        }
    }
    if root_drop_resp.response.hovered()
        && egui::DragAndDrop::has_any_payload(ui.ctx())
    {
        ui.painter().rect_stroke(
            root_drop_resp.response.rect,
            2.0,
            Stroke::new(1.5, Color32::from_rgb(100, 210, 255)),
            egui::StrokeKind::Outside,
        );
    }

    let roots = state.scene.roots().to_vec();
    let filter_lower = state.search_filter.trim().to_ascii_lowercase();
    let mut deferred = DeferredHierarchyOps::default();

    ScrollArea::vertical()
        .id_salt("unity_hierarchy_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for root_id in roots {
                draw_tree_node(
                    ui,
                    state,
                    hier_state,
                    root_id,
                    &filter_lower,
                    &mut deferred,
                );
            }
        });

    hier_state.expand_all_override = None;

    if let Some(id) = deferred.toggle_enabled {
        if let Some(node) = state.scene.get_mut(id) {
            node.enabled = !node.enabled;
        }
        state.physics.sync_from_scene(&state.scene);
        state.scene_needs_full_rebuild = true;
    }
    if let Some(id) = deferred.select {
        state.select_entity(Some(id));
    }
    if let Some(id) = deferred.focus {
        state.select_entity(Some(id));
        state.focus_camera_on_entity(id);
    }
    if let Some((eid, new_name)) = deferred.commit_rename {
        if !new_name.trim().is_empty() {
            if let Some(n) = state.scene.get_mut(eid) {
                n.name = new_name.trim().to_string();
            }
        }
        hier_state.renaming_entity = None;
    }
    if let Some((parent_id, kind)) = deferred.create_child {
        let new_id = state.spawn_primitive(kind);
        let _ = state.scene.reparent(new_id, Some(parent_id));
        if let Some(n) = state.scene.get_mut(new_id) {
            n.local_transform.position = glam::Vec3::ZERO;
        }
        state.scene.propagate_transforms();
    }
    if let Some(id) = deferred.duplicate {
        if let Some(dup) = state.scene.duplicate_subtree(id) {
            state.scene.propagate_transforms();
            state.scene.sync_prev_transforms();
            state.physics.sync_from_scene(&state.scene);
            state.scene_needs_full_rebuild = true;
            state.select_entity(Some(dup));
        }
    }
    if let Some(id) = deferred.delete {
        state.scene.delete_node_recursive(id);
        state.scene.propagate_transforms();
        state.physics.sync_from_scene(&state.scene);
        state.scene_needs_full_rebuild = true;
        if state.selected_entity == Some(id) {
            state.select_entity(None);
        }
    }
    if let Some((child_id, new_parent)) = deferred.reparent {
        if let Err(err) = state.scene.reparent(child_id, new_parent) {
            state.console.warn("Hierarquia", err);
        } else {
            state.scene.propagate_transforms();
            state.scene_needs_full_rebuild = true;
        }
    }
    if let Some(id) = deferred.save_prefab {
        if let Some(dir) = crate::asset_manager::active_assets_dir().map(|d| d.join("Prefabs")) {
            match state.save_entity_as_prefab(id, &dir) {
                Ok(_) => action = HierarchyAction::PrefabSaved,
                Err(err) => state.console.error("Prefab", err),
            }
        } else {
            state.console.warn("Prefab", "Abra ou crie um projeto antes de salvar prefabs.");
        }
    }
    if let Some(id) = deferred.apply_prefab {
        match apply_prefab_overrides(&mut state.scene, id) {
            Ok(p) => {
                action = HierarchyAction::PrefabSaved;
                state.console.info("Prefab", format!("Overrides aplicados em '{}'.", p.display()));
            }
            Err(err) => state.console.error("Prefab", err),
        }
    }
    if let Some(id) = deferred.revert_prefab {
        match revert_prefab_instance(&mut state.scene, id) {
            Ok(nid) => {
                state.physics.sync_from_scene(&state.scene);
                state.scene_needs_full_rebuild = true;
                state.select_entity(Some(nid));
                state.console.info("Prefab", "Instância revertida para o Prefab do disco.");
            }
            Err(err) => state.console.error("Prefab", err),
        }
    }
    if let Some(id) = deferred.unpack_prefab {
        unpack_prefab(&mut state.scene, id);
        state.console.info("Prefab", "Prefab desvinculado.");
    }
    if let Some((target_parent, payload)) = deferred.drop_onto {
        let act = handle_drop_onto_entity(state, target_parent, payload);
        if act != HierarchyAction::None {
            action = act;
        }
    }

    action
}

#[derive(Default)]
struct DeferredHierarchyOps {
    toggle_enabled: Option<EntityId>,
    select: Option<EntityId>,
    focus: Option<EntityId>,
    commit_rename: Option<(EntityId, String)>,
    create_child: Option<(EntityId, SpawnPrimitiveKind)>,
    duplicate: Option<EntityId>,
    delete: Option<EntityId>,
    reparent: Option<(EntityId, Option<EntityId>)>,
    save_prefab: Option<EntityId>,
    apply_prefab: Option<EntityId>,
    revert_prefab: Option<EntityId>,
    unpack_prefab: Option<EntityId>,
    drop_onto: Option<(Option<EntityId>, StudioDragPayload)>,
}

fn draw_tree_node(
    ui: &mut Ui,
    state: &EngineState,
    hier_state: &mut HierarchyState,
    id: EntityId,
    filter_lower: &str,
    ops: &mut DeferredHierarchyOps,
) {
    if !node_or_descendant_matches(&state.scene, id, filter_lower) {
        return;
    }
    let Some(node) = state.scene.get(id) else {
        return;
    };
    let children = node.children.clone();
    let is_selected = state.selected_entity == Some(id);
    let is_enabled = node.enabled;
    let is_prefab = node.prefab_source.is_some();
    let is_active_char = node.character.as_ref().is_some_and(|c| c.active);
    let name = node.name.clone();
    let has_parent = node.parent.is_some();

    let header_id = Id::unique(("unity_tree_node", id.0));
    let mut collapsing = CollapsingState::load_with_default_open(ui.ctx(), header_id, true);
    if let Some(open) = hier_state.expand_all_override {
        collapsing.set_open(open);
    }

    let header_res = collapsing.show_header(ui, |ui| {
        if children.is_empty() {
            ui.add_space(14.0);
        }
        let eye_txt = if is_enabled { "●" } else { "○" };
        if ui
            .small_button(eye_txt)
            .on_hover_text("Ativar / Desativar objeto")
            .clicked()
        {
            ops.toggle_enabled = Some(id);
        }

        if hier_state.renaming_entity == Some(id) {
            let te = ui.add(
                TextEdit::singleline(&mut hier_state.rename_buf).desired_width(140.0),
            );
            te.request_focus();
            if te.lost_focus() || ui.input(|i| i.key_pressed(Key::Enter)) {
                ops.commit_rename = Some((id, hier_state.rename_buf.clone()));
            }
            return;
        }

        let (icon, icon_col) = node_icon_and_color(&state.scene, id, is_enabled);
        let name_col = if is_active_char {
            Color32::from_rgb(255, 215, 110)
        } else if is_prefab && is_enabled {
            Color32::from_rgb(125, 205, 255)
        } else if !is_enabled {
            Color32::from_rgb(115, 120, 130)
        } else {
            Color32::from_rgb(225, 232, 240)
        };

        // Row acts as both DragSource (drag entity to Assets/Hierarchy) and DropTarget;
        // both the colored icon and the label trigger selection cleanly.
        let (icon_resp, row_resp) = ui
            .horizontal(|ui| {
                let ir = ui.add(
                    egui::Label::new(RichText::new(icon).color(icon_col).size(12.0))
                        .sense(Sense::click()),
                );
                let br = ui.add(
                    egui::Button::selectable(is_selected, RichText::new(&name).color(name_col))
                        .sense(Sense::click_and_drag()),
                );
                (ir, br)
            })
            .inner;

        if icon_resp.clicked() || row_resp.clicked() {
            ops.select = Some(id);
        }
        if row_resp.double_clicked() {
            ops.focus = Some(id);
        }
        if row_resp.drag_started() {
            egui::DragAndDrop::set_payload(
                ui.ctx(),
                StudioDragPayload::SceneEntity {
                    id,
                    name: name.clone(),
                },
            );
        }

        // Drop detection on this row
        if let Some(payload) = row_resp.dnd_hover_payload::<StudioDragPayload>() {
            let valid = match &*payload {
                StudioDragPayload::SceneEntity { id: src_id, .. } => *src_id != id,
                _ => true,
            };
            if valid {
                ui.painter().rect_stroke(
                    row_resp.rect,
                    3.0,
                    Stroke::new(1.5, Color32::from_rgb(100, 215, 255)),
                    egui::StrokeKind::Outside,
                );
            }
        }
        if let Some(payload) = row_resp.dnd_release_payload::<StudioDragPayload>() {
            ops.drop_onto = Some((Some(id), (*payload).clone()));
        }

        row_resp.context_menu(|ui| {
            ui.menu_button("Criar Filho ▸", |ui| {
                for (lbl, kind) in [
                    ("Vazio", SpawnPrimitiveKind::Empty),
                    ("Cubo", SpawnPrimitiveKind::Cube),
                    ("Esfera", SpawnPrimitiveKind::Sphere),
                    ("Cápsula", SpawnPrimitiveKind::Capsule),
                    ("Luz Pontual", SpawnPrimitiveKind::PointLight),
                    ("Câmera", SpawnPrimitiveKind::Camera),
                    ("Áudio", SpawnPrimitiveKind::AudioEmitter),
                ] {
                    if ui.button(lbl).clicked() {
                        ops.create_child = Some((id, kind));
                        ui.close();
                    }
                }
            });
            ui.separator();
            if ui.button("Salvar como Prefab (Assets)").clicked() {
                ops.save_prefab = Some(id);
                ui.close();
            }
            if is_prefab {
                if ui.button("Aplicar Alterações ao Prefab").clicked() {
                    ops.apply_prefab = Some(id);
                    ui.close();
                }
                if ui.button("Reverter para Prefab").clicked() {
                    ops.revert_prefab = Some(id);
                    ui.close();
                }
                if ui.button("Desvincular Prefab").clicked() {
                    ops.unpack_prefab = Some(id);
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("Renomear (F2)").clicked() {
                hier_state.renaming_entity = Some(id);
                hier_state.rename_buf = name.clone();
                ui.close();
            }
            if ui.button("Focar Câmera (F)").clicked() {
                ops.focus = Some(id);
                ui.close();
            }
            if ui.button("Duplicar").clicked() {
                ops.duplicate = Some(id);
                ui.close();
            }
            if has_parent && ui.button("Mover para Raiz").clicked() {
                ops.reparent = Some((id, None));
                ui.close();
            }
            ui.separator();
            if ui.button(RichText::new("Excluir").color(Color32::from_rgb(255, 115, 110))).clicked() {
                ops.delete = Some(id);
                ui.close();
            }
        });
    });

    if !children.is_empty() {
        header_res.body(|ui| {
            for cid in children {
                draw_tree_node(ui, state, hier_state, cid, filter_lower, ops);
            }
        });
    }
}
