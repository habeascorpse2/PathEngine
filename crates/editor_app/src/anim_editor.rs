//! Skeletal Animation & Skeleton Editor workspace and 3D viewport bone overlay.

use std::collections::HashSet;

use animation::{
    compute_joint_world_matrices, evaluate_and_apply_animator, evaluate_clip, normalize_clip_time,
};
use egui::{
    collapsing_header::CollapsingState, Align2, Color32, ComboBox, DragValue, FontId, Id,
    PointerButton as EguiMouse, Pos2, Rect, RichText, ScrollArea, Sense, Slider, Stroke, TextEdit,
    Ui, Vec2,
};
use engine_core::{
    AnimationClip, CameraState, ClipId, EntityId, Interpolation, JointChannel, KeyframeTrack,
    Skeleton, Transform,
};
use glam::{EulerRot, Mat4, Quat, Vec3};
use scene::SceneGraph;

use crate::engine_state::EngineState;
use crate::gizmo::{
    project_world_point, ray_axis_closest_t, viewport_pos_to_ray, GizmoMode,
};

const KEYFRAME_TIME_TOLERANCE: f32 = 1e-3;

/// Active interactive 3D drag state for a skeleton bone gizmo.
#[derive(Debug, Clone)]
pub struct ActiveBoneDrag {
    pub entity: EntityId,
    pub joint_index: usize,
    pub axis: usize,
    pub is_rotate: bool,
    pub axis_dir: Vec3,
    pub origin_world: Vec3,
    pub parent_world: Mat4,
    pub start_local_pose: Transform,
    pub start_t: f32,
    pub start_pointer: Pos2,
}

/// Output from 3D skeleton viewport overlay & bone gizmo interaction.
#[derive(Debug, Clone, Copy, Default)]
pub struct SkeletonOverlayResult {
    pub consumed_pointer: bool,
    pub hit_joint: bool,
}

/// Persistent UI state for the Skeletal Animation & Skeleton Editor.
#[derive(Debug, Clone)]
pub struct AnimationEditorState {
    pub target_entity: Option<EntityId>,
    pub selected_joint: Option<usize>,
    pub show_skeleton_overlay: bool,
    pub show_bone_shapes: bool,
    pub always_show_skeleton: bool,
    pub show_joint_labels: bool,
    pub auto_keyframe: bool,
    pub bone_search: String,
    pub new_clip_name: String,
    pub hovered_axis: Option<usize>,
    pub active_drag: Option<ActiveBoneDrag>,
}

impl Default for AnimationEditorState {
    fn default() -> Self {
        Self {
            target_entity: None,
            selected_joint: Some(0),
            show_skeleton_overlay: true,
            show_bone_shapes: true,
            always_show_skeleton: false,
            show_joint_labels: false,
            auto_keyframe: false,
            bone_search: String::new(),
            new_clip_name: "NovaAnimacao".to_string(),
            hovered_axis: None,
            active_drag: None,
        }
    }
}

/// World-space transform and metadata for a single skeleton bone.
#[derive(Debug, Clone)]
pub struct WorldBoneInfo {
    pub index: usize,
    pub name: String,
    pub parent: Option<usize>,
    pub world_pos: Vec3,
    pub world_mat: Mat4,
    pub parent_world_mat: Mat4,
    pub has_channel: bool,
}

/// Returns sorted enabled entities in `scene` that have an `AnimatorComp`.
pub fn animated_entities(scene: &SceneGraph) -> Vec<EntityId> {
    let mut ids: Vec<EntityId> = scene
        .nodes()
        .iter()
        .filter_map(|(&id, n)| {
            if n.animator.is_some() && scene.is_effectively_enabled(id) {
                Some(id)
            } else {
                None
            }
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// Resolves a valid animated entity, preferring `anim_state.target_entity`, then `state_selected`,
/// then `active_character`, then the first animated entity in the scene.
pub fn resolve_animated_target(
    scene: &SceneGraph,
    preferred: Option<EntityId>,
    selected: Option<EntityId>,
    active_character: EntityId,
) -> Option<EntityId> {
    let is_anim = |id: EntityId| scene.get(id).is_some_and(|n| n.animator.is_some());
    if let Some(id) = preferred.filter(|&id| is_anim(id)) {
        return Some(id);
    }
    if let Some(id) = selected.filter(|&id| is_anim(id)) {
        return Some(id);
    }
    if is_anim(active_character) {
        return Some(active_character);
    }
    animated_entities(scene).into_iter().next()
}

/// Evaluates the current animation pose of `entity` and returns world-space joint transforms.
pub fn collect_skeleton_world_bones(scene: &SceneGraph, entity: EntityId) -> Vec<WorldBoneInfo> {
    let Some(node) = scene.get(entity) else {
        return Vec::new();
    };
    let Some(anim) = node.animator.as_ref() else {
        return Vec::new();
    };
    let Some(skeleton) = scene.get_skeleton(anim.skeleton_id) else {
        return Vec::new();
    };

    let active_clip = anim
        .clip_ids
        .get(anim.current_clip)
        .and_then(|&cid| scene.get_clip(cid));

    let local_poses: Vec<Transform> = match active_clip {
        Some(clip) => evaluate_clip(clip, skeleton, anim.time),
        None => skeleton.joints.iter().map(|j| j.rest_local).collect(),
    };

    let keyed_joints: HashSet<usize> = active_clip
        .map(|c| c.channels.iter().map(|ch| ch.joint_index).collect())
        .unwrap_or_default();

    let joint_local_mats = compute_joint_world_matrices(skeleton, &local_poses);

    // Resolve the actual skinned mesh node's world_matrix: for grounded characters, the parent root
    // sits at physics capsule center (+~0.85m), while skinned child sub-meshes hold the grounded offset.
    let is_skinned_node = |id: EntityId| -> bool {
        scene
            .get(id)
            .and_then(|n| n.mesh_renderer)
            .and_then(|mr| scene.get_mesh(mr.dynamic_mesh.unwrap_or(mr.mesh_id)))
            .is_some_and(|m| m.skin.is_some())
    };
    let skin_root_world = if is_skinned_node(entity) {
        node.world_matrix
    } else {
        let mut desc = scene.descendants(entity);
        desc.sort_unstable();
        desc.into_iter()
            .find(|&cid| is_skinned_node(cid))
            .and_then(|cid| scene.get(cid))
            .map(|cn| cn.world_matrix)
            .unwrap_or(node.world_matrix)
    };

    skeleton
        .joints
        .iter()
        .enumerate()
        .map(|(index, joint)| {
            let local_mat = joint_local_mats
                .get(index)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let parent_local = joint
                .parent
                .and_then(|p| joint_local_mats.get(p).copied())
                .unwrap_or(Mat4::IDENTITY);
            let world_mat = skin_root_world * local_mat;
            let parent_world_mat = skin_root_world * parent_local;
            WorldBoneInfo {
                index,
                name: joint.name.clone(),
                parent: joint.parent,
                world_pos: world_mat.w_axis.truncate(),
                world_mat,
                parent_world_mat,
                has_channel: keyed_joints.contains(&index),
            }
        })
        .collect()
}

fn upsert_track_key<T: Copy>(track: &mut KeyframeTrack<T>, time: f32, value: T) {
    let t = time.max(0.0);
    if let Some(existing) = track
        .times
        .iter()
        .position(|&kt| (kt - t).abs() <= KEYFRAME_TIME_TOLERANCE)
    {
        track.times[existing] = t;
        if existing < track.values.len() {
            track.values[existing] = value;
        }
        return;
    }

    let insert_idx = track.times.partition_point(|&kt| kt < t);
    track.times.insert(insert_idx, t);
    track.values.insert(insert_idx, value);
}

fn remove_track_key<T>(track: &mut KeyframeTrack<T>, time: f32) -> bool {
    let t = time.max(0.0);
    if let Some(idx) = track
        .times
        .iter()
        .position(|&kt| (kt - t).abs() <= KEYFRAME_TIME_TOLERANCE)
    {
        track.times.remove(idx);
        if idx < track.values.len() {
            track.values.remove(idx);
        }
        true
    } else {
        false
    }
}

/// Inserts or updates a translation, rotation, and scale keyframe for `joint_index` at `time`.
pub fn upsert_joint_keyframe(
    clip: &mut AnimationClip,
    joint_index: usize,
    time: f32,
    pose: Transform,
) {
    let t = normalize_clip_time(clip, time);
    let ch_idx = if let Some(idx) = clip
        .channels
        .iter()
        .position(|c| c.joint_index == joint_index)
    {
        idx
    } else {
        clip.channels.push(JointChannel {
            joint_index,
            translation: None,
            rotation: None,
            scale: None,
        });
        clip.channels.len() - 1
    };

    let ch = &mut clip.channels[ch_idx];
    let tr = ch.translation.get_or_insert_with(|| KeyframeTrack {
        times: Vec::new(),
        values: Vec::new(),
        interpolation: Interpolation::Linear,
    });
    upsert_track_key(tr, t, pose.position);

    let rot = ch.rotation.get_or_insert_with(|| KeyframeTrack {
        times: Vec::new(),
        values: Vec::new(),
        interpolation: Interpolation::Linear,
    });
    upsert_track_key(rot, t, pose.rotation.normalize());

    let sc = ch.scale.get_or_insert_with(|| KeyframeTrack {
        times: Vec::new(),
        values: Vec::new(),
        interpolation: Interpolation::Linear,
    });
    upsert_track_key(sc, t, pose.scale);
}

/// Removes any keyframe near `time` on `joint_index`, returning `true` if any key was removed.
pub fn remove_joint_keyframe(clip: &mut AnimationClip, joint_index: usize, time: f32) -> bool {
    let time = normalize_clip_time(clip, time);
    let Some(ch_pos) = clip
        .channels
        .iter()
        .position(|c| c.joint_index == joint_index)
    else {
        return false;
    };

    let mut removed = false;
    {
        let ch = &mut clip.channels[ch_pos];
        if let Some(ref mut tr) = ch.translation {
            removed |= remove_track_key(tr, time);
            if tr.times.is_empty() {
                ch.translation = None;
            }
        }
        if let Some(ref mut rot) = ch.rotation {
            removed |= remove_track_key(rot, time);
            if rot.times.is_empty() {
                ch.rotation = None;
            }
        }
        if let Some(ref mut sc) = ch.scale {
            removed |= remove_track_key(sc, time);
            if sc.times.is_empty() {
                ch.scale = None;
            }
        }
    }

    let ch = &clip.channels[ch_pos];
    if ch.translation.is_none() && ch.rotation.is_none() && ch.scale.is_none() {
        clip.channels.remove(ch_pos);
    }
    removed
}

/// Creates a new [`AnimationClip`] seeded with a root joint rest-pose keyframe and attaches it
/// to `entity`'s [`AnimatorComp`], making it the active clip.
pub fn create_new_clip_for_entity(
    scene: &mut SceneGraph,
    entity: EntityId,
    name: String,
    duration: f32,
) -> Option<ClipId> {
    let skel_id = scene.get(entity)?.animator.as_ref()?.skeleton_id;
    let rest_zero = scene
        .get_skeleton(skel_id)
        .and_then(|s| s.joints.first().map(|j| j.rest_local))
        .unwrap_or(Transform::IDENTITY);

    let mut clip = AnimationClip {
        name: if name.trim().is_empty() {
            "NovaAnimacao".to_string()
        } else {
            name.trim().to_string()
        },
        duration: duration.max(0.2),
        looping: true,
        channels: Vec::new(),
    };
    upsert_joint_keyframe(&mut clip, 0, 0.0, rest_zero);

    let clip_id = scene.add_clip(clip);
    if let Some(anim) = scene.get_mut(entity).and_then(|n| n.animator.as_mut()) {
        anim.clip_ids.push(clip_id);
        anim.current_clip = anim.clip_ids.len() - 1;
        anim.time = 0.0;
    }
    Some(clip_id)
}

/// Re-evaluates skeletal skinning for `entity` and marks all dynamic meshes dirty for GPU upload.
pub fn refresh_skinned_entity(state: &mut EngineState, entity: EntityId) {
    evaluate_and_apply_animator(&mut state.scene, entity);
    let mut ids = vec![entity];
    ids.extend(state.scene.descendants(entity));
    for cid in ids {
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

/// Applies an interactive bone pose edit at the animator's current timestamp, pausing playback
/// so continuous editor ticks do not immediately scrub away from the edited pose.
pub fn apply_bone_pose_edit(
    state: &mut EngineState,
    entity: EntityId,
    joint_index: usize,
    pose: Transform,
) -> bool {
    let Some((clip_id, anim_time)) = state.scene.get_mut(entity).and_then(|n| {
        let anim = n.animator.as_mut()?;
        anim.playing = false;
        let cid = anim.clip_ids.get(anim.current_clip).copied()?;
        Some((cid, anim.time))
    }) else {
        return false;
    };
    let Some(clip) = state.scene.get_clip_mut(clip_id) else {
        return false;
    };
    upsert_joint_keyframe(clip, joint_index, anim_time, pose);
    refresh_skinned_entity(state, entity);
    true
}

fn collect_channel_keyframe_times(ch: &JointChannel) -> Vec<f32> {
    let mut times = Vec::new();
    for src in [
        ch.translation.as_ref().map(|t| t.times.as_slice()),
        ch.rotation.as_ref().map(|t| t.times.as_slice()),
        ch.scale.as_ref().map(|t| t.times.as_slice()),
    ]
    .into_iter()
    .flatten()
    {
        for &t in src {
            if !times.iter().any(|&ex: &f32| (ex - t).abs() <= KEYFRAME_TIME_TOLERANCE) {
                times.push(t);
            }
        }
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times
}

/// Renders the Unity-style Animation & Skeleton Editor inside a dedicated floating window.
#[allow(dead_code)]
pub fn draw_animation_window(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut EngineState,
    anim_state: &mut AnimationEditorState,
) {
    if !*open {
        return;
    }
    egui::Window::new("Animação & Esqueleto")
        .open(open)
        .default_size([960.0, 520.0])
        .min_size([620.0, 320.0])
        .resizable(true)
        .collapsible(true)
        .show(ctx, |ui| {
            draw_animation_editor(ui, state, anim_state);
        });
}

/// Renders the full 3-column Skeletal Animation & Skeleton Editor workspace.
pub fn draw_animation_editor(
    ui: &mut Ui,
    state: &mut EngineState,
    anim_state: &mut AnimationEditorState,
) {
    let target = resolve_animated_target(
        &state.scene,
        anim_state.target_entity,
        state.selected_entity,
        state.active_character,
    );
    anim_state.target_entity = target;

    // Header strip: select animated entity + 3D skeleton overlay toggles
    let entities = animated_entities(&state.scene);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Rig / Avatar:").strong());

        if entities.is_empty() {
            ui.label(
                RichText::new("Nenhum objeto com Animador Esquelético na cena.")
                    .color(Color32::GRAY),
            );
            return;
        }

        for &eid in &entities {
            let name = state
                .scene
                .get(eid)
                .map(|n| n.name.as_str())
                .unwrap_or("Entidade");
            let selected = target == Some(eid);
            if ui.selectable_label(selected, name).clicked() {
                anim_state.target_entity = Some(eid);
                anim_state.selected_joint = Some(0);
                state.select_entity(Some(eid));
            }
        }

        ui.separator();
        let rec_lbl = if anim_state.auto_keyframe {
            RichText::new("● Gravar (Auto-Key)").strong().color(Color32::from_rgb(255, 95, 95))
        } else {
            RichText::new("○ Auto-Key").color(Color32::LIGHT_GRAY)
        };
        if ui.selectable_label(anim_state.auto_keyframe, rec_lbl).clicked() {
            anim_state.auto_keyframe = !anim_state.auto_keyframe;
        }

        ui.separator();
        ui.checkbox(&mut anim_state.show_skeleton_overlay, "Esqueleto 3D");
        ui.checkbox(&mut anim_state.show_bone_shapes, "Ossos Sólidos");
        ui.checkbox(&mut anim_state.show_joint_labels, "Rótulos");
        ui.checkbox(&mut anim_state.always_show_skeleton, "Sempre Visível");
    });

    let Some(entity) = anim_state.target_entity else {
        return;
    };
    let Some(anim_comp) = state
        .scene
        .get(entity)
        .and_then(|n| n.animator.clone())
    else {
        return;
    };
    let Some(skeleton) = state.scene.get_skeleton(anim_comp.skeleton_id).cloned() else {
        ui.label("Esqueleto não encontrado.");
        return;
    };

    if anim_state
        .selected_joint
        .is_some_and(|j| j >= skeleton.joints.len())
    {
        anim_state.selected_joint = (!skeleton.joints.is_empty()).then_some(0);
    }

    ui.separator();

    let max_rect = ui.available_rect_before_wrap();
    let total_w = max_rect.width().max(320.0);
    let total_h = max_rect.height().max(90.0);
    let left_w = (total_w * 0.25).clamp(180.0, 280.0);
    let right_w = (total_w * 0.28).clamp(210.0, 320.0);
    let sep_w = 10.0;
    let mid_w = (total_w - left_w - right_w - sep_w * 2.0).max(160.0);

    let left_rect = Rect::from_min_size(max_rect.min, Vec2::new(left_w, total_h));
    let mid_x = max_rect.min.x + left_w + sep_w;
    let mid_rect = Rect::from_min_size(egui::pos2(mid_x, max_rect.min.y), Vec2::new(mid_w, total_h));
    let right_x = mid_x + mid_w + sep_w;
    let right_rect = Rect::from_min_size(egui::pos2(right_x, max_rect.min.y), Vec2::new(right_w, total_h));

    let sep_stroke = Stroke::new(1.0, Color32::from_rgb(44, 50, 62));
    ui.painter().vline(max_rect.min.x + left_w + sep_w * 0.5, max_rect.y_range(), sep_stroke);
    ui.painter().vline(mid_x + mid_w + sep_w * 0.5, max_rect.y_range(), sep_stroke);

    // 1. LEFT COLUMN: Clips & Bone Hierarchy Tree
    ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
        ui.set_clip_rect(left_rect.intersect(ui.clip_rect()));
        draw_clip_and_bone_tree(ui, state, anim_state, entity, &skeleton);
    });

    // 2. MIDDLE COLUMN: Transport & Interactive Keyframe Timeline
    ui.scope_builder(egui::UiBuilder::new().max_rect(mid_rect), |ui| {
        ui.set_clip_rect(mid_rect.intersect(ui.clip_rect()));
        draw_timeline_panel(ui, state, anim_state, entity, &skeleton);
    });

    // 3. RIGHT COLUMN: Selected Bone Pose & Keyframe Inspector
    ui.scope_builder(egui::UiBuilder::new().max_rect(right_rect), |ui| {
        ui.set_clip_rect(right_rect.intersect(ui.clip_rect()));
        draw_bone_pose_inspector(ui, state, anim_state, entity, &skeleton);
    });

    ui.allocate_space(Vec2::new(total_w, total_h));
}

fn draw_clip_and_bone_tree(
    ui: &mut Ui,
    state: &mut EngineState,
    anim_state: &mut AnimationEditorState,
    entity: EntityId,
    skeleton: &Skeleton,
) {
    let Some(mut anim) = state
        .scene
        .get(entity)
        .and_then(|n| n.animator.clone())
    else {
        return;
    };

    let current_clip_id = anim.clip_ids.get(anim.current_clip).copied();
    let current_name = current_clip_id
        .and_then(|cid| state.scene.get_clip(cid))
        .map(|c| c.name.clone())
        .unwrap_or_else(|| "(Sem Clipe)".to_string());

    ui.horizontal(|ui| {
        ui.label("Clipe:");
        let prev = anim.current_clip;
        ComboBox::from_id_salt(("anim_ed_clip", entity.0))
            .selected_text(current_name)
            .width(120.0)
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
        if anim.current_clip != prev {
            anim.time = 0.0;
            if let Some(n) = state.scene.get_mut(entity) {
                n.animator = Some(anim.clone());
            }
            refresh_skinned_entity(state, entity);
        }
    });

    ui.horizontal(|ui| {
        ui.add(
            TextEdit::singleline(&mut anim_state.new_clip_name)
                .desired_width(92.0)
                .hint_text("Nome"),
        );
        if ui.small_button("+ Novo").clicked() {
            let name = anim_state.new_clip_name.clone();
            if create_new_clip_for_entity(&mut state.scene, entity, name, 1.5).is_some() {
                refresh_skinned_entity(state, entity);
                state.console.info("Animação", "Novo clipe esquelético criado.");
            }
        }
        if ui.small_button("Duplicar").clicked() {
            if let Some(mut dup) = current_clip_id.and_then(|cid| state.scene.get_clip(cid)).cloned() {
                dup.name = format!("{}_Copia", dup.name);
                let new_id = state.scene.add_clip(dup);
                if let Some(a) = state.scene.get_mut(entity).and_then(|n| n.animator.as_mut()) {
                    a.clip_ids.push(new_id);
                    a.current_clip = a.clip_ids.len() - 1;
                    a.time = 0.0;
                }
                refresh_skinned_entity(state, entity);
            }
        }
    });

    ui.separator();
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("Avatar ({})", skeleton.joints.len())).strong(),
        );
        ui.add(
            TextEdit::singleline(&mut anim_state.bone_search)
                .desired_width(90.0)
                .hint_text("Filtrar osso..."),
        );
    });

    let keyed_joints: HashSet<usize> = current_clip_id
        .and_then(|cid| state.scene.get_clip(cid))
        .map(|c| c.channels.iter().map(|ch| ch.joint_index).collect())
        .unwrap_or_default();
    let search_lower = anim_state.bone_search.trim().to_ascii_lowercase();

    let mut roots: Vec<usize> = (0..skeleton.joints.len())
        .filter(|&i| skeleton.joints[i].parent.is_none())
        .collect();
    if roots.is_empty() && !skeleton.joints.is_empty() {
        roots.push(0);
    }

    let tree_h = ui.available_height().max(40.0);
    ScrollArea::vertical()
        .id_salt(("bone_tree_scroll", entity.0))
        .max_height(tree_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if !search_lower.is_empty() {
                for (i, j) in skeleton.joints.iter().enumerate() {
                    if !j.name.to_ascii_lowercase().contains(&search_lower) {
                        continue;
                    }
                    let is_sel = anim_state.selected_joint == Some(i);
                    let badge = if keyed_joints.contains(&i) { "◆ " } else { "" };
                    let label = format!("{badge}[{i:02}] {}", j.name);
                    if ui.selectable_label(is_sel, label).clicked() {
                        anim_state.selected_joint = Some(i);
                    }
                }
            } else {
                for r in roots {
                    draw_bone_tree_node(
                        ui,
                        skeleton,
                        r,
                        &keyed_joints,
                        &mut anim_state.selected_joint,
                    );
                }
            }
        });
}

fn draw_bone_tree_node(
    ui: &mut Ui,
    skeleton: &Skeleton,
    joint_idx: usize,
    keyed_joints: &HashSet<usize>,
    selected_joint: &mut Option<usize>,
) {
    let children: Vec<usize> = skeleton
        .joints
        .iter()
        .enumerate()
        .filter_map(|(i, j)| (j.parent == Some(joint_idx) && i != joint_idx).then_some(i))
        .collect();

    let joint = &skeleton.joints[joint_idx];
    let is_selected = *selected_joint == Some(joint_idx);
    let badge = if keyed_joints.contains(&joint_idx) {
        "◆ "
    } else {
        ""
    };
    let label = format!("{badge}[{joint_idx:02}] {}", joint.name);
    let text = if is_selected {
        RichText::new(label).strong().color(Color32::from_rgb(255, 215, 110))
    } else if keyed_joints.contains(&joint_idx) {
        RichText::new(label).color(Color32::from_rgb(130, 220, 250))
    } else {
        RichText::new(label)
    };

    let header_id = Id::unique(("anim_bone_node", joint_idx));
    let collapsing = CollapsingState::load_with_default_open(ui.ctx(), header_id, true);
    let header_res = collapsing.show_header(ui, |ui| {
        if children.is_empty() {
            ui.add_space(14.0);
        }
        if ui.selectable_label(is_selected, text).clicked() {
            *selected_joint = Some(joint_idx);
        }
    });

    if !children.is_empty() {
        header_res.body(|ui| {
            for c in children {
                draw_bone_tree_node(ui, skeleton, c, keyed_joints, selected_joint);
            }
        });
    }
}

fn draw_timeline_panel(
    ui: &mut Ui,
    state: &mut EngineState,
    anim_state: &mut AnimationEditorState,
    entity: EntityId,
    skeleton: &Skeleton,
) {
    let Some(mut anim) = state.scene.get(entity).and_then(|n| n.animator.clone()) else {
        return;
    };
    let Some(clip_id) = anim.clip_ids.get(anim.current_clip).copied() else {
        ui.label("Nenhum clipe selecionado.");
        return;
    };
    let Some(mut clip) = state.scene.get_clip(clip_id).cloned() else {
        return;
    };

    let mut dirty_anim = false;
    let mut dirty_clip = false;

    let duration = clip.duration.max(0.05);
    let step_dt = (duration / 24.0).clamp(0.02, 0.1);

    ui.horizontal_wrapped(|ui| {
        if ui.small_button("|<").on_hover_text("Início").clicked() {
            anim.time = 0.0;
            anim.playing = false;
            dirty_anim = true;
        }
        if ui.small_button("<|").on_hover_text("Quadro anterior").clicked() {
            anim.time = (anim.time - step_dt).max(0.0);
            anim.playing = false;
            dirty_anim = true;
        }
        let play_lbl = if anim.playing { "⏸" } else { "▶" };
        if ui.button(play_lbl).on_hover_text("Play / Pausar").clicked() {
            anim.playing = !anim.playing;
            dirty_anim = true;
        }
        if ui.small_button("|>").on_hover_text("Próximo quadro").clicked() {
            anim.time = (anim.time + step_dt).min(duration);
            anim.playing = false;
            dirty_anim = true;
        }
        if ui.small_button(">|").on_hover_text("Fim do clipe").clicked() {
            anim.time = duration;
            anim.playing = false;
            dirty_anim = true;
        }
        ui.separator();
        dirty_clip |= ui.checkbox(&mut clip.looping, "Loop").changed();
        ui.add(Slider::new(&mut anim.speed, 0.0..=3.0).text("Vel."));
        for &(lbl, spd) in &[("0.5x", 0.5_f32), ("1x", 1.0_f32), ("2x", 2.0_f32)] {
            if ui.small_button(lbl).clicked() {
                anim.speed = spd;
                dirty_anim = true;
            }
        }
        if ui
            .add(
                DragValue::new(&mut clip.duration)
                    .speed(0.05)
                    .range(0.1..=30.0)
                    .prefix("Dur: ")
                    .suffix("s"),
            )
            .changed()
        {
            dirty_clip = true;
        }
        ui.label(
            RichText::new(format!("{:.2}s / {:.2}s", anim.time, clip.duration))
                .monospace()
                .color(Color32::from_rgb(185, 220, 245)),
        );
    });

    // Interactive ruler & track rows
    let duration = clip.duration.max(0.05);
    let mut track_rows: Vec<(usize, String, Vec<f32>)> = Vec::new();
    for ch in &clip.channels {
        let jname = skeleton
            .joints
            .get(ch.joint_index)
            .map(|j| j.name.clone())
            .unwrap_or_else(|| format!("Joint {}", ch.joint_index));
        track_rows.push((ch.joint_index, jname, collect_channel_keyframe_times(ch)));
    }
    if let Some(sel_j) = anim_state.selected_joint {
        if !track_rows.iter().any(|(j, _, _)| *j == sel_j) {
            let jname = skeleton
                .joints
                .get(sel_j)
                .map(|j| j.name.clone())
                .unwrap_or_else(|| format!("Joint {sel_j}"));
            track_rows.insert(0, (sel_j, jname, Vec::new()));
        }
    }

    // Time scrubber ruler
    let ruler_w = ui.available_width().max(180.0);
    let label_col_w = 105.0_f32.min(ruler_w * 0.35);
    let (ruler_rect, ruler_resp) =
        ui.allocate_exact_size(Vec2::new(ruler_w, 22.0), Sense::click_and_drag());
    let track_x0 = ruler_rect.min.x + label_col_w;
    let track_x1 = ruler_rect.max.x - 6.0;
    let track_span = (track_x1 - track_x0).max(1.0);

    {
        let painter = ui.painter_at(ruler_rect);
        painter.rect_filled(ruler_rect, 4.0, Color32::from_rgb(24, 28, 36));
        let steps = 8;
        for s in 0..=steps {
            let frac = s as f32 / steps as f32;
            let x = track_x0 + frac * track_span;
            painter.line_segment(
                [Pos2::new(x, ruler_rect.min.y + 12.0), Pos2::new(x, ruler_rect.max.y)],
                Stroke::new(1.0, Color32::from_rgb(75, 85, 102)),
            );
            painter.text(
                Pos2::new(x + 2.0, ruler_rect.min.y + 2.0),
                Align2::LEFT_TOP,
                format!("{:.2}s", frac * duration),
                FontId::monospace(9.5),
                Color32::from_rgb(160, 175, 195),
            );
        }

        let play_frac = (anim.time / duration).clamp(0.0, 1.0);
        let px = track_x0 + play_frac * track_span;
        painter.line_segment(
            [Pos2::new(px, ruler_rect.min.y), Pos2::new(px, ruler_rect.max.y)],
            Stroke::new(2.0, Color32::from_rgb(255, 195, 70)),
        );
    }

    if (ruler_resp.clicked() || ruler_resp.dragged()) && track_span > 1.0 {
        if let Some(ptr) = ruler_resp.interact_pointer_pos() {
            let frac = ((ptr.x - track_x0) / track_span).clamp(0.0, 1.0);
            anim.time = frac * duration;
            anim.playing = false;
            dirty_anim = true;
        }
    }

    // Track rows with diamond keyframe markers
    let rows_h = ui.available_height().max(36.0);
    ScrollArea::vertical()
        .id_salt(("anim_timeline_rows", entity.0, clip_id.0))
        .max_height(rows_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for (joint_idx, jname, times) in track_rows {
                let row_w = ui.available_width().max(180.0);
                let (row_rect, row_resp) =
                    ui.allocate_exact_size(Vec2::new(row_w, 20.0), Sense::click());
                let is_sel = anim_state.selected_joint == Some(joint_idx);
                let bg = if is_sel {
                    Color32::from_rgb(35, 50, 72)
                } else {
                    Color32::from_rgb(20, 23, 30)
                };

                {
                    let painter = ui.painter_at(row_rect);
                    painter.rect_filled(row_rect, 3.0, bg);
                    painter.text(
                        Pos2::new(row_rect.min.x + 6.0, row_rect.center().y),
                        Align2::LEFT_CENTER,
                        jname,
                        FontId::proportional(11.0),
                        if is_sel {
                            Color32::from_rgb(255, 215, 110)
                        } else {
                            Color32::from_rgb(195, 210, 225)
                        },
                    );

                    // Playhead line continuation
                    let play_frac = (anim.time / duration).clamp(0.0, 1.0);
                    let px = track_x0 + play_frac * track_span;
                    painter.line_segment(
                        [Pos2::new(px, row_rect.min.y), Pos2::new(px, row_rect.max.y)],
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 195, 70, 130)),
                    );

                    for &kt in &times {
                        let kx = track_x0 + (kt / duration).clamp(0.0, 1.0) * track_span;
                        let ky = row_rect.center().y;
                        let r = 4.5;
                        let pts = vec![
                            Pos2::new(kx, ky - r),
                            Pos2::new(kx + r, ky),
                            Pos2::new(kx, ky + r),
                            Pos2::new(kx - r, ky),
                        ];
                        let col = if (kt - anim.time).abs() < 0.03 {
                            Color32::from_rgb(255, 220, 95)
                        } else {
                            Color32::from_rgb(95, 210, 255)
                        };
                        painter.add(egui::Shape::convex_polygon(
                            pts,
                            col,
                            Stroke::new(1.0, Color32::from_rgb(12, 16, 22)),
                        ));
                    }
                }

                if row_resp.clicked() {
                    anim_state.selected_joint = Some(joint_idx);
                    if let Some(ptr) = row_resp.interact_pointer_pos() {
                        if ptr.x >= track_x0 {
                            let click_t = (((ptr.x - track_x0) / track_span).clamp(0.0, 1.0)) * duration;
                            // Snap to closest keyframe if within 3% of duration
                            let snapped = times
                                .iter()
                                .copied()
                                .min_by(|a, b| (a - click_t).abs().total_cmp(&(b - click_t).abs()))
                                .filter(|&kt| (kt - click_t).abs() <= duration * 0.03)
                                .unwrap_or(click_t);
                            anim.time = snapped;
                            anim.playing = false;
                            dirty_anim = true;
                        }
                    }
                }
            }
        });

    if dirty_clip {
        if let Some(c) = state.scene.get_clip_mut(clip_id) {
            *c = clip;
        }
        dirty_anim = true;
    }
    if dirty_anim {
        if let Some(n) = state.scene.get_mut(entity) {
            n.animator = Some(anim);
        }
        refresh_skinned_entity(state, entity);
    }
}

fn draw_bone_pose_inspector(
    ui: &mut Ui,
    state: &mut EngineState,
    anim_state: &mut AnimationEditorState,
    entity: EntityId,
    skeleton: &Skeleton,
) {
    let Some(joint_idx) = anim_state.selected_joint else {
        ui.label("Selecione um osso na árvore ou viewport.");
        return;
    };
    let Some(joint) = skeleton.joints.get(joint_idx) else {
        return;
    };
    let Some(anim) = state.scene.get(entity).and_then(|n| n.animator.clone()) else {
        return;
    };
    let Some(clip_id) = anim.clip_ids.get(anim.current_clip).copied() else {
        return;
    };
    let Some(clip) = state.scene.get_clip(clip_id).cloned() else {
        return;
    };

    let parent_name = joint
        .parent
        .and_then(|p| skeleton.joints.get(p))
        .map(|j| j.name.as_str())
        .unwrap_or("(Raiz)");

    ui.label(
        RichText::new(format!("Osso [{joint_idx:02}] {}", joint.name))
            .strong()
            .color(Color32::from_rgb(255, 215, 110)),
    );
    ui.label(
        RichText::new(format!("Pai: {parent_name} | Tempo: {:.2}s", anim.time))
            .size(11.0)
            .color(Color32::LIGHT_GRAY),
    );
    ui.separator();

    let inspector_h = ui.available_height().max(40.0);
    ScrollArea::vertical()
        .id_salt(("bone_pose_insp", entity.0, joint_idx))
        .max_height(inspector_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let poses = evaluate_clip(&clip, skeleton, anim.time);
            let mut pose = poses.get(joint_idx).copied().unwrap_or(joint.rest_local);

            let (ry, rx, rz) = pose.rotation.to_euler(EulerRot::YXZ);
            let mut euler_deg = Vec3::new(rx.to_degrees(), ry.to_degrees(), rz.to_degrees());
            let orig_euler = euler_deg;
            let mut changed = false;

            ui.horizontal(|ui| {
                ui.label("Pos:");
                for axis in [&mut pose.position.x, &mut pose.position.y, &mut pose.position.z] {
                    changed |= ui.add(DragValue::new(axis).speed(0.005)).changed();
                }
            });
            ui.horizontal(|ui| {
                ui.label("Rot°:");
                for axis in [&mut euler_deg.x, &mut euler_deg.y, &mut euler_deg.z] {
                    changed |= ui.add(DragValue::new(axis).speed(0.5)).changed();
                }
            });
            if (euler_deg - orig_euler).length_squared() > 1e-6 {
                pose.rotation = Quat::from_euler(
                    EulerRot::YXZ,
                    euler_deg.y.to_radians(),
                    euler_deg.x.to_radians(),
                    euler_deg.z.to_radians(),
                )
                .normalize();
                changed = true;
            }
            ui.horizontal(|ui| {
                ui.label("Esc:");
                for axis in [&mut pose.scale.x, &mut pose.scale.y, &mut pose.scale.z] {
                    changed |= ui.add(DragValue::new(axis).speed(0.01).range(0.05..=10.0)).changed();
                }
            });

            ui.add_space(4.0);
            let mut record_key = changed || anim_state.auto_keyframe && changed;
            let mut remove_key = false;
            let mut reset_rest = false;

            ui.horizontal_wrapped(|ui| {
                if ui
                    .button(RichText::new("+ Gravar Keyframe").color(Color32::from_rgb(120, 235, 155)))
                    .clicked()
                {
                    record_key = true;
                }
                if ui.button("Remover Keyframe").clicked() {
                    remove_key = true;
                }
                if ui.button("Pose Rest").clicked() {
                    reset_rest = true;
                }
            });

            if reset_rest {
                apply_bone_pose_edit(state, entity, joint_idx, joint.rest_local);
            } else if record_key {
                apply_bone_pose_edit(state, entity, joint_idx, pose);
            } else if remove_key {
                if let Some(c) = state.scene.get_clip_mut(clip_id) {
                    if remove_joint_keyframe(c, joint_idx, anim.time) {
                        if let Some(a) = state.scene.get_mut(entity).and_then(|n| n.animator.as_mut()) {
                            a.playing = false;
                        }
                        refresh_skinned_entity(state, entity);
                    }
                }
            }
        });
}

fn dist_point_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Projects and draws the 3D skeleton bone hierarchy & interactive bone transform gizmo inside `viewport_rect`.
#[allow(clippy::too_many_arguments)]
pub fn draw_skeleton_overlay(
    ctx: &egui::Context,
    viewport_rect: Rect,
    camera: &CameraState,
    state: &mut EngineState,
    anim_state: &mut AnimationEditorState,
    gizmo_mode: GizmoMode,
    pointer_clicked_pos: Option<Pos2>,
    viewport_hovered: bool,
) -> SkeletonOverlayResult {
    let mut res = SkeletonOverlayResult::default();
    if !anim_state.show_skeleton_overlay || viewport_rect.width() < 20.0 {
        anim_state.active_drag = None;
        anim_state.hovered_axis = None;
        return res;
    }
    let Some(target) = resolve_animated_target(
        &state.scene,
        anim_state.target_entity,
        state.selected_entity,
        state.active_character,
    ) else {
        anim_state.active_drag = None;
        anim_state.hovered_axis = None;
        return res;
    };

    let (pointer_pos, primary_pressed, primary_down, alt_down) = ctx.input(|i| {
        (
            i.pointer.hover_pos().or_else(|| i.pointer.latest_pos()),
            i.pointer.button_pressed(EguiMouse::Primary),
            i.pointer.button_down(EguiMouse::Primary),
            i.modifiers.alt,
        )
    });

    if !primary_down {
        anim_state.active_drag = None;
    }

    // 1. Continue an active 3D bone gizmo drag
    if let Some(drag) = anim_state.active_drag.clone() {
        res.consumed_pointer = true;
        if let Some(ptr) = pointer_pos {
            let mut updated_pose = drag.start_local_pose;
            if drag.is_rotate {
                let delta_px = ptr - drag.start_pointer;
                let angle = (delta_px.x - delta_px.y) * 0.012;
                let local_axis = [Vec3::X, Vec3::Y, Vec3::Z][drag.axis.min(2)];
                updated_pose.rotation =
                    (drag.start_local_pose.rotation * Quat::from_axis_angle(local_axis, angle))
                        .normalize();
            } else {
                let ray = viewport_pos_to_ray(camera, viewport_rect, ptr);
                if let Some(curr_t) = ray_axis_closest_t(ray, drag.origin_world, drag.axis_dir) {
                    let world_delta = drag.axis_dir * (curr_t - drag.start_t);
                    let local_delta = drag.parent_world.inverse().transform_vector3(world_delta);
                    updated_pose.position = drag.start_local_pose.position + local_delta;
                }
            }
            apply_bone_pose_edit(state, drag.entity, drag.joint_index, updated_pose);
        }
    }

    let bones = collect_skeleton_world_bones(&state.scene, target);
    if bones.is_empty() {
        anim_state.hovered_axis = None;
        return res;
    }

    let vp = camera.view_proj_matrix();
    let projected: Vec<Option<Pos2>> = bones
        .iter()
        .map(|b| project_world_point(b.world_pos, vp, viewport_rect))
        .collect();

    let is_rotate = matches!(gizmo_mode, GizmoMode::Rotate);
    let axis_colors = [
        Color32::from_rgb(245, 86, 92),
        Color32::from_rgb(80, 230, 128),
        Color32::from_rgb(86, 172, 255),
    ];

    // Compute interactive axis handles for currently selected bone
    struct SelectedBoneHandles {
        joint: usize,
        origin: Pos2,
        axes: [Option<(Pos2, Vec3)>; 3],
    }
    let mut sel_handles: Option<SelectedBoneHandles> = None;
    if let Some(sel_j) = anim_state.selected_joint {
        if let (Some(bone), Some(p_origin)) = (bones.get(sel_j), projected.get(sel_j).and_then(|x| *x)) {
            let cam_dist = (camera.position - bone.world_pos).length().max(0.35);
            let axis_len = (cam_dist * 0.14).clamp(0.10, 0.38);
            let raw_dirs = [
                bone.world_mat.x_axis.truncate().normalize_or(Vec3::X),
                bone.world_mat.y_axis.truncate().normalize_or(Vec3::Y),
                bone.world_mat.z_axis.truncate().normalize_or(Vec3::Z),
            ];
            let mut end_pts = [None; 3];
            for (k, dir) in raw_dirs.into_iter().enumerate() {
                if let Some(ep) = project_world_point(bone.world_pos + dir * axis_len, vp, viewport_rect) {
                    end_pts[k] = Some((ep, dir));
                }
            }
            sel_handles = Some(SelectedBoneHandles {
                joint: sel_j,
                origin: p_origin,
                axes: end_pts,
            });
        }
    }

    // 2. Hover & Start Drag on selected bone's 3D axis handles (before joint picking)
    anim_state.hovered_axis = None;
    if anim_state.active_drag.is_none() && viewport_hovered && !alt_down {
        if let (Some(ptr), Some(handles)) = (pointer_pos, sel_handles.as_ref()) {
            let sel_j = handles.joint;
            let p_origin = handles.origin;
            let end_pts = &handles.axes;
            let mut best_axis: Option<(usize, Vec3)> = None;
            let mut best_dist = 12.0_f32;
            for (axis_idx, ep_opt) in end_pts.iter().enumerate() {
                if let Some((ep, dir)) = ep_opt {
                    let d = dist_point_to_segment(ptr, p_origin, *ep).min(ptr.distance(*ep));
                    if d < best_dist {
                        best_dist = d;
                        best_axis = Some((axis_idx, *dir));
                    }
                }
            }
            if let Some((axis_idx, axis_dir)) = best_axis {
                anim_state.hovered_axis = Some(axis_idx);
                res.consumed_pointer = true;
                if primary_pressed {
                    if let Some(bone) = bones.get(sel_j) {
                        let current_pose = current_joint_pose(&state.scene, target, sel_j)
                            .unwrap_or(Transform::IDENTITY);
                        let ray = viewport_pos_to_ray(camera, viewport_rect, ptr);
                        let start_t = ray_axis_closest_t(ray, bone.world_pos, axis_dir).unwrap_or(0.0);
                        anim_state.target_entity = Some(target);
                        anim_state.active_drag = Some(ActiveBoneDrag {
                            entity: target,
                            joint_index: sel_j,
                            axis: axis_idx,
                            is_rotate,
                            axis_dir,
                            origin_world: bone.world_pos,
                            parent_world: bone.parent_world_mat,
                            start_local_pose: current_pose,
                            start_t,
                            start_pointer: ptr,
                        });
                    }
                }
            }
        }
    }

    // 3. Joint sphere selection on clean click (if didn't hit axis handle)
    if anim_state.active_drag.is_none() && !res.consumed_pointer {
        if let Some(click) = pointer_clicked_pos {
            let mut best_joint: Option<usize> = None;
            let mut best_dist = 13.0_f32;
            for (i, pos_opt) in projected.iter().enumerate() {
                if let Some(p) = pos_opt {
                    let d = p.distance(click);
                    if d < best_dist {
                        best_dist = d;
                        best_joint = Some(i);
                    }
                }
            }
            if let Some(j) = best_joint {
                anim_state.target_entity = Some(target);
                anim_state.selected_joint = Some(j);
                res.hit_joint = true;
                res.consumed_pointer = true;
            }
        }
    }

    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Middle,
        Id::unique("skeleton_overlay_painter"),
    ));
    let clipped = painter.with_clip_rect(viewport_rect);

    // Draw bones (parent -> child), Unity-style tapered diamonds + center line
    for (i, bone) in bones.iter().enumerate() {
        let Some(p_child) = projected[i] else {
            continue;
        };
        if let Some(parent_idx) = bone.parent {
            if let Some(p_parent) = projected.get(parent_idx).and_then(|x| *x) {
                let is_sel = anim_state.selected_joint == Some(i)
                    || anim_state.selected_joint == Some(parent_idx);
                let bone_dir = p_child - p_parent;
                let bone_len = bone_dir.length();
                if anim_state.show_bone_shapes && bone_len > 8.0 {
                    let fwd = bone_dir / bone_len;
                    let perp = Vec2::new(-fwd.y, fwd.x);
                    let half_w = (bone_len * 0.12).clamp(3.0, 9.0);
                    let mid = p_parent + fwd * (bone_len * 0.24);
                    let poly = vec![
                        p_parent,
                        mid + perp * half_w,
                        p_child,
                        mid - perp * half_w,
                    ];
                    let fill = if is_sel {
                        Color32::from_rgba_unmultiplied(255, 200, 75, 110)
                    } else {
                        Color32::from_rgba_unmultiplied(85, 215, 255, 70)
                    };
                    let outline = if is_sel {
                        Stroke::new(1.8, Color32::from_rgb(255, 215, 95))
                    } else {
                        Stroke::new(1.2, Color32::from_rgba_unmultiplied(110, 225, 255, 210))
                    };
                    clipped.add(egui::Shape::convex_polygon(poly, fill, outline));
                } else {
                    let stroke = if is_sel {
                        Stroke::new(2.4, Color32::from_rgb(255, 210, 95))
                    } else {
                        Stroke::new(1.6, Color32::from_rgba_unmultiplied(110, 225, 255, 200))
                    };
                    clipped.line_segment([p_parent, p_child], stroke);
                }
            }
        }
    }

    // Draw joints & interactive 3D gizmo axes
    let active_axis = anim_state
        .active_drag
        .as_ref()
        .map(|d| d.axis)
        .or(anim_state.hovered_axis);

    for (i, bone) in bones.iter().enumerate() {
        let Some(p) = projected[i] else {
            continue;
        };
        let is_sel = anim_state.selected_joint == Some(i);
        let fill = if is_sel {
            Color32::from_rgb(255, 210, 70)
        } else if bone.has_channel {
            Color32::from_rgb(85, 225, 255)
        } else {
            Color32::from_rgb(235, 240, 248)
        };
        let radius = if is_sel { 5.5 } else { 3.5 };
        clipped.circle_filled(p, radius, fill);
        clipped.circle_stroke(p, radius, Stroke::new(1.0, Color32::from_rgb(15, 20, 28)));

        if is_sel {
            if let Some(handles) = sel_handles.as_ref() {
                let origin_p = handles.origin;
                let end_pts = &handles.axes;
                let axis_names = ["X", "Y", "Z"];
                for (k, ep_opt) in end_pts.iter().enumerate() {
                    let Some((end_p, _)) = ep_opt else {
                        continue;
                    };
                    let hot = active_axis == Some(k);
                    let col = if hot {
                        Color32::from_rgb(255, 232, 95)
                    } else {
                        axis_colors[k]
                    };
                    clipped.line_segment([origin_p, *end_p], Stroke::new(if hot { 3.6 } else { 2.4 }, col));
                    if is_rotate {
                        clipped.circle_stroke(*end_p, if hot { 6.0 } else { 4.5 }, Stroke::new(2.0, col));
                    } else {
                        clipped.circle_filled(*end_p, if hot { 5.5 } else { 4.0 }, col);
                    }
                    clipped.text(
                        Pos2::new(end_p.x + 5.0, end_p.y - 4.0),
                        Align2::LEFT_BOTTOM,
                        axis_names[k],
                        FontId::proportional(10.0),
                        col,
                    );
                }
            }
        }

        if anim_state.show_joint_labels || is_sel {
            clipped.text(
                Pos2::new(p.x + 7.0, p.y - 6.0),
                Align2::LEFT_BOTTOM,
                &bone.name,
                FontId::proportional(10.5),
                if is_sel {
                    Color32::from_rgb(255, 225, 120)
                } else {
                    Color32::from_rgb(210, 230, 245)
                },
            );
        }
    }

    res
}

fn current_joint_pose(scene: &SceneGraph, entity: EntityId, joint_index: usize) -> Option<Transform> {
    let anim = scene.get(entity)?.animator.as_ref()?;
    let skeleton = scene.get_skeleton(anim.skeleton_id)?;
    let clip = anim
        .clip_ids
        .get(anim.current_clip)
        .and_then(|&cid| scene.get_clip(cid));
    match clip {
        Some(c) => evaluate_clip(c, skeleton, anim.time).get(joint_index).copied(),
        None => skeleton.joints.get(joint_index).map(|j| j.rest_local),
    }
}
