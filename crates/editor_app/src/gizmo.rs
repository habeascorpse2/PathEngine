//! Interactive 3D Viewport Transform Gizmos (Translate, Rotate, Scale) in World or Local space.

use egui::{
    Align2, Area, Color32, CornerRadius, FontId, Frame, Id, Key, Margin, PointerButton as EguiMouse,
    Pos2, Rect, RichText, Stroke, Vec2,
};
use engine_core::{CameraState, EntityId, Ray};
use glam::{Mat4, Quat, Vec3, Vec4};

use crate::engine_state::EngineState;

const AXIS_X_COL: Color32 = Color32::from_rgb(242, 84, 91);
const AXIS_Y_COL: Color32 = Color32::from_rgb(76, 224, 122);
const AXIS_Z_COL: Color32 = Color32::from_rgb(76, 168, 255);
const UNIFORM_COL: Color32 = Color32::from_rgb(245, 248, 255);
const HOVER_COL: Color32 = Color32::from_rgb(255, 225, 90);

/// Active 3D manipulation tool in the Scene Viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GizmoMode {
    Select,
    #[default]
    Translate,
    Rotate,
    Scale,
}

impl GizmoMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Select => "Q Selecionar",
            Self::Translate => "W Mover",
            Self::Rotate => "E Rotacionar",
            Self::Scale => "R Escalar",
        }
    }
}

/// Reference coordinate space for the active transform gizmo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GizmoSpace {
    #[default]
    World,
    Local,
}

impl GizmoSpace {
    pub fn label(&self) -> &'static str {
        match self {
            Self::World => "Global",
            Self::Local => "Local",
        }
    }
}

/// Sub-handle of a 3D transform gizmo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoHandle {
    AxisX,
    AxisY,
    AxisZ,
    PlaneXY,
    PlaneXZ,
    PlaneYZ,
    Uniform,
}

#[derive(Debug, Clone)]
struct ActiveGizmoDrag {
    entity: EntityId,
    handle: GizmoHandle,
    mode: GizmoMode,
    space: GizmoSpace,
    origin_world: Vec3,
    axes: [Vec3; 3],
    parent_world: Mat4,
    start_pos_local: Vec3,
    start_rot_local: Quat,
    start_scale_local: Vec3,
    start_world_rot: Quat,
    start_hit_t: f32,
    start_plane_hit: Vec3,
    start_pointer: Pos2,
    accum_angle_rad: f32,
    last_scale_factor: Vec3,
}

/// Persistent viewport gizmo configuration and active drag state.
#[derive(Debug, Clone)]
pub struct GizmoState {
    pub mode: GizmoMode,
    pub space: GizmoSpace,
    pub snap_enabled: bool,
    pub snap_translate: f32,
    pub snap_rotate_deg: f32,
    pub snap_scale: f32,
    pub hovered_handle: Option<GizmoHandle>,
    active_drag: Option<ActiveGizmoDrag>,
}

impl Default for GizmoState {
    fn default() -> Self {
        Self {
            mode: GizmoMode::Translate,
            space: GizmoSpace::World,
            snap_enabled: false,
            snap_translate: 0.25,
            snap_rotate_deg: 15.0,
            snap_scale: 0.1,
            hovered_handle: None,
            active_drag: None,
        }
    }
}

impl GizmoState {
    pub fn is_dragging(&self) -> bool {
        self.active_drag.is_some()
    }
}

/// Per-frame output from gizmo drawing and pointer handling.
#[derive(Debug, Clone, Copy, Default)]
pub struct GizmoInteraction {
    pub consumed_pointer: bool,
    pub transformed: bool,
}

/// Converts a viewport screen position inside `rect` to a world-space [`Ray`].
pub fn viewport_pos_to_ray(camera: &CameraState, rect: Rect, pos: Pos2) -> Ray {
    let ndc_x = ((pos.x - rect.min.x) / rect.width().max(1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((pos.y - rect.min.y) / rect.height().max(1.0)) * 2.0;
    camera.screen_ray(ndc_x, ndc_y)
}

/// Projects a world-space point into viewport screen coordinates.
pub fn project_world_point(world_pos: Vec3, view_proj: Mat4, rect: Rect) -> Option<Pos2> {
    let clip = view_proj * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < -0.1 || ndc.z > 1.25 {
        return None;
    }
    let sx = rect.min.x + (ndc.x * 0.5 + 0.5) * rect.width();
    let sy = rect.min.y + (0.5 - ndc.y * 0.5) * rect.height();
    Some(Pos2::new(sx, sy))
}

/// Computes parameter `t` along line `origin + t * axis_dir` closest to `ray`.
pub fn ray_axis_closest_t(ray: Ray, origin: Vec3, axis_dir: Vec3) -> Option<f32> {
    let d1 = ray.dir.normalize_or(Vec3::NEG_Z);
    let d2 = axis_dir.normalize_or(Vec3::X);
    let r = ray.origin - origin;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let b = d1.dot(d2);
    let c = d1.dot(r);
    let f = d2.dot(r);
    let denom = a * e - b * b;
    if denom.abs() < 1e-5 {
        return None;
    }
    Some((a * f - b * c) / denom)
}

/// Intersects `ray` with plane `(plane_origin, plane_normal)` (front or back side).
pub fn ray_plane_intersection(ray: Ray, plane_origin: Vec3, plane_normal: Vec3) -> Option<Vec3> {
    let n = plane_normal.normalize_or(Vec3::Y);
    let denom = ray.dir.dot(n);
    if denom.abs() < 1e-4 {
        return None;
    }
    let t = (plane_origin - ray.origin).dot(n) / denom;
    if t < 0.0 || !t.is_finite() {
        return None;
    }
    Some(ray.origin + ray.dir * t)
}

/// Converts a world-space translation delta into a node's parent-local translation delta.
pub fn world_delta_to_parent_local(parent_world: Mat4, world_delta: Vec3) -> Vec3 {
    parent_world.inverse().transform_vector3(world_delta)
}

fn snap_val(v: f32, step: f32, enabled: bool) -> f32 {
    if !enabled || step <= 1e-5 {
        v
    } else {
        (v / step).round() * step
    }
}

fn point_to_segment_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_sq();
    if len2 < 1e-4 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn point_in_quad(p: Pos2, quad: &[Pos2; 4]) -> bool {
    let mut sign = 0.0f32;
    for i in 0..4 {
        let a = quad[i];
        let b = quad[(i + 1) % 4];
        let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        if cross.abs() > 1e-3 {
            if sign == 0.0 {
                sign = cross.signum();
            } else if cross.signum() != sign {
                return false;
            }
        }
    }
    sign != 0.0
}

fn gizmo_axes_for_entity(state: &EngineState, entity: EntityId, space: GizmoSpace) -> [Vec3; 3] {
    if space == GizmoSpace::World {
        return [Vec3::X, Vec3::Y, Vec3::Z];
    }
    if let Some(node) = state.scene.get(entity) {
        let wm = node.world_matrix;
        let x = wm.x_axis.truncate().normalize_or(Vec3::X);
        let y = wm.y_axis.truncate().normalize_or(Vec3::Y);
        let z = wm.z_axis.truncate().normalize_or(Vec3::Z);
        [x, y, z]
    } else {
        [Vec3::X, Vec3::Y, Vec3::Z]
    }
}

fn handle_color(base: Color32, hovered: Option<GizmoHandle>, active: Option<GizmoHandle>, h: GizmoHandle) -> Color32 {
    if active == Some(h) || hovered == Some(h) {
        HOVER_COL
    } else {
        base
    }
}

/// Processes Scene View keyboard shortcuts (`Q`, `W`, `E`, `R`, `X`, `F`, `Delete`, `Ctrl+D`).
pub fn handle_gizmo_shortcuts(
    ctx: &egui::Context,
    state: &mut EngineState,
    gizmo: &mut GizmoState,
    viewport_hovered: bool,
) {
    if state.play_mode || ctx.egui_wants_keyboard_input() {
        return;
    }
    // Avoid stealing WASD/EQ while user is flying with RMB held.
    let rmb_down = ctx.input(|i| i.pointer.secondary_down() || i.pointer.middle_down());
    if rmb_down {
        return;
    }

    ctx.input(|i| {
        if i.key_pressed(Key::Q) {
            gizmo.mode = GizmoMode::Select;
        } else if i.key_pressed(Key::W) {
            gizmo.mode = GizmoMode::Translate;
        } else if i.key_pressed(Key::E) {
            gizmo.mode = GizmoMode::Rotate;
        } else if i.key_pressed(Key::R) && !i.modifiers.ctrl {
            gizmo.mode = GizmoMode::Scale;
        } else if i.key_pressed(Key::X) {
            gizmo.space = match gizmo.space {
                GizmoSpace::World => GizmoSpace::Local,
                GizmoSpace::Local => GizmoSpace::World,
            };
        } else if i.key_pressed(Key::F) {
            if let Some(sel) = state.selected_entity {
                state.focus_camera_on_entity(sel);
            }
        } else if viewport_hovered && i.modifiers.ctrl && i.key_pressed(Key::D) {
            if let Some(sel) = state.selected_entity {
                if let Some(dup) = state.scene.duplicate_subtree(sel) {
                    state.scene.propagate_transforms();
                    state.scene.sync_prev_transforms();
                    state.physics.sync_from_scene(&state.scene);
                    state.scene_needs_full_rebuild = true;
                    state.select_entity(Some(dup));
                }
            }
        } else if viewport_hovered && i.key_pressed(Key::Delete) {
            if let Some(sel) = state.selected_entity {
                state.scene.delete_node_recursive(sel);
                state.scene.propagate_transforms();
                state.physics.sync_from_scene(&state.scene);
                state.scene_needs_full_rebuild = true;
                state.select_entity(None);
            }
        }
    });
}

/// Renders the floating Scene View Gizmo Toolbar in the top-left corner of `viewport_rect`.
pub fn draw_gizmo_toolbar(
    ctx: &egui::Context,
    viewport_rect: Rect,
    gizmo: &mut GizmoState,
    state: &mut EngineState,
) {
    Area::new(Id::unique("scene_gizmo_toolbar"))
        .fixed_pos(Pos2::new(viewport_rect.min.x + 12.0, viewport_rect.min.y + 10.0))
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(16, 20, 28, 210))
                .corner_radius(CornerRadius::same(6))
                .stroke(Stroke::new(1.0, Color32::from_rgb(52, 68, 92)))
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for mode in [
                            GizmoMode::Select,
                            GizmoMode::Translate,
                            GizmoMode::Rotate,
                            GizmoMode::Scale,
                        ] {
                            let active = gizmo.mode == mode;
                            let txt = if active {
                                RichText::new(mode.label())
                                    .strong()
                                    .size(11.5)
                                    .color(Color32::from_rgb(110, 225, 255))
                            } else {
                                RichText::new(mode.label()).size(11.5)
                            };
                            if ui.selectable_label(active, txt).clicked() {
                                gizmo.mode = mode;
                            }
                        }

                        ui.separator();
                        if ui
                            .button(RichText::new(gizmo.space.label()).size(11.5))
                            .on_hover_text("Alternar espaço Global / Local (X)")
                            .clicked()
                        {
                            gizmo.space = match gizmo.space {
                                GizmoSpace::World => GizmoSpace::Local,
                                GizmoSpace::Local => GizmoSpace::World,
                            };
                        }

                        ui.toggle_value(
                            &mut gizmo.snap_enabled,
                            RichText::new("Snap").size(11.5),
                        )
                        .on_hover_text("Alinhamento em grade (ou segure Ctrl ao arrastar)");

                        if state.selected_entity.is_some()
                            && ui
                                .button(RichText::new("F Focar").size(11.5))
                                .on_hover_text("Centralizar câmera no objeto selecionado (F)")
                                .clicked()
                        {
                            if let Some(sel) = state.selected_entity {
                                state.focus_camera_on_entity(sel);
                            }
                        }
                    });
                });
        });
}

/// Draws and interacts with the 3D transform gizmo over `viewport_rect` for `state.selected_entity`.
pub fn draw_transform_gizmo(
    ctx: &egui::Context,
    viewport_rect: Rect,
    camera: &CameraState,
    state: &mut EngineState,
    gizmo: &mut GizmoState,
    viewport_hovered: bool,
) -> GizmoInteraction {
    let mut result = GizmoInteraction::default();

    let Some(entity) = state.selected_entity else {
        gizmo.active_drag = None;
        gizmo.hovered_handle = None;
        return result;
    };
    if gizmo.mode == GizmoMode::Select || viewport_rect.width() < 20.0 {
        gizmo.active_drag = None;
        gizmo.hovered_handle = None;
        return result;
    }
    let Some(node_snapshot) = state.scene.get(entity).cloned() else {
        gizmo.active_drag = None;
        return result;
    };

    let origin = node_snapshot.world_matrix.w_axis.truncate();
    let dist = (origin - camera.position).length().max(0.4);
    let world_scale = dist * (camera.fov_y_rad * 0.5).tan() * 0.24;
    let vp = camera.view_proj_matrix();
    let Some(p_origin) = project_world_point(origin, vp, viewport_rect) else {
        gizmo.active_drag = None;
        return result;
    };

    let axes = gizmo_axes_for_entity(state, entity, gizmo.space);
    let parent_world = node_snapshot
        .parent
        .and_then(|pid| state.scene.get(pid))
        .map(|p| p.world_matrix)
        .unwrap_or(Mat4::IDENTITY);

    let (pointer_pos, lmb_down, lmb_pressed, lmb_released, ctrl_down) = ctx.input(|i| {
        (
            i.pointer.interact_pos().or_else(|| i.pointer.hover_pos()),
            i.pointer.button_down(EguiMouse::Primary),
            i.pointer.button_pressed(EguiMouse::Primary),
            i.pointer.button_released(EguiMouse::Primary),
            i.modifiers.ctrl,
        )
    });
    let alt_down = ctx.input(|i| i.modifiers.alt);
    let snap = gizmo.snap_enabled || ctrl_down;

    // 1. Hit test handles when not actively dragging
    let mut hovered: Option<GizmoHandle> = None;
    if gizmo.active_drag.is_none() && viewport_hovered && !alt_down {
        if let Some(ptr) = pointer_pos {
            hovered = hit_test_gizmo(
                gizmo.mode,
                origin,
                p_origin,
                axes,
                world_scale,
                vp,
                viewport_rect,
                ptr,
            );
        }
    }
    gizmo.hovered_handle = hovered;

    // 2. Start drag on LMB press over a handle
    if gizmo.active_drag.is_none() && lmb_pressed && !alt_down {
        if let (Some(handle), Some(ptr)) = (hovered, pointer_pos) {
            let ray = viewport_pos_to_ray(camera, viewport_rect, ptr);
            let axis_dir = match handle {
                GizmoHandle::AxisX => axes[0],
                GizmoHandle::AxisY => axes[1],
                GizmoHandle::AxisZ => axes[2],
                _ => axes[0],
            };
            let plane_normal = match handle {
                GizmoHandle::PlaneXY => axes[2],
                GizmoHandle::PlaneXZ => axes[1],
                GizmoHandle::PlaneYZ => axes[0],
                _ => axis_dir,
            };
            let (_, start_world_rot, _) = node_snapshot.world_matrix.to_scale_rotation_translation();
            gizmo.active_drag = Some(ActiveGizmoDrag {
                entity,
                handle,
                mode: gizmo.mode,
                space: gizmo.space,
                origin_world: origin,
                axes,
                parent_world,
                start_pos_local: node_snapshot.local_transform.position,
                start_rot_local: node_snapshot.local_transform.rotation,
                start_scale_local: node_snapshot.local_transform.scale,
                start_world_rot,
                start_hit_t: ray_axis_closest_t(ray, origin, axis_dir).unwrap_or(0.0),
                start_plane_hit: ray_plane_intersection(ray, origin, plane_normal).unwrap_or(origin),
                start_pointer: ptr,
                accum_angle_rad: 0.0,
                last_scale_factor: Vec3::ONE,
            });
            result.consumed_pointer = true;
        }
    }

    // 3. Process active drag
    if lmb_released {
        gizmo.active_drag = None;
    }
    if let Some(drag) = gizmo.active_drag.as_mut() {
        if drag.entity == entity && lmb_down {
            result.consumed_pointer = true;
            if let Some(ptr) = pointer_pos {
                let ray = viewport_pos_to_ray(camera, viewport_rect, ptr);
                match drag.mode {
                    GizmoMode::Translate => {
                        let world_delta = match drag.handle {
                            GizmoHandle::AxisX | GizmoHandle::AxisY | GizmoHandle::AxisZ => {
                                let dir = match drag.handle {
                                    GizmoHandle::AxisX => drag.axes[0],
                                    GizmoHandle::AxisY => drag.axes[1],
                                    _ => drag.axes[2],
                                };
                                if let Some(t) = ray_axis_closest_t(ray, drag.origin_world, dir) {
                                    let delta = snap_val(t - drag.start_hit_t, gizmo.snap_translate, snap);
                                    dir * delta
                                } else {
                                    Vec3::ZERO
                                }
                            }
                            GizmoHandle::PlaneXY | GizmoHandle::PlaneXZ | GizmoHandle::PlaneYZ => {
                                let normal = match drag.handle {
                                    GizmoHandle::PlaneXY => drag.axes[2],
                                    GizmoHandle::PlaneXZ => drag.axes[1],
                                    _ => drag.axes[0],
                                };
                                if let Some(hit) = ray_plane_intersection(ray, drag.origin_world, normal) {
                                    let raw = hit - drag.start_plane_hit;
                                    if snap {
                                        Vec3::new(
                                            snap_val(raw.x, gizmo.snap_translate, true),
                                            snap_val(raw.y, gizmo.snap_translate, true),
                                            snap_val(raw.z, gizmo.snap_translate, true),
                                        )
                                    } else {
                                        raw
                                    }
                                } else {
                                    Vec3::ZERO
                                }
                            }
                            GizmoHandle::Uniform => Vec3::ZERO,
                        };
                        let local_delta = world_delta_to_parent_local(drag.parent_world, world_delta);
                        if let Some(n) = state.scene.get_mut(entity) {
                            n.local_transform.position = drag.start_pos_local + local_delta;
                        }
                        result.transformed = true;
                    }
                    GizmoMode::Rotate => {
                        let axis = match drag.handle {
                            GizmoHandle::AxisX => drag.axes[0],
                            GizmoHandle::AxisY => drag.axes[1],
                            _ => drag.axes[2],
                        };
                        let angle = if let Some(curr_hit) =
                            ray_plane_intersection(ray, drag.origin_world, axis)
                        {
                            let v0 = (drag.start_plane_hit - drag.origin_world).normalize_or(Vec3::X);
                            let v1 = (curr_hit - drag.origin_world).normalize_or(v0);
                            let cos_a = v0.dot(v1).clamp(-1.0, 1.0);
                            let sin_a = v0.cross(v1).dot(axis);
                            sin_a.atan2(cos_a)
                        } else {
                            ((ptr.x - drag.start_pointer.x) * 0.012).clamp(-std::f32::consts::PI, std::f32::consts::PI)
                        };
                        let snapped_rad = snap_val(
                            angle.to_degrees(),
                            gizmo.snap_rotate_deg,
                            snap,
                        )
                        .to_radians();
                        drag.accum_angle_rad = snapped_rad;

                        let new_local_rot = if drag.space == GizmoSpace::Local {
                            let local_axis = match drag.handle {
                                GizmoHandle::AxisX => Vec3::X,
                                GizmoHandle::AxisY => Vec3::Y,
                                _ => Vec3::Z,
                            };
                            (drag.start_rot_local * Quat::from_axis_angle(local_axis, snapped_rad))
                                .normalize()
                        } else {
                            let (_, parent_rot, _) = drag.parent_world.to_scale_rotation_translation();
                            let world_delta_q = Quat::from_axis_angle(axis, snapped_rad);
                            let target_world_rot = (world_delta_q * drag.start_world_rot).normalize();
                            (parent_rot.inverse() * target_world_rot).normalize()
                        };
                        if let Some(n) = state.scene.get_mut(entity) {
                            n.local_transform.rotation = new_local_rot;
                        }
                        result.transformed = true;
                    }
                    GizmoMode::Scale => {
                        let mut factor = Vec3::ONE;
                        match drag.handle {
                            GizmoHandle::AxisX | GizmoHandle::AxisY | GizmoHandle::AxisZ => {
                                let dir = match drag.handle {
                                    GizmoHandle::AxisX => drag.axes[0],
                                    GizmoHandle::AxisY => drag.axes[1],
                                    _ => drag.axes[2],
                                };
                                let delta = ray_axis_closest_t(ray, drag.origin_world, dir)
                                    .map(|t| (t - drag.start_hit_t) / world_scale.max(0.2))
                                    .unwrap_or(0.0);
                                let f = snap_val((1.0 + delta).max(0.05), gizmo.snap_scale, snap).max(0.05);
                                match drag.handle {
                                    GizmoHandle::AxisX => factor.x = f,
                                    GizmoHandle::AxisY => factor.y = f,
                                    _ => factor.z = f,
                                }
                            }
                            GizmoHandle::Uniform => {
                                let d = (ptr.x - drag.start_pointer.x) * 0.008;
                                let f = snap_val((1.0 + d).max(0.05), gizmo.snap_scale, snap).max(0.05);
                                factor = Vec3::splat(f);
                            }
                            _ => {}
                        }
                        drag.last_scale_factor = factor;
                        if let Some(n) = state.scene.get_mut(entity) {
                            n.local_transform.scale =
                                (drag.start_scale_local * factor).max(Vec3::splat(0.02));
                        }
                        result.transformed = true;
                    }
                    GizmoMode::Select => {}
                }
            }
        }
    }

    if result.transformed {
        state.scene.propagate_transforms();
        state.physics.sync_from_scene(&state.scene);
        state.scene_needs_full_rebuild = true;
    }

    // 4. Paint the 3D gizmo into the viewport
    let active_h = gizmo.active_drag.as_ref().map(|d| d.handle);
    let painter = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            Id::unique("viewport_transform_gizmo"),
        ))
        .with_clip_rect(viewport_rect);

    match gizmo.mode {
        GizmoMode::Translate => draw_translate_handles(
            &painter,
            viewport_rect,
            vp,
            origin,
            p_origin,
            axes,
            world_scale,
            hovered,
            active_h,
        ),
        GizmoMode::Rotate => draw_rotate_handles(
            &painter,
            viewport_rect,
            vp,
            camera.position,
            origin,
            p_origin,
            axes,
            world_scale,
            hovered,
            active_h,
            gizmo.active_drag.as_ref().map(|d| d.accum_angle_rad),
        ),
        GizmoMode::Scale => draw_scale_handles(
            &painter,
            viewport_rect,
            vp,
            origin,
            p_origin,
            axes,
            world_scale,
            hovered,
            active_h,
            gizmo.active_drag.as_ref().map(|d| d.last_scale_factor),
        ),
        GizmoMode::Select => {}
    }

    result
}

#[allow(clippy::too_many_arguments)]
fn hit_test_gizmo(
    mode: GizmoMode,
    origin: Vec3,
    p_origin: Pos2,
    axes: [Vec3; 3],
    world_scale: f32,
    vp: Mat4,
    rect: Rect,
    ptr: Pos2,
) -> Option<GizmoHandle> {
    let mut best: Option<(f32, GizmoHandle)> = None;
    let mut consider = |dist: f32, handle: GizmoHandle| {
        if best.is_none_or(|(bd, _)| dist < bd) {
            best = Some((dist, handle));
        }
    };

    match mode {
        GizmoMode::Translate => {
            let p_off0 = world_scale * 0.28;
            let p_off1 = world_scale * 0.52;
            let planes = [
                (axes[0], axes[1], GizmoHandle::PlaneXY),
                (axes[0], axes[2], GizmoHandle::PlaneXZ),
                (axes[1], axes[2], GizmoHandle::PlaneYZ),
            ];
            for (u, v, handle) in planes {
                let q = [
                    project_world_point(origin + u * p_off0 + v * p_off0, vp, rect),
                    project_world_point(origin + u * p_off1 + v * p_off0, vp, rect),
                    project_world_point(origin + u * p_off1 + v * p_off1, vp, rect),
                    project_world_point(origin + u * p_off0 + v * p_off1, vp, rect),
                ];
                if let [Some(q0), Some(q1), Some(q2), Some(q3)] = q {
                    if point_in_quad(ptr, &[q0, q1, q2, q3]) {
                        return Some(handle);
                    }
                }
            }
            for (axis, handle) in [
                (axes[0], GizmoHandle::AxisX),
                (axes[1], GizmoHandle::AxisY),
                (axes[2], GizmoHandle::AxisZ),
            ] {
                if let Some(p_end) = project_world_point(origin + axis * world_scale, vp, rect) {
                    let d = point_to_segment_dist(ptr, p_origin, p_end);
                    if d < 12.0 {
                        consider(d, handle);
                    }
                }
            }
        }
        GizmoMode::Scale => {
            if ptr.distance(p_origin) < 12.0 {
                return Some(GizmoHandle::Uniform);
            }
            for (axis, handle) in [
                (axes[0], GizmoHandle::AxisX),
                (axes[1], GizmoHandle::AxisY),
                (axes[2], GizmoHandle::AxisZ),
            ] {
                if let Some(p_end) = project_world_point(origin + axis * world_scale, vp, rect) {
                    let d = point_to_segment_dist(ptr, p_origin, p_end);
                    if d < 12.0 {
                        consider(d, handle);
                    }
                }
            }
        }
        GizmoMode::Rotate => {
            let r = world_scale * 0.92;
            let rings = [
                (axes[1], axes[2], GizmoHandle::AxisX),
                (axes[0], axes[2], GizmoHandle::AxisY),
                (axes[0], axes[1], GizmoHandle::AxisZ),
            ];
            let segs = 48usize;
            for (u, v, handle) in rings {
                for s in 0..segs {
                    let a0 = (s as f32 / segs as f32) * std::f32::consts::TAU;
                    let a1 = ((s + 1) as f32 / segs as f32) * std::f32::consts::TAU;
                    let w0 = origin + (u * a0.cos() + v * a0.sin()) * r;
                    let w1 = origin + (u * a1.cos() + v * a1.sin()) * r;
                    if let (Some(p0), Some(p1)) = (
                        project_world_point(w0, vp, rect),
                        project_world_point(w1, vp, rect),
                    ) {
                        let d = point_to_segment_dist(ptr, p0, p1);
                        if d < 10.0 {
                            consider(d, handle);
                        }
                    }
                }
            }
        }
        GizmoMode::Select => {}
    }

    best.map(|(_, h)| h)
}

#[allow(clippy::too_many_arguments)]
fn draw_translate_handles(
    painter: &egui::Painter,
    rect: Rect,
    vp: Mat4,
    origin: Vec3,
    p_origin: Pos2,
    axes: [Vec3; 3],
    world_scale: f32,
    hovered: Option<GizmoHandle>,
    active: Option<GizmoHandle>,
) {
    let p_off0 = world_scale * 0.28;
    let p_off1 = world_scale * 0.52;
    let planes = [
        (axes[0], axes[1], GizmoHandle::PlaneXY, AXIS_Z_COL),
        (axes[0], axes[2], GizmoHandle::PlaneXZ, AXIS_Y_COL),
        (axes[1], axes[2], GizmoHandle::PlaneYZ, AXIS_X_COL),
    ];
    for (u, v, handle, col) in planes {
        let q = [
            project_world_point(origin + u * p_off0 + v * p_off0, vp, rect),
            project_world_point(origin + u * p_off1 + v * p_off0, vp, rect),
            project_world_point(origin + u * p_off1 + v * p_off1, vp, rect),
            project_world_point(origin + u * p_off0 + v * p_off1, vp, rect),
        ];
        if let [Some(q0), Some(q1), Some(q2), Some(q3)] = q {
            let is_hl = hovered == Some(handle) || active == Some(handle);
            let fill = Color32::from_rgba_unmultiplied(
                col.r(),
                col.g(),
                col.b(),
                if is_hl { 145 } else { 55 },
            );
            painter.add(egui::Shape::convex_polygon(
                vec![q0, q1, q2, q3],
                fill,
                Stroke::new(if is_hl { 2.0 } else { 1.0 }, if is_hl { HOVER_COL } else { col }),
            ));
        }
    }

    for (axis, handle, base_col, lbl) in [
        (axes[0], GizmoHandle::AxisX, AXIS_X_COL, "X"),
        (axes[1], GizmoHandle::AxisY, AXIS_Y_COL, "Y"),
        (axes[2], GizmoHandle::AxisZ, AXIS_Z_COL, "Z"),
    ] {
        let Some(p_end) = project_world_point(origin + axis * world_scale, vp, rect) else {
            continue;
        };
        let col = handle_color(base_col, hovered, active, handle);
        let width = if hovered == Some(handle) || active == Some(handle) {
            3.6
        } else {
            2.6
        };
        painter.line_segment([p_origin, p_end], Stroke::new(width, col));

        let dir2 = p_end - p_origin;
        let len2 = dir2.length().max(1.0);
        let fwd = dir2 / len2;
        let perp = Vec2::new(-fwd.y, fwd.x);
        let tip = p_end + fwd * 8.0;
        let b1 = p_end - fwd * 5.0 + perp * 5.0;
        let b2 = p_end - fwd * 5.0 - perp * 5.0;
        painter.add(egui::Shape::convex_polygon(
            vec![tip, b1, b2],
            col,
            Stroke::NONE,
        ));
        painter.text(
            tip + fwd * 4.0,
            Align2::CENTER_CENTER,
            lbl,
            FontId::proportional(11.0),
            col,
        );
    }

    painter.circle_filled(p_origin, 4.5, UNIFORM_COL);
    painter.circle_stroke(p_origin, 4.5, Stroke::new(1.0, Color32::BLACK));
}

#[allow(clippy::too_many_arguments)]
fn draw_rotate_handles(
    painter: &egui::Painter,
    rect: Rect,
    vp: Mat4,
    cam_pos: Vec3,
    origin: Vec3,
    p_origin: Pos2,
    axes: [Vec3; 3],
    world_scale: f32,
    hovered: Option<GizmoHandle>,
    active: Option<GizmoHandle>,
    active_angle_rad: Option<f32>,
) {
    let r = world_scale * 0.92;
    let to_cam = (cam_pos - origin).normalize_or(Vec3::Z);
    let rings = [
        (axes[1], axes[2], GizmoHandle::AxisX, AXIS_X_COL, "X"),
        (axes[0], axes[2], GizmoHandle::AxisY, AXIS_Y_COL, "Y"),
        (axes[0], axes[1], GizmoHandle::AxisZ, AXIS_Z_COL, "Z"),
    ];
    let segs = 56usize;
    for (u, v, handle, base_col, _lbl) in rings {
        let is_hl = hovered == Some(handle) || active == Some(handle);
        let col = handle_color(base_col, hovered, active, handle);
        let stroke_w = if is_hl { 3.4 } else { 2.2 };
        for s in 0..segs {
            let a0 = (s as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((s + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let w0 = origin + (u * a0.cos() + v * a0.sin()) * r;
            let w1 = origin + (u * a1.cos() + v * a1.sin()) * r;
            let mid_dir = ((w0 + w1) * 0.5 - origin).normalize_or(to_cam);
            let front = mid_dir.dot(to_cam) > -0.15 || is_hl;
            let seg_col = if front {
                col
            } else {
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 75)
            };
            if let (Some(p0), Some(p1)) = (
                project_world_point(w0, vp, rect),
                project_world_point(w1, vp, rect),
            ) {
                painter.line_segment([p0, p1], Stroke::new(stroke_w, seg_col));
            }
        }
    }
    painter.circle_filled(p_origin, 4.0, UNIFORM_COL);

    if let Some(ang) = active_angle_rad {
        painter.text(
            p_origin + Vec2::new(14.0, -18.0),
            Align2::LEFT_CENTER,
            format!("{:+.1}°", ang.to_degrees()),
            FontId::monospace(12.0),
            HOVER_COL,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_scale_handles(
    painter: &egui::Painter,
    rect: Rect,
    vp: Mat4,
    origin: Vec3,
    p_origin: Pos2,
    axes: [Vec3; 3],
    world_scale: f32,
    hovered: Option<GizmoHandle>,
    active: Option<GizmoHandle>,
    active_scale: Option<Vec3>,
) {
    for (axis, handle, base_col, lbl) in [
        (axes[0], GizmoHandle::AxisX, AXIS_X_COL, "X"),
        (axes[1], GizmoHandle::AxisY, AXIS_Y_COL, "Y"),
        (axes[2], GizmoHandle::AxisZ, AXIS_Z_COL, "Z"),
    ] {
        let Some(p_end) = project_world_point(origin + axis * world_scale, vp, rect) else {
            continue;
        };
        let col = handle_color(base_col, hovered, active, handle);
        let width = if hovered == Some(handle) || active == Some(handle) {
            3.6
        } else {
            2.6
        };
        painter.line_segment([p_origin, p_end], Stroke::new(width, col));
        let box_rect = Rect::from_center_size(p_end, Vec2::splat(9.5));
        painter.rect_filled(box_rect, 1.5, col);
        painter.rect_stroke(
            box_rect,
            1.5,
            Stroke::new(1.0, Color32::BLACK),
            egui::StrokeKind::Outside,
        );
        painter.text(
            p_end + Vec2::new(9.0, -9.0),
            Align2::LEFT_CENTER,
            lbl,
            FontId::proportional(11.0),
            col,
        );
    }

    let center_col = handle_color(UNIFORM_COL, hovered, active, GizmoHandle::Uniform);
    let center_rect = Rect::from_center_size(p_origin, Vec2::splat(11.0));
    painter.rect_filled(center_rect, 2.0, center_col);
    painter.rect_stroke(
        center_rect,
        2.0,
        Stroke::new(1.0, Color32::BLACK),
        egui::StrokeKind::Outside,
    );

    if let Some(sc) = active_scale {
        painter.text(
            p_origin + Vec2::new(14.0, -18.0),
            Align2::LEFT_CENTER,
            format!("Escala ({:.2}, {:.2}, {:.2})", sc.x, sc.y, sc.z),
            FontId::monospace(11.5),
            HOVER_COL,
        );
    }
}

/// Draws non-interactable 3D helper badges (Cameras, Lights, Audio Emitters) and camera frustum
/// wireframes over the Editor viewport so users can see and click them via ray picking.
pub fn draw_scene_helper_overlays(
    ctx: &egui::Context,
    viewport_rect: Rect,
    cam: &CameraState,
    state: &EngineState,
) {
    let vp = cam.view_proj_matrix();
    let painter = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            Id::unique("scene_helper_overlays_layer"),
        ))
        .with_clip_rect(viewport_rect);

    let mut ids: Vec<EntityId> = state.scene.nodes().keys().copied().collect();
    ids.sort_unstable();

    for eid in ids {
        if !state.scene.is_effectively_enabled(eid) {
            continue;
        }
        let Some(node) = state.scene.get(eid) else {
            continue;
        };
        let is_sel = state.selected_entity == Some(eid);
        let pos = node.world_matrix.w_axis.truncate();

        if let Some(cc) = node.camera.as_ref() {
            let fwd = cc
                .look_target
                .map(Vec3::from)
                .map(|t| t - pos)
                .filter(|d| d.length_squared() > 1e-6)
                .map(|d| d.normalize())
                .unwrap_or_else(|| {
                    node.world_matrix
                        .transform_vector3(Vec3::NEG_Z)
                        .normalize_or(Vec3::NEG_Z)
                });
            let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
            let up = right.cross(fwd).normalize_or(Vec3::Y);
            let depth = if is_sel { 2.2_f32 } else { 1.35_f32 };
            let half_h = (cc.fov_y_deg.clamp(15.0, 120.0).to_radians() * 0.5).tan() * depth;
            let half_w = half_h * cam.aspect.max(0.5);
            let center_far = pos + fwd * depth;
            let corners = [
                center_far - right * half_w + up * half_h,
                center_far + right * half_w + up * half_h,
                center_far + right * half_w - up * half_h,
                center_far - right * half_w - up * half_h,
            ];
            let wire_col = if is_sel {
                Color32::from_rgb(255, 225, 95)
            } else if cc.is_main {
                Color32::from_rgba_unmultiplied(100, 225, 255, 210)
            } else {
                Color32::from_rgba_unmultiplied(150, 190, 220, 145)
            };
            let stroke = Stroke::new(if is_sel { 1.8 } else { 1.2 }, wire_col);
            let p0 = project_world_point(pos, vp, viewport_rect);
            let pc: [Option<Pos2>; 4] = [
                project_world_point(corners[0], vp, viewport_rect),
                project_world_point(corners[1], vp, viewport_rect),
                project_world_point(corners[2], vp, viewport_rect),
                project_world_point(corners[3], vp, viewport_rect),
            ];
            for i in 0..4 {
                if let (Some(a), Some(b)) = (p0, pc[i]) {
                    painter.line_segment([a, b], stroke);
                }
                if let (Some(a), Some(b)) = (pc[i], pc[(i + 1) % 4]) {
                    painter.line_segment([a, b], stroke);
                }
            }
            if let Some(sp) = p0 {
                draw_helper_badge(&painter, sp, "◉", "CAM", wire_col, is_sel);
            }
        } else if node.light.is_some() && node.mesh_renderer.is_none() {
            if let Some(sp) = project_world_point(pos, vp, viewport_rect) {
                let col = if is_sel {
                    Color32::from_rgb(255, 235, 110)
                } else {
                    Color32::from_rgba_unmultiplied(255, 200, 95, 215)
                };
                draw_helper_badge(&painter, sp, "☀", "LUZ", col, is_sel);
            }
        } else if node.audio.is_some() && node.mesh_renderer.is_none() {
            if let Some(sp) = project_world_point(pos, vp, viewport_rect) {
                let col = if is_sel {
                    Color32::from_rgb(160, 255, 145)
                } else {
                    Color32::from_rgba_unmultiplied(135, 225, 130, 210)
                };
                draw_helper_badge(&painter, sp, "♪", "SFX", col, is_sel);
            }
        }
    }
}

fn draw_helper_badge(
    painter: &egui::Painter,
    pos: Pos2,
    glyph: &str,
    _tag: &str,
    color: Color32,
    selected: bool,
) {
    let radius = if selected { 13.0 } else { 11.0 };
    painter.circle_filled(
        pos,
        radius,
        Color32::from_rgba_unmultiplied(18, 22, 30, if selected { 225 } else { 175 }),
    );
    painter.circle_stroke(pos, radius, Stroke::new(if selected { 2.0 } else { 1.2 }, color));
    painter.text(
        pos,
        Align2::CENTER_CENTER,
        glyph,
        FontId::proportional(if selected { 13.5 } else { 12.0 }),
        color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_axis_and_plane_math_and_parent_local_delta() {
        // Closest point on X axis passing through (0, 2, 0) for ray at x=3.5 gives t=3.5.
        let ray_x = Ray::new(Vec3::new(3.5, 2.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        let t = ray_axis_closest_t(ray_x, Vec3::new(0.0, 2.0, 0.0), Vec3::X).unwrap();
        assert!((t - 3.5).abs() < 1e-4, "expected t=3.5, got {t}");

        // Ray-plane intersection onto horizontal ground y=0.
        let down_ray = Ray::new(Vec3::new(2.0, 4.0, -1.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = ray_plane_intersection(down_ray, Vec3::ZERO, Vec3::Y).unwrap();
        assert!((hit - Vec3::new(2.0, 0.0, -1.0)).length() < 1e-4);

        // Parent rotated +90 deg around Y with scale 2 -> world +X maps to local (0, 0, +0.5).
        let parent_world = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::new(10.0, 0.0, 0.0),
        );
        let local_delta = world_delta_to_parent_local(parent_world, Vec3::X);
        assert!((local_delta - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-4);
    }
}
