//! Deferred script command queue and scene application helpers.

use engine_core::{DisneyMaterial, EntityId};
use glam::{Mat3, Quat, Vec3};
use scene::SceneGraph;

use crate::console::ConsoleLog;

/// Side-effect command emitted by a Rhai script during execution.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptCommand {
    SetPosition {
        entity: EntityId,
        pos: Vec3,
    },
    Translate {
        entity: EntityId,
        delta: Vec3,
    },
    RotateY {
        entity: EntityId,
        radians: f32,
    },
    SetRotationY {
        entity: EntityId,
        radians: f32,
    },
    SetScale {
        entity: EntityId,
        scale: Vec3,
    },
    SetLookAt {
        entity: EntityId,
        target: Vec3,
    },
    SetCameraFov {
        entity: EntityId,
        fov_deg: f32,
    },
    SetEnabled {
        entity: EntityId,
        enabled: bool,
    },
    SetEmission {
        entity: EntityId,
        color: [f32; 3],
        strength: f32,
    },
    SetBaseColor {
        entity: EntityId,
        color: [f32; 3],
    },
    SetRoughness {
        entity: EntityId,
        roughness: f32,
    },
    SetMetallic {
        entity: EntityId,
        metallic: f32,
    },
    SetChildColor {
        entity: EntityId,
        child_prefix: String,
        color: [f32; 3],
        roughness: Option<f32>,
    },
    SetChildEmission {
        entity: EntityId,
        child_prefix: String,
        color: [f32; 3],
        strength: f32,
    },
    MoveCharacter {
        entity: EntityId,
        vel_xz: Vec3,
        jump: bool,
        face_move: bool,
    },
    SetCharacterVerticalVel {
        entity: EntityId,
        vy: f32,
    },
    TeleportCharacter {
        entity: EntityId,
        pos: Vec3,
    },
    SpawnObject {
        spawner: EntityId,
        kind: String,
        pos: Vec3,
        vel: Vec3,
        color: [f32; 3],
        radius: f32,
        ttl: f32,
    },
    SetHudText {
        line1: String,
        line2: String,
    },
    SetBanner {
        title: String,
        subtitle: String,
    },
    ClearBanner,
    ReloadScene,
    ApplyImpulse {
        entity: EntityId,
        impulse: Vec3,
    },
    PlaySound {
        entity: EntityId,
        clip: String,
        volume: f32,
        spatial: bool,
    },
    Log {
        level: String,
        message: String,
    },
}

/// Requested character controller step emitted by a character script.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptCharacterMotion {
    pub entity: EntityId,
    pub vel_xz: Vec3,
    pub jump: bool,
    pub face_move: bool,
}

/// Dynamic entity spawn request emitted by a Rhai script (e.g. fireball, power-up pickup).
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptSpawnRequest {
    pub spawner: EntityId,
    pub kind: String,
    pub pos: Vec3,
    pub vel: Vec3,
    pub color: [f32; 3],
    pub radius: f32,
    pub ttl: f32,
}

/// Complete deferred side-effects produced by applying one tick of [`ScriptCommand`] items.
#[derive(Debug, Clone, Default)]
pub struct ScriptStepEffects {
    pub impulses: Vec<(EntityId, Vec3)>,
    pub sounds: Vec<(EntityId, String, f32, bool)>,
    pub char_motions: Vec<ScriptCharacterMotion>,
    pub force_vertical_vels: Vec<(EntityId, f32)>,
    pub teleports: Vec<(EntityId, Vec3)>,
    pub spawns: Vec<ScriptSpawnRequest>,
    pub hud_text: Option<(String, String)>,
    pub banner: Option<Option<(String, String)>>,
    pub reload_scene: bool,
    pub needs_full_rebuild: bool,
}

/// Legacy pending physics impulse `(entity, impulse)` and audio play request `(entity, clip, volume, spatial)`.
pub type AppliedSideEffects = (
    Vec<(EntityId, Vec3)>,
    Vec<(EntityId, String, f32, bool)>,
);

/// Applies scene-mutating [`ScriptCommand`] items to `scene` and `console`, returning
/// full [`ScriptStepEffects`] for physics, audio, spawning, and HUD systems.
pub fn apply_scene_commands(
    commands: &[ScriptCommand],
    scene: &mut SceneGraph,
    console: &mut ConsoleLog,
) -> ScriptStepEffects {
    let mut fx = ScriptStepEffects::default();

    for cmd in commands {
        match cmd {
            ScriptCommand::SetPosition { entity, pos } => {
                if let Some(node) = scene.get_mut(*entity) {
                    node.local_transform.position = *pos;
                }
            }
            ScriptCommand::Translate { entity, delta } => {
                if let Some(node) = scene.get_mut(*entity) {
                    node.local_transform.position += *delta;
                }
            }
            ScriptCommand::RotateY { entity, radians } => {
                if let Some(node) = scene.get_mut(*entity) {
                    node.local_transform.rotation =
                        (Quat::from_rotation_y(*radians) * node.local_transform.rotation)
                            .normalize();
                }
            }
            ScriptCommand::SetRotationY { entity, radians } => {
                if let Some(node) = scene.get_mut(*entity) {
                    node.local_transform.rotation = Quat::from_rotation_y(*radians);
                }
            }
            ScriptCommand::SetScale { entity, scale } => {
                if let Some(node) = scene.get_mut(*entity) {
                    node.local_transform.scale = *scale;
                }
            }
            ScriptCommand::SetLookAt { entity, target } => {
                if let Some(node) = scene.get_mut(*entity) {
                    let pos = node.local_transform.position;
                    let fwd = *target - pos;
                    if fwd.length_squared() > 1e-6 {
                        let fwd_n = fwd.normalize();
                        let up_ref = if fwd_n.y.abs() > 0.98 {
                            Vec3::Z
                        } else {
                            Vec3::Y
                        };
                        let x_axis = fwd_n.cross(up_ref).normalize_or(Vec3::X);
                        let y_axis = x_axis.cross(fwd_n).normalize_or(Vec3::Y);
                        let z_axis = -fwd_n;
                        node.local_transform.rotation =
                            Quat::from_mat3(&Mat3::from_cols(x_axis, y_axis, z_axis)).normalize();
                    }
                    if let Some(cam) = node.camera.as_mut() {
                        cam.look_target = Some(target.to_array());
                    }
                }
            }
            ScriptCommand::SetCameraFov { entity, fov_deg } => {
                if let Some(cam) = scene.get_mut(*entity).and_then(|n| n.camera.as_mut()) {
                    cam.fov_y_deg = fov_deg.clamp(15.0, 120.0);
                }
            }
            ScriptCommand::SetEnabled { entity, enabled } => {
                if let Some(node) = scene.get_mut(*entity) {
                    if node.enabled != *enabled {
                        node.enabled = *enabled;
                        fx.needs_full_rebuild = true;
                    }
                }
            }
            ScriptCommand::SetEmission {
                entity,
                color,
                strength,
            } => {
                if let Some(mat) = material_for_entity_mut(scene, *entity) {
                    let next_str = strength.max(0.0);
                    if mat.emission != *color || (mat.emission_strength - next_str).abs() > 1e-4 {
                        mat.emission = *color;
                        mat.emission_strength = next_str;
                        fx.needs_full_rebuild = true;
                    }
                }
            }
            ScriptCommand::SetBaseColor { entity, color } => {
                if let Some(mat) = material_for_entity_mut(scene, *entity) {
                    if color_differs(mat.base_color, *color) {
                        mat.base_color = *color;
                        fx.needs_full_rebuild = true;
                    }
                }
            }
            ScriptCommand::SetRoughness { entity, roughness } => {
                if let Some(mat) = material_for_entity_mut(scene, *entity) {
                    let next_r = roughness.clamp(0.0, 1.0);
                    if (mat.roughness - next_r).abs() > 1e-4 {
                        mat.roughness = next_r;
                        fx.needs_full_rebuild = true;
                    }
                }
            }
            ScriptCommand::SetMetallic { entity, metallic } => {
                if let Some(mat) = material_for_entity_mut(scene, *entity) {
                    let next_m = metallic.clamp(0.0, 1.0);
                    if (mat.metallic - next_m).abs() > 1e-4 {
                        mat.metallic = next_m;
                        fx.needs_full_rebuild = true;
                    }
                }
            }
            ScriptCommand::SetChildColor {
                entity,
                child_prefix,
                color,
                roughness,
            } => {
                let changed = update_child_materials(scene, *entity, child_prefix, |mat| {
                    let mut dirty = color_differs(mat.base_color, *color);
                    mat.base_color = *color;
                    if let Some(r) = roughness {
                        let r = r.clamp(0.0, 1.0);
                        if (mat.roughness - r).abs() > 1e-4 {
                            mat.roughness = r;
                            dirty = true;
                        }
                    }
                    dirty
                });
                if changed {
                    fx.needs_full_rebuild = true;
                }
            }
            ScriptCommand::SetChildEmission {
                entity,
                child_prefix,
                color,
                strength,
            } => {
                let next_str = strength.max(0.0);
                let changed = update_child_materials(scene, *entity, child_prefix, |mat| {
                    let dirty = color_differs(mat.emission, *color)
                        || (mat.emission_strength - next_str).abs() > 1e-4;
                    mat.emission = *color;
                    mat.emission_strength = next_str;
                    dirty
                });
                if changed {
                    fx.needs_full_rebuild = true;
                }
            }
            ScriptCommand::MoveCharacter {
                entity,
                vel_xz,
                jump,
                face_move,
            } => {
                fx.char_motions.push(ScriptCharacterMotion {
                    entity: *entity,
                    vel_xz: *vel_xz,
                    jump: *jump,
                    face_move: *face_move,
                });
            }
            ScriptCommand::SetCharacterVerticalVel { entity, vy } => {
                fx.force_vertical_vels.push((*entity, *vy));
            }
            ScriptCommand::TeleportCharacter { entity, pos } => {
                fx.teleports.push((*entity, *pos));
            }
            ScriptCommand::SpawnObject {
                spawner,
                kind,
                pos,
                vel,
                color,
                radius,
                ttl,
            } => {
                fx.spawns.push(ScriptSpawnRequest {
                    spawner: *spawner,
                    kind: kind.clone(),
                    pos: *pos,
                    vel: *vel,
                    color: *color,
                    radius: *radius,
                    ttl: *ttl,
                });
            }
            ScriptCommand::SetHudText { line1, line2 } => {
                fx.hud_text = Some((line1.clone(), line2.clone()));
            }
            ScriptCommand::SetBanner { title, subtitle } => {
                fx.banner = Some(Some((title.clone(), subtitle.clone())));
            }
            ScriptCommand::ClearBanner => {
                fx.banner = Some(None);
            }
            ScriptCommand::ReloadScene => {
                fx.reload_scene = true;
            }
            ScriptCommand::ApplyImpulse { entity, impulse } => {
                fx.impulses.push((*entity, *impulse));
            }
            ScriptCommand::PlaySound {
                entity,
                clip,
                volume,
                spatial,
            } => {
                fx.sounds.push((*entity, clip.clone(), *volume, *spatial));
            }
            ScriptCommand::Log { level, message } => {
                match level.to_ascii_lowercase().as_str() {
                    "warn" | "warning" => console.warn("Script", message.clone()),
                    "error" | "err" => console.error("Script", message.clone()),
                    _ => console.info("Script", message.clone()),
                }
            }
        }
    }

    fx
}

/// Applies scene-mutating [`ScriptCommand`] items to `scene` and `console`, returning
/// `(pending_impulses, pending_sounds)` for physics and audio systems.
pub fn apply_commands(
    commands: &[ScriptCommand],
    scene: &mut SceneGraph,
    console: &mut ConsoleLog,
) -> AppliedSideEffects {
    let fx = apply_scene_commands(commands, scene, console);
    (fx.impulses, fx.sounds)
}

fn color_differs(a: [f32; 3], b: [f32; 3]) -> bool {
    (a[0] - b[0]).abs() > 1e-4 || (a[1] - b[1]).abs() > 1e-4 || (a[2] - b[2]).abs() > 1e-4
}

fn material_for_entity_mut(
    scene: &mut SceneGraph,
    entity: EntityId,
) -> Option<&mut DisneyMaterial> {
    let mat_id = scene.get(entity)?.mesh_renderer?.material_id;
    scene.get_material_mut(mat_id)
}

fn update_child_materials(
    scene: &mut SceneGraph,
    root: EntityId,
    child_prefix: &str,
    mut edit: impl FnMut(&mut DisneyMaterial) -> bool,
) -> bool {
    let mut ids = vec![root];
    ids.extend(scene.descendants(root));
    let mut changed_any = false;
    for id in ids {
        let Some(node) = scene.get(id) else {
            continue;
        };
        if !child_prefix.is_empty() && !node.name.starts_with(child_prefix) {
            continue;
        }
        let Some(mat_id) = node.mesh_renderer.map(|mr| mr.material_id) else {
            continue;
        };
        if let Some(mat) = scene.get_material_mut(mat_id) {
            if edit(mat) {
                changed_any = true;
            }
        }
    }
    changed_any
}
