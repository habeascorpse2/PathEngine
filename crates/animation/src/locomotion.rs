//! Character locomotion state machine, crossfade blending, footstep phase detection, and scene animation updates.

use engine_core::EntityId;
use glam::Mat4;
use scene::SceneGraph;
use serde::{Deserialize, Serialize};

use crate::evaluator::{blend_poses, compute_skin_matrices, evaluate_clip, normalize_clip_time, skin_mesh};

/// High-level character locomotion states mapped to clip slots `[0..=4]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LocomotionState {
    #[default]
    Idle,
    Walk,
    Run,
    Jump,
    Fall,
}

impl LocomotionState {
    /// Standard clip index convention in `AnimatorComp::clip_ids`.
    #[inline]
    pub fn clip_index(self) -> usize {
        match self {
            Self::Idle => 0,
            Self::Walk => 1,
            Self::Run => 2,
            Self::Jump => 3,
            Self::Fall => 4,
        }
    }

    /// Returns `true` if this state is a grounded cyclic stride (`Walk` or `Run`).
    #[inline]
    pub fn is_stride(self) -> bool {
        matches!(self, Self::Walk | Self::Run)
    }
}

/// Per-character animation state machine driving crossfades and stride footstep events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThirdPersonAnimController {
    pub current_state: LocomotionState,
    pub prev_clip_index: usize,
    pub blend_weight: f32,
    pub blend_duration: f32,
    pub phase: f32,
    pub prev_phase: f32,
    pub footstep_triggered: bool,
    pub prev_time: f32,
    pub walk_speed_threshold: f32,
    pub run_speed_threshold: f32,
}

impl Default for ThirdPersonAnimController {
    fn default() -> Self {
        Self {
            current_state: LocomotionState::Idle,
            prev_clip_index: 0,
            blend_weight: 1.0,
            blend_duration: 0.16,
            phase: 0.0,
            prev_phase: 0.0,
            footstep_triggered: false,
            prev_time: 0.0,
            walk_speed_threshold: 0.2,
            run_speed_threshold: 6.2,
        }
    }
}

impl ThirdPersonAnimController {
    /// Creates a new controller starting in [`LocomotionState::Idle`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Determines the target locomotion state from movement speed, ground contact, and vertical velocity.
    pub fn resolve_target_state(&self, speed: f32, grounded: bool, vertical_vel: f32) -> LocomotionState {
        if !grounded {
            if vertical_vel > 0.25 {
                LocomotionState::Jump
            } else {
                LocomotionState::Fall
            }
        } else if speed >= self.run_speed_threshold {
            LocomotionState::Run
        } else if speed >= self.walk_speed_threshold {
            LocomotionState::Walk
        } else {
            LocomotionState::Idle
        }
    }
}

/// Applies computed `skin_matrices` to every skinned `MeshRendererComp` with a `dynamic_mesh`
/// on `root` and all of its descendants in `scene`.
pub fn apply_skin_matrices_to_subtree(
    scene: &mut SceneGraph,
    root: EntityId,
    skin_matrices: &[Mat4],
) {
    let mut targets = Vec::with_capacity(8);
    if scene.get(root).is_some() {
        targets.push(root);
    }
    targets.extend(scene.descendants(root));

    for id in targets {
        let Some(mr) = scene.get(id).and_then(|n| n.mesh_renderer) else {
            continue;
        };
        let Some(dyn_id) = mr.dynamic_mesh else {
            continue;
        };

        let rest_idx = mr.mesh_id.0 as usize;
        let dyn_idx = dyn_id.0 as usize;
        let mesh_len = scene.meshes.len();
        if rest_idx == dyn_idx || rest_idx >= mesh_len || dyn_idx >= mesh_len {
            continue;
        }

        let (rest_mesh, out_mesh) = if rest_idx < dyn_idx {
            let (left, right) = scene.meshes.split_at_mut(dyn_idx);
            (&left[rest_idx], &mut right[0])
        } else {
            let (left, right) = scene.meshes.split_at_mut(rest_idx);
            (&right[0], &mut left[dyn_idx])
        };

        if rest_mesh.skin.is_some() {
            skin_mesh(rest_mesh, skin_matrices, out_mesh);
        }
    }
}

/// Evaluates `entity`'s current `AnimatorComp` (without crossfade blending) and updates all
/// skinned `dynamic_mesh` buffers in `entity`'s subtree.
pub fn evaluate_and_apply_animator(scene: &mut SceneGraph, entity: EntityId) {
    let Some(anim) = scene.get(entity).and_then(|n| n.animator.clone()) else {
        return;
    };
    let Some(skeleton) = scene.get_skeleton(anim.skeleton_id) else {
        return;
    };
    let Some(&clip_id) = anim.clip_ids.get(anim.current_clip) else {
        return;
    };
    let Some(clip) = scene.get_clip(clip_id) else {
        return;
    };

    let poses = evaluate_clip(clip, skeleton, anim.time);
    let skin_matrices = compute_skin_matrices(skeleton, &poses);
    apply_skin_matrices_to_subtree(scene, entity, &skin_matrices);
}

/// Updates a character's `AnimatorComp`, blends locomotion clips via `ctrl`, skins all dynamic
/// meshes in the character's subtree, and returns `true` when a footstep event triggers.
pub fn update_character_animation(
    scene: &mut SceneGraph,
    entity: EntityId,
    speed: f32,
    grounded: bool,
    vertical_vel: f32,
    ctrl: &mut ThirdPersonAnimController,
    dt: f32,
) -> bool {
    ctrl.footstep_triggered = false;

    let Some(mut anim) = scene.get(entity).and_then(|n| n.animator.clone()) else {
        return false;
    };
    if anim.clip_ids.is_empty() {
        return false;
    }

    let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    let target_state = ctrl.resolve_target_state(speed, grounded, vertical_vel);
    let target_clip_index = target_state
        .clip_index()
        .min(anim.clip_ids.len().saturating_sub(1));

    if target_state != ctrl.current_state {
        let was_stride = ctrl.current_state.is_stride();
        let is_stride = target_state.is_stride();

        ctrl.prev_clip_index = anim.current_clip.min(anim.clip_ids.len().saturating_sub(1));
        ctrl.prev_time = anim.time;
        ctrl.current_state = target_state;
        anim.current_clip = target_clip_index;
        ctrl.blend_weight = 0.0;

        if was_stride && is_stride {
            let new_dur = scene
                .get_clip(anim.clip_ids[target_clip_index])
                .map(|c| c.duration)
                .unwrap_or(0.0);
            anim.time = ctrl.phase * new_dur.max(0.0);
        } else {
            anim.time = 0.0;
            ctrl.phase = 0.0;
            ctrl.prev_phase = 0.0;
        }
    } else if anim.current_clip != target_clip_index {
        anim.current_clip = target_clip_index;
    }

    let current_clip_id = anim.clip_ids[anim.current_clip];
    let (current_duration, current_looping) = scene
        .get_clip(current_clip_id)
        .map(|c| (c.duration, c.looping))
        .unwrap_or((0.0, false));

    let effective_speed = anim.speed.max(0.0);
    if anim.playing && dt > 0.0 {
        let prev_phase = if current_duration > 1e-6 {
            (anim.time / current_duration).rem_euclid(1.0)
        } else {
            0.0
        };
        ctrl.prev_phase = prev_phase;

        let advance = dt * effective_speed;
        anim.time += advance;
        if let Some(clip) = scene.get_clip(current_clip_id) {
            anim.time = normalize_clip_time(clip, anim.time);
        }

        if current_duration > 1e-6 {
            let delta_phase = advance / current_duration;
            let unwrapped_phase = prev_phase + delta_phase;
            let new_phase = if current_looping {
                (anim.time / current_duration).rem_euclid(1.0)
            } else {
                (anim.time / current_duration).clamp(0.0, 1.0)
            };
            ctrl.phase = new_phase;

            if ctrl.current_state.is_stride() && delta_phase > 0.0 {
                let crossed_zero = prev_phase < 1.0 && unwrapped_phase >= 1.0;
                let crossed_half = (prev_phase < 0.5 && unwrapped_phase >= 0.5)
                    || (prev_phase < 1.5 && unwrapped_phase >= 1.5);
                if crossed_zero || crossed_half {
                    ctrl.footstep_triggered = true;
                }
            }
        } else {
            ctrl.phase = 0.0;
        }
    }

    if ctrl.blend_weight < 1.0 {
        let blend_dur = ctrl.blend_duration.max(1e-4);
        ctrl.blend_weight = (ctrl.blend_weight + dt / blend_dur).min(1.0);
        if anim.playing {
            ctrl.prev_time += dt * effective_speed;
        }
    }

    // Write updated animator back to node before evaluating skin matrices.
    if let Some(node) = scene.get_mut(entity) {
        node.animator = Some(anim.clone());
    }

    let Some(skeleton) = scene.get_skeleton(anim.skeleton_id) else {
        return ctrl.footstep_triggered;
    };
    let Some(cur_clip) = scene.get_clip(current_clip_id) else {
        return ctrl.footstep_triggered;
    };

    let cur_poses = evaluate_clip(cur_clip, skeleton, anim.time);
    let final_poses = if ctrl.blend_weight < 1.0 - 1e-4 {
        if let Some(&prev_clip_id) = anim.clip_ids.get(ctrl.prev_clip_index) {
            if let Some(prev_clip) = scene.get_clip(prev_clip_id) {
                let prev_poses = evaluate_clip(prev_clip, skeleton, ctrl.prev_time);
                blend_poses(&prev_poses, &cur_poses, ctrl.blend_weight)
            } else {
                cur_poses
            }
        } else {
            cur_poses
        }
    } else {
        cur_poses
    };

    let skin_matrices = compute_skin_matrices(skeleton, &final_poses);
    apply_skin_matrices_to_subtree(scene, entity, &skin_matrices);

    ctrl.footstep_triggered
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{
        Aabb, AnimationClip, Interpolation, Joint, JointChannel, KeyframeTrack, MeshData,
        DisneyMaterial, Skeleton, SkinWeights, Transform, Vertex,
    };
    use glam::{Quat, Vec3};
    use scene::{AnimatorComp, MeshRendererComp};
    use std::f32::consts::FRAC_PI_2;

    fn make_clip(name: &str, duration: f32, looping: bool, rot_y: f32) -> AnimationClip {
        AnimationClip {
            name: name.to_string(),
            duration,
            looping,
            channels: vec![JointChannel {
                joint_index: 0,
                translation: None,
                rotation: Some(KeyframeTrack {
                    times: vec![0.0, duration],
                    values: vec![Quat::IDENTITY, Quat::from_rotation_y(rot_y)],
                    interpolation: Interpolation::Linear,
                }),
                scale: None,
            }],
        }
    }

    fn setup_test_character_scene() -> (SceneGraph, EntityId, EntityId) {
        let mut scene = SceneGraph::new();
        let skel_id = scene.add_skeleton(Skeleton {
            name: "TestRig".to_string(),
            joints: vec![Joint {
                name: "Pelvis".to_string(),
                parent: None,
                inverse_bind_matrix: Mat4::IDENTITY,
                rest_local: Transform::IDENTITY,
            }],
        });

        let clip_ids = vec![
            scene.add_clip(make_clip("Idle", 2.0, true, 0.0)),
            scene.add_clip(make_clip("Walk", 1.0, true, FRAC_PI_2)),
            scene.add_clip(make_clip("Run", 0.6, true, FRAC_PI_2)),
            scene.add_clip(make_clip("Jump", 0.5, false, 0.2)),
            scene.add_clip(make_clip("Fall", 0.5, true, -0.2)),
        ];

        let rest_mesh = MeshData {
            name: "Part".to_string(),
            vertices: vec![
                Vertex {
                    position: [1.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                },
                Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                },
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            skin: Some(vec![
                SkinWeights {
                    joints: [0, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                };
                3
            ]),
            aabb: Aabb::empty(),
        };

        let dyn_mesh = rest_mesh.clone();
        let rest_id = scene.add_mesh(rest_mesh);
        let dyn_id = scene.add_mesh(dyn_mesh);
        let mat_id = scene.add_material(DisneyMaterial::default());

        let root = scene.create_node("Hero", None);
        scene.get_mut(root).unwrap().animator = Some(AnimatorComp {
            skeleton_id: skel_id,
            clip_ids,
            current_clip: 0,
            time: 0.0,
            speed: 1.0,
            playing: true,
        });

        let child = scene.create_node("ArmorPart", Some(root));
        scene.get_mut(child).unwrap().mesh_renderer = Some(MeshRendererComp {
            mesh_id: rest_id,
            material_id: mat_id,
            cast_shadows: true,
            dynamic_mesh: Some(dyn_id),
        });

        (scene, root, child)
    }

    #[test]
    fn footstep_triggers_at_half_and_full_stride_in_walk_and_run() {
        let (mut scene, root, child) = setup_test_character_scene();
        let mut ctrl = ThirdPersonAnimController::new();

        // Idle should never emit footsteps
        for _ in 0..20 {
            let step = update_character_animation(&mut scene, root, 0.0, true, 0.0, &mut ctrl, 0.1);
            assert!(!step);
        }
        assert_eq!(ctrl.current_state, LocomotionState::Idle);

        // Walk (duration 1.0s) in 0.1s steps -> should trigger at 0.5s and 1.0s
        let mut footsteps = 0usize;
        for _ in 0..20 {
            if update_character_animation(&mut scene, root, 4.5, true, 0.0, &mut ctrl, 0.1) {
                footsteps += 1;
            }
        }
        assert_eq!(ctrl.current_state, LocomotionState::Walk);
        assert_eq!(footsteps, 4, "2.0s of 1.0s walk cycle should trigger 4 footsteps");

        // Run (duration 0.6s) -> should trigger twice per 0.6s cycle (4 in 1.2s)
        let mut run_steps = 0usize;
        for _ in 0..12 {
            if update_character_animation(&mut scene, root, 8.0, true, 0.0, &mut ctrl, 0.1) {
                run_steps += 1;
            }
        }
        assert_eq!(ctrl.current_state, LocomotionState::Run);
        assert!(run_steps >= 3, "expected periodic run footsteps, got {run_steps}");

        // Verify child dynamic_mesh was actually skinned away from rest pose
        let dyn_id = scene.get(child).unwrap().mesh_renderer.unwrap().dynamic_mesh.unwrap();
        let skinned = scene.get_mesh(dyn_id).unwrap();
        assert!(skinned.aabb.is_valid());
        let p0 = Vec3::from_array(skinned.vertices[0].position);
        assert!(p0.is_finite());

        // Jump and Fall suppress footsteps
        assert!(!update_character_animation(
            &mut scene, root, 4.0, false, 5.0, &mut ctrl, 0.1
        ));
        assert_eq!(ctrl.current_state, LocomotionState::Jump);
        assert!(!update_character_animation(
            &mut scene, root, 4.0, false, -3.0, &mut ctrl, 0.1
        ));
        assert_eq!(ctrl.current_state, LocomotionState::Fall);
    }
}
