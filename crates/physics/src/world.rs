//! Rapier3D physics world integration with [`SceneGraph`], character controller, and spatial queries.

use std::collections::{HashMap, HashSet};

use engine_core::{EntityId, MeshId, Ray};
use glam::{Mat4, Quat, Vec3};
use log::warn;
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::prelude::{
    Ball, CCDSolver, Collider, ColliderBuilder, ColliderHandle, ColliderSet, DefaultBroadPhase,
    ImpulseJointSet, IntegrationParameters, IslandManager, MultibodyJointSet, NarrowPhase,
    PhysicsPipeline, QueryFilter, QueryPipeline, Ray as RapierRay, RigidBodyBuilder,
    RigidBodyHandle, RigidBodySet, SoftBodySet,
};
use scene::{BodyKind, ColliderShape, PhysicsComp, SceneGraph, SceneNode};
use serde::{Deserialize, Serialize};

const DEFAULT_GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
const CHARACTER_GRAVITY: f32 = -20.0;
const COYOTE_TIME_SECS: f32 = 0.12;
const JUMP_BUFFER_SECS: f32 = 0.12;
const DEFAULT_JUMP_SPEED: f32 = 6.5;
const DEFAULT_CHARACTER_MASS: f32 = 80.0;
const CAMERA_ARM_SKIN: f32 = 0.05;
const MAX_STEP_DT: f32 = 0.05;

/// Active contact pair emitted by [`PhysicsWorld::step`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CollisionPair {
    pub entity_a: EntityId,
    pub entity_b: EntityId,
    pub impulse: f32,
}

/// Persistent locomotion state for a [`BodyKind::Character`] entity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CharacterPhysicsState {
    pub vertical_velocity: f32,
    pub grounded: bool,
    pub coyote_timer: f32,
    pub jump_buffer_timer: f32,
    pub last_ground_normal: Vec3,
}

impl Default for CharacterPhysicsState {
    fn default() -> Self {
        Self {
            vertical_velocity: 0.0,
            grounded: false,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            last_ground_normal: Vec3::Y,
        }
    }
}

/// Output summary from a single [`PhysicsWorld::move_character`] tick.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CharacterMoveResult {
    pub new_position: Vec3,
    pub grounded: bool,
    pub landed_impact: f32,
    pub speed: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct SyncedEntitySpec {
    physics: PhysicsComp,
    world_scale: Vec3,
    mesh_id: Option<MeshId>,
}

/// Physics simulation world synchronized with a [`SceneGraph`].
pub struct PhysicsWorld {
    pub rigid_body_set: RigidBodySet,
    pub collider_set: ColliderSet,
    pub physics_pipeline: PhysicsPipeline,
    pub integration_parameters: IntegrationParameters,
    pub island_manager: IslandManager,
    pub broad_phase: DefaultBroadPhase,
    pub narrow_phase: NarrowPhase,
    pub impulse_joint_set: ImpulseJointSet,
    pub multibody_joint_set: MultibodyJointSet,
    pub soft_body_set: SoftBodySet,
    pub ccd_solver: CCDSolver,
    pub gravity: Vec3,
    pub entity_to_body: HashMap<EntityId, RigidBodyHandle>,
    pub entity_to_collider: HashMap<EntityId, ColliderHandle>,
    pub collider_to_entity: HashMap<ColliderHandle, EntityId>,
    pub character_states: HashMap<EntityId, CharacterPhysicsState>,
    entity_specs: HashMap<EntityId, SyncedEntitySpec>,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    /// Creates an empty [`PhysicsWorld`] with default Earth gravity (`-9.81` m/s^2 on Y).
    pub fn new() -> Self {
        Self {
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            physics_pipeline: PhysicsPipeline::new(),
            integration_parameters: IntegrationParameters::default(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            soft_body_set: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            gravity: DEFAULT_GRAVITY,
            entity_to_body: HashMap::new(),
            entity_to_collider: HashMap::new(),
            collider_to_entity: HashMap::new(),
            character_states: HashMap::new(),
            entity_specs: HashMap::new(),
        }
    }

    /// Creates a transient Rapier [`QueryPipeline`] backed by the world's BVH and sets.
    pub fn query_pipeline<'a>(&'a self, filter: QueryFilter<'a>) -> QueryPipeline<'a> {
        self.broad_phase.as_query_pipeline(
            self.narrow_phase.query_dispatcher(),
            &self.rigid_body_set,
            &self.collider_set,
            filter,
        )
    }

    /// Synchronizes all enabled physics entities from `scene` into Rapier, removing stale bodies
    /// and updating externally moved static/kinematic/character transforms.
    pub fn sync_from_scene(&mut self, scene: &SceneGraph) {
        let world_matrices = compute_scene_world_matrices(scene);
        let mut dirty_colliders = Vec::new();

        // Collect all currently active physics entities from the scene.
        let mut active_entities = HashSet::new();
        for (&entity_id, node) in scene.nodes() {
            if node.physics.is_some() && scene.is_effectively_enabled(entity_id) {
                active_entities.insert(entity_id);
            }
        }

        // Remove entities that were deleted, disabled, or had their physics component removed.
        let existing_entities: Vec<EntityId> = self.entity_to_body.keys().copied().collect();
        for entity_id in existing_entities {
            if !active_entities.contains(&entity_id) {
                self.remove_entity_physics(entity_id, true);
            }
        }

        // Create or update active physics entities in deterministic order.
        let mut sorted_entities: Vec<EntityId> = active_entities.into_iter().collect();
        sorted_entities.sort_unstable();

        for entity_id in sorted_entities {
            let Some(node) = scene.get(entity_id) else {
                continue;
            };
            let Some(physics) = node.physics else {
                continue;
            };

            let world_mat = world_matrices
                .get(&entity_id)
                .copied()
                .unwrap_or(node.world_matrix);
            let (world_scale, raw_rot, world_pos) = world_mat.to_scale_rotation_translation();
            let world_rot = raw_rot.normalize();
            let mesh_id = resolved_trimesh_id(&physics, node);
            let spec = SyncedEntitySpec {
                physics,
                world_scale,
                mesh_id,
            };

            if let Some(&prev_spec) = self.entity_specs.get(&entity_id) {
                if !spec_matches(&prev_spec, &spec) {
                    let keep_char_state = prev_spec.physics.body_kind == BodyKind::Character
                        && spec.physics.body_kind == BodyKind::Character;
                    let saved_state = if keep_char_state {
                        self.character_states.get(&entity_id).copied()
                    } else {
                        None
                    };
                    self.remove_entity_physics(entity_id, true);
                    if self.insert_entity_physics(entity_id, node, scene, spec, world_pos, world_rot)
                    {
                        if let Some(state) = saved_state {
                            self.character_states.insert(entity_id, state);
                        }
                        if let Some(&ch) = self.entity_to_collider.get(&entity_id) {
                            dirty_colliders.push(ch);
                        }
                    }
                    continue;
                }

                // Update static/kinematic/character positions if moved externally in the scene.
                if matches!(
                    physics.body_kind,
                    BodyKind::Static | BodyKind::Kinematic | BodyKind::Character
                ) {
                    if let Some(&body_handle) = self.entity_to_body.get(&entity_id) {
                        if let Some(rb) = self.rigid_body_set.get_mut(body_handle) {
                            let current = *rb.position();
                            let pos_err =
                                (from_vec(current.translation) - world_pos).length_squared();
                            let rot_err =
                                1.0 - from_rot(current.rotation).dot(world_rot).abs();
                            if pos_err > 1e-8 || rot_err > 1e-6 {
                                rb.set_position(to_pose(world_pos, world_rot), true);
                                if let Some(&ch) = self.entity_to_collider.get(&entity_id) {
                                    dirty_colliders.push(ch);
                                }
                            }
                        }
                    }
                }
            } else if self.insert_entity_physics(entity_id, node, scene, spec, world_pos, world_rot)
            {
                if let Some(&ch) = self.entity_to_collider.get(&entity_id) {
                    dirty_colliders.push(ch);
                }
            }
        }

        if !dirty_colliders.is_empty() {
            self.flush_collider_aabbs(&dirty_colliders);
        }
    }

    /// Advances the physics simulation by `dt` seconds (clamped to `[0.0, 0.05]`), writes dynamic
    /// body transforms back to `scene`, propagates scene matrices, and returns active contact pairs.
    pub fn step(&mut self, scene: &mut SceneGraph, dt: f32) -> Vec<CollisionPair> {
        let clamped_dt = dt.clamp(0.0, MAX_STEP_DT);
        if clamped_dt > 0.0 {
            self.integration_parameters.dt = clamped_dt;

            self.physics_pipeline.step(
                to_vec(self.gravity),
                &self.integration_parameters,
                &mut self.island_manager,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.rigid_body_set,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                &mut self.soft_body_set,
                &mut self.ccd_solver,
                &(),
                &(),
            );
        }

        // Compute pre-writeback world matrices once so parented dynamic nodes convert cleanly.
        let world_matrices = compute_scene_world_matrices(scene);

        // Write dynamic body world transforms back into scene local transforms.
        for (&entity_id, &body_handle) in &self.entity_to_body {
            let Some(spec) = self.entity_specs.get(&entity_id) else {
                continue;
            };
            if spec.physics.body_kind != BodyKind::Dynamic {
                continue;
            }
            let Some(rb) = self.rigid_body_set.get(body_handle) else {
                continue;
            };
            let body_pos = from_vec(rb.position().translation);
            let body_rot = from_rot(rb.position().rotation).normalize();

            let parent_id = scene.get(entity_id).and_then(|n| n.parent);
            let parent_world = parent_id.and_then(|pid| world_matrices.get(&pid).copied());

            if let Some(node) = scene.get_mut(entity_id) {
                if let Some(pw) = parent_world {
                    let (local_pos, local_rot) = world_to_local_pose(pw, body_pos, body_rot);
                    node.local_transform.position = local_pos;
                    node.local_transform.rotation = local_rot;
                } else {
                    node.local_transform.position = body_pos;
                    node.local_transform.rotation = body_rot;
                }
            }
        }

        scene.propagate_transforms();

        // Collect all active contact pairs for gameplay scripts and audio triggers.
        let mut pairs = Vec::new();
        for contact_pair in self.narrow_phase.contact_pairs() {
            if !contact_pair.has_any_active_contact() {
                continue;
            }
            let Some(&entity_a) = self.collider_to_entity.get(&contact_pair.collider1) else {
                continue;
            };
            let Some(&entity_b) = self.collider_to_entity.get(&contact_pair.collider2) else {
                continue;
            };
            pairs.push(CollisionPair {
                entity_a,
                entity_b,
                impulse: contact_pair.total_impulse_magnitude(),
            });
        }

        pairs
    }

    /// Moves a [`BodyKind::Character`] entity using Rapier's [`KinematicCharacterController`]
    /// with gravity, coyote time, jump buffering, slope handling, stair autostepping, and dynamic
    /// body impulse pushing.
    pub fn move_character(
        &mut self,
        scene: &mut SceneGraph,
        entity: EntityId,
        desired_horizontal_vel: Vec3,
        jump_requested: bool,
        dt: f32,
    ) -> CharacterMoveResult {
        let clamped_dt = dt.clamp(0.0, MAX_STEP_DT);
        let fallback_pos = scene
            .get(entity)
            .map(|n| n.local_transform.position)
            .unwrap_or(Vec3::ZERO);

        let (Some(&body_handle), Some(&collider_handle)) = (
            self.entity_to_body.get(&entity),
            self.entity_to_collider.get(&entity),
        ) else {
            return CharacterMoveResult {
                new_position: fallback_pos,
                grounded: false,
                landed_impact: 0.0,
                speed: 0.0,
            };
        };

        let (Some(body), Some(collider)) = (
            self.rigid_body_set.get(body_handle),
            self.collider_set.get(collider_handle),
        ) else {
            return CharacterMoveResult {
                new_position: fallback_pos,
                grounded: false,
                landed_impact: 0.0,
                speed: 0.0,
            };
        };

        let current_pose = *body.position();
        let current_pos = from_vec(current_pose.translation);
        if clamped_dt <= 0.0 {
            let grounded = self
                .character_states
                .get(&entity)
                .map(|s| s.grounded)
                .unwrap_or(false);
            return CharacterMoveResult {
                new_position: current_pos,
                grounded,
                landed_impact: 0.0,
                speed: 0.0,
            };
        }

        let character_shape = collider.shared_shape().clone();
        let character_mass = self
            .entity_specs
            .get(&entity)
            .map(|s| s.physics.mass)
            .filter(|&m| m > 0.0)
            .unwrap_or(DEFAULT_CHARACTER_MASS);
        let jump_speed = scene
            .get(entity)
            .and_then(|n| n.character.as_ref())
            .map(|c| c.jump_speed.max(0.0))
            .unwrap_or(DEFAULT_JUMP_SPEED);

        let mut state = self
            .character_states
            .get(&entity)
            .copied()
            .unwrap_or_default();

        let was_grounded = state.grounded;
        if state.grounded {
            state.coyote_timer = COYOTE_TIME_SECS;
        } else {
            state.coyote_timer = (state.coyote_timer - clamped_dt).max(0.0);
        }

        if jump_requested {
            state.jump_buffer_timer = JUMP_BUFFER_SECS;
        } else {
            state.jump_buffer_timer = (state.jump_buffer_timer - clamped_dt).max(0.0);
        }

        let mut jumped_this_frame = false;
        if state.jump_buffer_timer > 0.0 && state.coyote_timer > 0.0 {
            state.vertical_velocity = jump_speed;
            state.jump_buffer_timer = 0.0;
            state.coyote_timer = 0.0;
            state.grounded = false;
            jumped_this_frame = true;
        }

        state.vertical_velocity += CHARACTER_GRAVITY * clamped_dt;

        let desired_horiz = Vec3::new(desired_horizontal_vel.x, 0.0, desired_horizontal_vel.z);
        let desired_translation =
            to_vec(desired_horiz * clamped_dt + Vec3::Y * (state.vertical_velocity * clamped_dt));

        let controller = KinematicCharacterController {
            up: Vector::Y,
            offset: CharacterLength::Absolute(0.01),
            slide: true,
            autostep: Some(CharacterAutostep {
                max_height: CharacterLength::Absolute(0.45),
                min_width: CharacterLength::Absolute(0.25),
                include_dynamic_bodies: true,
            }),
            max_slope_climb_angle: 48.0_f32.to_radians(),
            min_slope_slide_angle: 50.0_f32.to_radians(),
            snap_to_ground: if jumped_this_frame || state.vertical_velocity > 0.0 {
                None
            } else {
                Some(CharacterLength::Absolute(0.35))
            },
            ..Default::default()
        };

        let filter = QueryFilter::new()
            .exclude_rigid_body(body_handle)
            .exclude_sensors();

        let mut collisions = Vec::new();
        let effective = {
            let query_pipeline = self.query_pipeline(filter);
            controller.move_shape(
                clamped_dt,
                &query_pipeline,
                &*character_shape,
                &current_pose,
                desired_translation,
                |c| collisions.push(c),
            )
        };

        if !collisions.is_empty() {
            let mut query_pipeline_mut = self.broad_phase.as_query_pipeline_mut(
                self.narrow_phase.query_dispatcher(),
                &mut self.rigid_body_set,
                &mut self.collider_set,
                filter,
            );
            controller.solve_character_collision_impulses(
                clamped_dt,
                &mut query_pipeline_mut,
                &*character_shape,
                character_mass,
                &collisions,
            );
        }

        // Update ground normal and check for ceiling hits from collected collisions.
        let mut best_ground_y = 0.0_f32;
        let mut hit_ceiling = false;
        for c in &collisions {
            let n = from_vec(c.hit.normal1);
            if n.y > best_ground_y {
                best_ground_y = n.y;
                state.last_ground_normal = n.normalize_or(Vec3::Y);
            }
            if n.y < -0.5 {
                hit_ceiling = true;
            }
        }

        if hit_ceiling && state.vertical_velocity > 0.0 {
            state.vertical_velocity = 0.0;
        }

        // While ascending under a jump impulse, keep grounded false until apex/descent.
        let now_grounded = effective.grounded && state.vertical_velocity <= 0.0;
        let landed_impact = if !was_grounded && now_grounded {
            (-state.vertical_velocity).max(0.0)
        } else {
            0.0
        };

        if now_grounded {
            state.vertical_velocity = 0.0;
            state.coyote_timer = COYOTE_TIME_SECS;
        }
        state.grounded = now_grounded;
        self.character_states.insert(entity, state);

        let actual_disp = from_vec(effective.translation);
        let new_world_pos = current_pos + actual_disp;

        if let Some(rb) = self.rigid_body_set.get_mut(body_handle) {
            rb.set_translation(to_vec(new_world_pos), true);
        }
        self.flush_collider_aabbs(&[collider_handle]);

        // Update scene local_transform.position and world_matrix without clobbering prev_world_matrix.
        let parent_world = scene
            .get(entity)
            .and_then(|n| n.parent)
            .map(|pid| compute_entity_world_matrix(scene, pid));

        if let Some(node) = scene.get_mut(entity) {
            if let Some(pw) = parent_world {
                let local_pos = pw.inverse().transform_point3(new_world_pos);
                node.local_transform.position = local_pos;
                node.world_matrix = pw * node.local_transform.to_matrix();
            } else {
                node.local_transform.position = new_world_pos;
                node.world_matrix = node.local_transform.to_matrix();
            }
        }

        let horiz_disp = Vec3::new(actual_disp.x, 0.0, actual_disp.z);
        let speed = horiz_disp.length() / clamped_dt;

        CharacterMoveResult {
            new_position: new_world_pos,
            grounded: now_grounded,
            landed_impact,
            speed,
        }
    }

    /// Casts a sphere (or ray when `radius <= 1e-4`) from `pivot` toward `desired_cam_pos`,
    /// ignoring `ignore_entity` and sensor colliders, pulling the camera in front of obstacles.
    pub fn raycast_camera_spring_arm(
        &self,
        pivot: Vec3,
        desired_cam_pos: Vec3,
        ignore_entity: Option<EntityId>,
        radius: f32,
    ) -> Vec3 {
        let delta = desired_cam_pos - pivot;
        let dist = delta.length();
        if !dist.is_finite() || dist <= 1e-5 {
            return desired_cam_pos;
        }
        let dir = delta / dist;

        let mut filter = QueryFilter::new().exclude_sensors();
        if let Some(ignore_id) = ignore_entity {
            if let Some(&collider_handle) = self.entity_to_collider.get(&ignore_id) {
                filter = filter.exclude_collider(collider_handle);
            }
        }

        let query_pipeline = self.query_pipeline(filter);
        if radius > 1e-4 {
            let sphere = Ball::new(radius);
            let start_pose = Pose::from_translation(to_vec(pivot));
            let options = ShapeCastOptions {
                max_time_of_impact: dist,
                target_distance: 0.0,
                stop_at_penetration: true,
                compute_impact_geometry_on_penetration: false,
            };
            if let Some((_handle, hit)) =
                query_pipeline.cast_shape(&start_pose, to_vec(dir), &sphere, options)
            {
                let safe_dist = (hit.time_of_impact - CAMERA_ARM_SKIN).clamp(0.0, dist);
                return pivot + dir * safe_dist;
            }
        } else {
            let rapier_ray = RapierRay::new(to_vec(pivot), to_vec(dir));
            if let Some((_handle, toi)) = query_pipeline.cast_ray(&rapier_ray, dist, true) {
                let safe_dist = (toi - CAMERA_ARM_SKIN).clamp(0.0, dist);
                return pivot + dir * safe_dist;
            }
        }

        desired_cam_pos
    }

    /// Casts a ray into the physics world for editor viewport picking, returning
    /// `(EntityId, hit_point, distance)` for the closest hit within `max_dist`.
    pub fn raycast_pick_entity(&self, ray: Ray, max_dist: f32) -> Option<(EntityId, Vec3, f32)> {
        let dir_len = ray.dir.length();
        if !dir_len.is_finite() || dir_len <= 1e-6 || max_dist <= 0.0 {
            return None;
        }
        let dir = ray.dir / dir_len;
        let rapier_ray = RapierRay::new(to_vec(ray.origin), to_vec(dir));

        let query_pipeline = self.query_pipeline(QueryFilter::default());
        let (handle, toi) = query_pipeline.cast_ray(&rapier_ray, max_dist, true)?;
        let entity = *self.collider_to_entity.get(&handle)?;
        let hit_point = ray.origin + dir * toi;
        Some((entity, hit_point, toi))
    }

    /// Applies an instantaneous linear impulse to a [`BodyKind::Dynamic`] entity.
    pub fn apply_impulse(&mut self, entity: EntityId, impulse: Vec3) {
        if let Some(&body_handle) = self.entity_to_body.get(&entity) {
            if let Some(rb) = self.rigid_body_set.get_mut(body_handle) {
                if rb.is_dynamic() {
                    rb.apply_impulse(to_vec(impulse), true);
                }
            }
        }
    }

    fn insert_entity_physics(
        &mut self,
        entity_id: EntityId,
        node: &SceneNode,
        scene: &SceneGraph,
        spec: SyncedEntitySpec,
        world_pos: Vec3,
        world_rot: Quat,
    ) -> bool {
        let Some(collider) = build_collider(&spec.physics, spec.world_scale, node, scene) else {
            return false;
        };

        let rb_builder = match spec.physics.body_kind {
            BodyKind::Static => RigidBodyBuilder::fixed(),
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::Kinematic | BodyKind::Character => RigidBodyBuilder::kinematic_position_based(),
        };
        let rb = rb_builder.pose(to_pose(world_pos, world_rot)).build();
        let body_handle = self.rigid_body_set.insert(rb);
        let collider_handle = self.collider_set.insert_with_parent(
            collider,
            body_handle,
            &mut self.rigid_body_set,
        );

        self.entity_to_body.insert(entity_id, body_handle);
        self.entity_to_collider.insert(entity_id, collider_handle);
        self.collider_to_entity.insert(collider_handle, entity_id);
        self.entity_specs.insert(entity_id, spec);

        if spec.physics.body_kind == BodyKind::Character {
            self.character_states.entry(entity_id).or_default();
        }
        true
    }

    fn remove_entity_physics(&mut self, entity_id: EntityId, clear_character_state: bool) {
        if let Some(collider_handle) = self.entity_to_collider.remove(&entity_id) {
            self.collider_to_entity.remove(&collider_handle);
        }
        if let Some(body_handle) = self.entity_to_body.remove(&entity_id) {
            self.rigid_body_set.remove(
                body_handle,
                &mut self.island_manager,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                &mut self.soft_body_set,
                true,
            );
        }
        self.entity_specs.remove(&entity_id);
        if clear_character_state {
            self.character_states.remove(&entity_id);
        }
    }

    /// Propagates modified body poses to colliders and updates their BVH leaves immediately
    /// without clearing modification tracking or running deferred BVH optimization.
    fn flush_collider_aabbs(&mut self, collider_handles: &[ColliderHandle]) {
        self.rigid_body_set
            .propagate_modified_body_positions_to_colliders(&mut self.collider_set);
        for &handle in collider_handles {
            if let Some(co) = self.collider_set.get(handle) {
                if co.is_enabled() {
                    let aabb =
                        co.compute_broad_phase_aabb(&self.integration_parameters, &self.rigid_body_set);
                    if aabb.mins.is_finite() && aabb.maxs.is_finite() {
                        self.broad_phase
                            .set_aabb(&self.integration_parameters, handle, aabb);
                    }
                }
            }
        }
    }
}

fn resolved_trimesh_id(physics: &PhysicsComp, node: &SceneNode) -> Option<MeshId> {
    if matches!(physics.shape, ColliderShape::TriMesh) {
        node.mesh_renderer
            .map(|mr| mr.dynamic_mesh.unwrap_or(mr.mesh_id))
    } else {
        None
    }
}

fn spec_matches(a: &SyncedEntitySpec, b: &SyncedEntitySpec) -> bool {
    a.physics == b.physics
        && a.mesh_id == b.mesh_id
        && (a.world_scale - b.world_scale).length_squared() < 1e-8
}

fn build_collider(
    physics: &PhysicsComp,
    world_scale: Vec3,
    node: &SceneNode,
    scene: &SceneGraph,
) -> Option<Collider> {
    let abs_scale = world_scale.abs().max(Vec3::splat(1e-4));
    let builder = match physics.shape {
        ColliderShape::Box { half_extents } => {
            let hx = (half_extents[0].abs() * abs_scale.x).max(1e-4);
            let hy = (half_extents[1].abs() * abs_scale.y).max(1e-4);
            let hz = (half_extents[2].abs() * abs_scale.z).max(1e-4);
            ColliderBuilder::cuboid(hx, hy, hz)
        }
        ColliderShape::Sphere { radius } => {
            let r = (radius.abs() * abs_scale.max_element()).max(1e-4);
            ColliderBuilder::ball(r)
        }
        ColliderShape::Capsule {
            half_height,
            radius,
        } => {
            let hh = (half_height.abs() * abs_scale.y).max(1e-4);
            let r = (radius.abs() * abs_scale.x.max(abs_scale.z)).max(1e-4);
            ColliderBuilder::capsule_y(hh, r)
        }
        ColliderShape::TriMesh => {
            let Some(mesh_id) = resolved_trimesh_id(physics, node) else {
                warn!(
                    "Entity {:?} ({}) uses ColliderShape::TriMesh without MeshRendererComp",
                    node.id, node.name
                );
                return None;
            };
            let Some(mesh) = scene.get_mesh(mesh_id) else {
                warn!(
                    "Entity {:?} ({}) references missing mesh {:?}",
                    node.id, node.name, mesh_id
                );
                return None;
            };
            if mesh.vertices.is_empty() || mesh.indices.len() < 3 {
                warn!(
                    "Entity {:?} ({}) mesh {:?} has insufficient geometry for TriMesh collider",
                    node.id, node.name, mesh_id
                );
                return None;
            }
            let vertices: Vec<Vector> = mesh
                .vertices
                .iter()
                .map(|v| {
                    Vector::new(
                        v.position[0] * world_scale.x,
                        v.position[1] * world_scale.y,
                        v.position[2] * world_scale.z,
                    )
                })
                .collect();
            let vert_count = vertices.len() as u32;
            let (tri_slices, _) = mesh.indices.as_chunks::<3>();
            let indices: Vec<[u32; 3]> = tri_slices
                .iter()
                .filter_map(|&tri| {
                    if tri[0] < vert_count && tri[1] < vert_count && tri[2] < vert_count {
                        Some(tri)
                    } else {
                        None
                    }
                })
                .collect();
            if indices.is_empty() {
                warn!(
                    "Entity {:?} ({}) mesh {:?} produced no valid triangles",
                    node.id, node.name, mesh_id
                );
                return None;
            }
            match ColliderBuilder::trimesh(vertices, indices) {
                Ok(b) => b,
                Err(err) => {
                    warn!(
                        "Failed to build TriMesh collider for entity {:?} ({}): {:?}",
                        node.id, node.name, err
                    );
                    return None;
                }
            }
        }
    };

    Some(
        builder
            .friction(physics.friction.max(0.0))
            .restitution(physics.restitution.max(0.0))
            .mass(physics.mass.max(1e-4))
            .build(),
    )
}

fn compute_scene_world_matrices(scene: &SceneGraph) -> HashMap<EntityId, Mat4> {
    let mut matrices = HashMap::with_capacity(scene.nodes().len());
    let mut stack: Vec<(EntityId, Mat4)> = scene
        .roots()
        .iter()
        .rev()
        .copied()
        .map(|id| (id, Mat4::IDENTITY))
        .collect();
    let mut visited = HashSet::with_capacity(scene.nodes().len());

    while let Some((id, parent_world)) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(node) = scene.get(id) else {
            continue;
        };
        let world = parent_world * node.local_transform.to_matrix();
        matrices.insert(id, world);
        for &child in node.children.iter().rev() {
            stack.push((child, world));
        }
    }

    // Fallback for any node not reachable from roots.
    for &id in scene.nodes().keys() {
        matrices
            .entry(id)
            .or_insert_with(|| compute_entity_world_matrix(scene, id));
    }

    matrices
}

fn compute_entity_world_matrix(scene: &SceneGraph, id: EntityId) -> Mat4 {
    let mut chain = Vec::new();
    let mut cursor = Some(id);
    let mut guard = 0usize;
    while let Some(curr) = cursor {
        let Some(node) = scene.get(curr) else {
            break;
        };
        chain.push(node.local_transform.to_matrix());
        guard += 1;
        if guard > scene.nodes().len() {
            break;
        }
        cursor = node.parent;
    }

    let mut world = Mat4::IDENTITY;
    for mat in chain.into_iter().rev() {
        world *= mat;
    }
    world
}

fn world_to_local_pose(parent_world: Mat4, world_pos: Vec3, world_rot: Quat) -> (Vec3, Quat) {
    let (_parent_scale, parent_rot, _) = parent_world.to_scale_rotation_translation();
    let local_pos = parent_world.inverse().transform_point3(world_pos);
    let local_rot = (parent_rot.normalize().inverse() * world_rot).normalize();
    (local_pos, local_rot)
}

#[inline]
fn to_vec(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

#[inline]
fn from_vec(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

#[inline]
fn to_rot(q: Quat) -> Rotation {
    let q = q.normalize();
    Rotation::from_xyzw(q.x, q.y, q.z, q.w)
}

#[inline]
fn from_rot(r: Rotation) -> Quat {
    Quat::from_xyzw(r.x, r.y, r.z, r.w)
}

#[inline]
fn to_pose(pos: Vec3, rot: Quat) -> Pose {
    Pose::from_parts(to_vec(pos), to_rot(rot))
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::Transform;
    use scene::{create_cube, MeshRendererComp};

    fn make_floor(scene: &mut SceneGraph, half_extents: [f32; 3], center_y: f32) -> EntityId {
        let floor = scene.create_node("Floor", None);
        let node = scene.get_mut(floor).unwrap();
        node.local_transform = Transform::from_position(Vec3::new(0.0, center_y, 0.0));
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box { half_extents },
            mass: 0.0,
            friction: 0.8,
            restitution: 0.0,
        });
        floor
    }

    #[test]
    fn dynamic_sphere_falls_onto_static_floor_and_stops() {
        let mut scene = SceneGraph::new();
        // Floor top surface at y = 0.0 (center at -0.5, half-height 0.5).
        let floor = make_floor(&mut scene, [20.0, 0.5, 20.0], -0.5);

        let ball = scene.create_node("Ball", None);
        let radius = 0.5;
        {
            let node = scene.get_mut(ball).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, 3.0, 0.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Dynamic,
                shape: ColliderShape::Sphere { radius },
                mass: 2.0,
                friction: 0.6,
                restitution: 0.0,
            });
        }
        scene.propagate_transforms();

        let mut world = PhysicsWorld::new();
        world.sync_from_scene(&scene);

        let mut saw_floor_contact = false;
        for _ in 0..180 {
            let pairs = world.step(&mut scene, 1.0 / 60.0);
            if pairs.iter().any(|p| {
                (p.entity_a == ball && p.entity_b == floor)
                    || (p.entity_a == floor && p.entity_b == ball)
            }) {
                saw_floor_contact = true;
            }
        }

        assert!(saw_floor_contact, "expected contact pair between ball and floor");
        let final_y = scene.get(ball).unwrap().local_transform.position.y;
        assert!(
            (final_y - radius).abs() < 0.03,
            "expected sphere center to rest near y = {radius}, got {final_y}"
        );
    }

    #[test]
    fn character_walks_jumps_and_lands_with_impact() {
        let mut scene = SceneGraph::new();
        let _floor = make_floor(&mut scene, [30.0, 0.5, 30.0], -0.5);

        let player = scene.create_node("Player", None);
        // Capsule: half_height = 0.5, radius = 0.35 -> bottom at center_y - 0.85.
        let start_y = 0.85;
        {
            let node = scene.get_mut(player).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, start_y, 0.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Character,
                shape: ColliderShape::Capsule {
                    half_height: 0.5,
                    radius: 0.35,
                },
                mass: 75.0,
                friction: 0.5,
                restitution: 0.0,
            });
            node.character = Some(scene::CharacterComp {
                active: true,
                jump_speed: 6.5,
                ..Default::default()
            });
        }
        scene.propagate_transforms();

        let mut world = PhysicsWorld::new();
        world.sync_from_scene(&scene);

        let dt = 1.0 / 60.0;
        // Walk horizontally for several frames so character settles on floor.
        let mut walk_res = CharacterMoveResult {
            new_position: Vec3::ZERO,
            grounded: false,
            landed_impact: 0.0,
            speed: 0.0,
        };
        for _ in 0..20 {
            walk_res = world.move_character(&mut scene, player, Vec3::new(4.0, 0.0, 0.0), false, dt);
        }
        assert!(walk_res.grounded, "character should be grounded while walking");
        assert!(walk_res.new_position.x > 1.0, "character should advance in +X");
        assert!(walk_res.speed > 3.5, "horizontal speed should match input");

        // Trigger jump.
        let jump_res = world.move_character(&mut scene, player, Vec3::new(4.0, 0.0, 0.0), true, dt);
        assert!(!jump_res.grounded, "character should leave ground on jump");
        assert!(jump_res.new_position.y > start_y, "character should rise on jump");

        let mut peak_y = jump_res.new_position.y;
        let mut landed_impact = 0.0;
        for _ in 0..90 {
            let res = world.move_character(&mut scene, player, Vec3::new(4.0, 0.0, 0.0), false, dt);
            peak_y = peak_y.max(res.new_position.y);
            if res.landed_impact > 0.0 {
                landed_impact = res.landed_impact;
                assert!(res.grounded);
                break;
            }
        }

        assert!(peak_y > start_y + 0.7, "jump peak {peak_y} should clear ground");
        assert!(
            landed_impact > 0.0,
            "expected positive landed_impact upon landing, got {landed_impact}"
        );
    }

    #[test]
    fn raycast_pick_entity_hits_box_with_expected_distance() {
        let mut scene = SceneGraph::new();
        let target = scene.create_node("TargetBox", None);
        {
            let node = scene.get_mut(target).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, 1.0, -5.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [1.0, 1.0, 1.0],
                },
                ..Default::default()
            });
        }
        let other = scene.create_node("FarBox", None);
        {
            let node = scene.get_mut(other).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, 1.0, -10.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [1.0, 1.0, 1.0],
                },
                ..Default::default()
            });
        }

        let mut world = PhysicsWorld::new();
        world.sync_from_scene(&scene);

        let ray = Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::NEG_Z);
        let hit = world.raycast_pick_entity(ray, 50.0).expect("ray should hit box");
        assert_eq!(hit.0, target);
        // Box front face is at z = -4.0 => distance = 4.0.
        assert!((hit.2 - 4.0).abs() < 1e-3, "expected distance 4.0, got {}", hit.2);
        assert!((hit.1 - Vec3::new(0.0, 1.0, -4.0)).length() < 1e-3);
    }

    #[test]
    fn raycast_camera_spring_arm_pulls_in_front_of_wall() {
        let mut scene = SceneGraph::new();
        let player = scene.create_node("Player", None);
        {
            let node = scene.get_mut(player).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, 1.0, 0.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Character,
                shape: ColliderShape::Capsule {
                    half_height: 0.5,
                    radius: 0.35,
                },
                ..Default::default()
            });
        }

        // Wall behind player at z = 2.0 (thickness 0.4 => front face at z = 1.8).
        let wall = scene.create_node("Wall", None);
        {
            let node = scene.get_mut(wall).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, 1.5, 2.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [5.0, 3.0, 0.2],
                },
                ..Default::default()
            });
        }

        let mut world = PhysicsWorld::new();
        world.sync_from_scene(&scene);

        let pivot = Vec3::new(0.0, 1.5, 0.0);
        let desired_cam_pos = Vec3::new(0.0, 1.5, 5.0);
        let cam_pos = world.raycast_camera_spring_arm(pivot, desired_cam_pos, Some(player), 0.2);

        // Wall front face is at z = 1.8; with radius 0.2 + skin 0.05, camera pulls to ~z = 1.55.
        assert!(
            cam_pos.z < 1.8 && cam_pos.z > 0.5,
            "expected camera pulled in front of wall (0.5 < z < 1.8), got {:?}",
            cam_pos
        );
    }

    #[test]
    fn sync_updates_external_kinematic_removes_disabled_and_supports_trimesh() {
        let mut scene = SceneGraph::new();
        let mesh_id = scene.add_mesh(create_cube(2.0));
        let mat_id = scene.add_material(Default::default());

        let tri_node = scene.create_node("TriCube", None);
        {
            let node = scene.get_mut(tri_node).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, 0.0, -5.0));
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Kinematic,
                shape: ColliderShape::TriMesh,
                ..Default::default()
            });
        }

        let mut world = PhysicsWorld::new();
        world.sync_from_scene(&scene);

        // Raycast should hit cube face at z = -4.0.
        let hit = world
            .raycast_pick_entity(Ray::new(Vec3::ZERO, Vec3::NEG_Z), 20.0)
            .expect("trimesh cube should be pickable");
        assert_eq!(hit.0, tri_node);
        assert!((hit.2 - 4.0).abs() < 1e-3);

        // Move kinematic node externally and re-sync.
        scene.get_mut(tri_node).unwrap().local_transform.position = Vec3::new(0.0, 0.0, -8.0);
        world.sync_from_scene(&scene);
        let moved_hit = world
            .raycast_pick_entity(Ray::new(Vec3::ZERO, Vec3::NEG_Z), 20.0)
            .expect("moved trimesh should still be pickable");
        assert!((moved_hit.2 - 7.0).abs() < 1e-3);

        // Disable node and verify removal.
        scene.get_mut(tri_node).unwrap().enabled = false;
        world.sync_from_scene(&scene);
        assert!(!world.entity_to_body.contains_key(&tri_node));
        assert!(world
            .raycast_pick_entity(Ray::new(Vec3::ZERO, Vec3::NEG_Z), 20.0)
            .is_none());
    }

    #[test]
    fn apply_impulse_accelerates_dynamic_body() {
        let mut scene = SceneGraph::new();
        let box_id = scene.create_node("Crate", None);
        {
            let node = scene.get_mut(box_id).unwrap();
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Dynamic,
                shape: ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.5],
                },
                mass: 2.0,
                ..Default::default()
            });
        }

        let mut world = PhysicsWorld::new();
        world.gravity = Vec3::ZERO;
        world.sync_from_scene(&scene);
        world.apply_impulse(box_id, Vec3::new(10.0, 0.0, 0.0));
        world.step(&mut scene, 1.0 / 60.0);

        let pos = scene.get(box_id).unwrap().local_transform.position;
        assert!(pos.x > 0.05, "expected crate to move in +X after impulse, got {pos:?}");
    }

    #[test]
    fn parented_dynamic_body_writes_back_local_transform() {
        let mut scene = SceneGraph::new();
        let parent = scene.create_node("Parent", None);
        scene.get_mut(parent).unwrap().local_transform =
            Transform::from_trs(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE);

        let child = scene.create_node("ChildBall", Some(parent));
        {
            let node = scene.get_mut(child).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(2.0, 5.0, 0.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Dynamic,
                shape: ColliderShape::Sphere { radius: 0.5 },
                mass: 1.0,
                ..Default::default()
            });
        }
        scene.propagate_transforms();

        let mut world = PhysicsWorld::new();
        world.sync_from_scene(&scene);
        for _ in 0..30 {
            world.step(&mut scene, 1.0 / 60.0);
        }

        let child_node = scene.get(child).unwrap();
        // X stays near local 2.0 (world 12.0), while Y falls under gravity.
        assert!((child_node.local_transform.position.x - 2.0).abs() < 1e-3);
        assert!(child_node.local_transform.position.y < 4.5);
        assert!((scene.world_position(child).x - 12.0).abs() < 1e-3);
    }

    #[test]
    fn character_pushes_dynamic_box_during_loop() {
        let mut scene = SceneGraph::new();
        let _floor = make_floor(&mut scene, [20.0, 0.5, 20.0], -0.5);

        let player = scene.create_node("Player", None);
        {
            let node = scene.get_mut(player).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(0.0, 0.85, 0.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Character,
                shape: ColliderShape::Capsule {
                    half_height: 0.5,
                    radius: 0.35,
                },
                mass: 80.0,
                ..Default::default()
            });
        }

        let crate_id = scene.create_node("PushCrate", None);
        {
            let node = scene.get_mut(crate_id).unwrap();
            node.local_transform = Transform::from_position(Vec3::new(1.1, 0.5, 0.0));
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Dynamic,
                shape: ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.5],
                },
                mass: 5.0,
                friction: 0.2,
                restitution: 0.0,
            });
        }
        scene.propagate_transforms();

        let mut world = PhysicsWorld::new();
        world.sync_from_scene(&scene);

        let dt = 1.0 / 60.0;
        for _ in 0..40 {
            world.sync_from_scene(&scene);
            world.move_character(&mut scene, player, Vec3::new(4.0, 0.0, 0.0), false, dt);
            world.step(&mut scene, dt);
        }

        let crate_x = scene.get(crate_id).unwrap().local_transform.position.x;
        assert!(
            crate_x > 1.3,
            "expected character to push crate forward in +X, got x = {crate_x}"
        );
    }
}
