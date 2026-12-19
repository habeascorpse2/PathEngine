//! Entity components attached to [`crate::SceneNode`] instances.

use engine_core::{ClipId, MaterialId, MeshId, SkeletonId};
use serde::{Deserialize, Serialize};

/// Renders a mesh asset (or dynamic deformed mesh) using a Disney BSDF material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshRendererComp {
    pub mesh_id: MeshId,
    pub material_id: MaterialId,
    pub cast_shadows: bool,
    pub dynamic_mesh: Option<MeshId>,
}

impl Default for MeshRendererComp {
    fn default() -> Self {
        Self {
            mesh_id: MeshId(0),
            material_id: MaterialId(0),
            cast_shadows: true,
            dynamic_mesh: None,
        }
    }
}

/// Rigid body simulation mode for physics integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BodyKind {
    #[default]
    Static,
    Dynamic,
    Kinematic,
    Character,
}

/// Collision shape geometry attached to a physics body.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ColliderShape {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
    Capsule { half_height: f32, radius: f32 },
    TriMesh,
}

impl Default for ColliderShape {
    fn default() -> Self {
        Self::Box {
            half_extents: [0.5, 0.5, 0.5],
        }
    }
}

/// Rigid body and collider properties for Rapier3D physics simulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhysicsComp {
    pub body_kind: BodyKind,
    pub shape: ColliderShape,
    pub mass: f32,
    pub friction: f32,
    pub restitution: f32,
}

impl Default for PhysicsComp {
    fn default() -> Self {
        Self {
            body_kind: BodyKind::Static,
            shape: ColliderShape::default(),
            mass: 1.0,
            friction: 0.5,
            restitution: 0.0,
        }
    }
}

/// Skeletal animation playback state referencing a skeleton and animation clips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimatorComp {
    pub skeleton_id: SkeletonId,
    pub clip_ids: Vec<ClipId>,
    pub current_clip: usize,
    pub time: f32,
    pub speed: f32,
    pub playing: bool,
}

impl Default for AnimatorComp {
    fn default() -> Self {
        Self {
            skeleton_id: SkeletonId(0),
            clip_ids: Vec::new(),
            current_clip: 0,
            time: 0.0,
            speed: 1.0,
            playing: true,
        }
    }
}

/// Embedded Rhai gameplay script attached to a scene entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptComp {
    pub name: String,
    pub source: String,
    pub enabled: bool,
}

impl Default for ScriptComp {
    fn default() -> Self {
        Self {
            name: "Script".to_string(),
            source: String::new(),
            enabled: true,
        }
    }
}

/// Audio emitter component supporting 2D and distance-attenuated 3D spatial playback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioComp {
    pub clip_name: String,
    pub volume: f32,
    pub pitch: f32,
    pub looping: bool,
    pub spatial_3d: bool,
    pub min_distance: f32,
    pub max_distance: f32,
    pub playing: bool,
}

impl Default for AudioComp {
    fn default() -> Self {
        Self {
            clip_name: String::new(),
            volume: 1.0,
            pitch: 1.0,
            looping: false,
            spatial_3d: true,
            min_distance: 1.0,
            max_distance: 50.0,
            playing: false,
        }
    }
}

/// Playable character controller configuration attached to a character root entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterComp {
    pub character_id: String,
    pub display_name: String,
    pub move_speed: f32,
    pub sprint_speed: f32,
    pub jump_speed: f32,
    pub active: bool,
}

impl Default for CharacterComp {
    fn default() -> Self {
        Self {
            character_id: String::new(),
            display_name: "Character".to_string(),
            move_speed: 5.0,
            sprint_speed: 8.5,
            jump_speed: 6.5,
            active: false,
        }
    }
}

/// Procedural surface fur / hair configuration attached to a mesh entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FurComp {
    pub enabled: bool,
    pub strand_count: u32,
    pub length: f32,
    pub thickness: f32,
    pub segments: u8,
    pub gravity_enabled: bool,
    pub gravity_strength: f32,
    pub stiffness: f32,
    pub animation_enabled: bool,
    pub wind_strength: f32,
    pub wind_speed: f32,
    pub randomness: f32,
    pub root_color: [f32; 3],
    pub tip_color: [f32; 3],
    pub roughness: f32,
    pub sheen: f32,
    #[serde(default)]
    pub fur_child_entity: Option<engine_core::EntityId>,
}

impl Default for FurComp {
    fn default() -> Self {
        Self {
            enabled: true,
            strand_count: 650,
            length: 0.16,
            thickness: 0.018,
            segments: 4,
            gravity_enabled: true,
            gravity_strength: 0.65,
            stiffness: 0.45,
            animation_enabled: true,
            wind_strength: 0.32,
            wind_speed: 2.2,
            randomness: 0.35,
            root_color: [0.36, 0.24, 0.15],
            tip_color: [0.76, 0.60, 0.44],
            roughness: 0.72,
            sheen: 0.85,
            fur_child_entity: None,
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_near_cull_dist() -> f32 {
    1.35
}

fn default_sightline_radius() -> f32 {
    0.48
}

/// Camera component attached to a [`crate::SceneNode`] for script-driven Play Mode viewing
/// and camera occlusion culling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraComp {
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub is_main: bool,
    #[serde(default = "default_true")]
    pub occluder_culling: bool,
    #[serde(default = "default_near_cull_dist")]
    pub near_cull_distance: f32,
    #[serde(default = "default_sightline_radius")]
    pub sightline_cull_radius: f32,
    #[serde(default)]
    pub look_target: Option<[f32; 3]>,
}

impl Default for CameraComp {
    fn default() -> Self {
        Self {
            fov_y_deg: 58.0,
            near: 0.05,
            far: 500.0,
            is_main: true,
            occluder_culling: true,
            near_cull_distance: default_near_cull_dist(),
            sightline_cull_radius: default_sightline_radius(),
            look_target: None,
        }
    }
}
