//! Strongly-typed identifiers for entities and engine resources.

use serde::{Deserialize, Serialize};

/// Unique identifier for an entity in a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct EntityId(pub u64);

/// Handle to a mesh stored in the asset/mesh registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct MeshId(pub u32);

/// Handle to a [`crate::material::DisneyMaterial`] in the material registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct MaterialId(pub u32);

/// Handle to a [`crate::mesh::TextureData`] in the texture registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct TextureId(pub u32);

/// Handle to a [`crate::animation::Skeleton`] in the skeleton registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct SkeletonId(pub u32);

/// Handle to an [`crate::animation::AnimationClip`] in the animation clip registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct ClipId(pub u32);
