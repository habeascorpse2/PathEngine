//! Skeletal hierarchy and keyframe animation clip data structures.

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::math::Transform;

/// A single bone/joint within a [`Skeleton`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub inverse_bind_matrix: Mat4,
    pub rest_local: Transform,
}

/// Hierarchical skeleton rig composed of ordered joints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Skeleton {
    pub name: String,
    pub joints: Vec<Joint>,
}

/// Interpolation mode between adjacent animation keyframes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Interpolation {
    #[default]
    Linear,
    Step,
}

/// Time-sampled keyframe track for a scalar or vector value `T`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyframeTrack<T> {
    pub times: Vec<f32>,
    pub values: Vec<T>,
    pub interpolation: Interpolation,
}

/// Animation channels targeting a single joint's local transform components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointChannel {
    pub joint_index: usize,
    pub translation: Option<KeyframeTrack<Vec3>>,
    pub rotation: Option<KeyframeTrack<Quat>>,
    pub scale: Option<KeyframeTrack<Vec3>>,
}

/// Named skeletal animation clip containing joint channels and playback metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub looping: bool,
    pub channels: Vec<JointChannel>,
}
