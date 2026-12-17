//! Skeletal animation evaluation, blending, skinning matrices, locomotion state machine,
//! and mouse-and-keyboard camera controllers for PathGame.

pub mod camera_controller;
pub mod evaluator;
pub mod locomotion;

pub use camera_controller::{EditorCamera, ThirdPersonCamera};
pub use engine_core;
pub use evaluator::{
    blend_poses, compute_joint_world_matrices, compute_skin_matrices, evaluate_clip,
    normalize_clip_time, skin_mesh,
};
pub use locomotion::{
    apply_skin_matrices_to_subtree, evaluate_and_apply_animator, update_character_animation,
    LocomotionState, ThirdPersonAnimController,
};
pub use scene;
