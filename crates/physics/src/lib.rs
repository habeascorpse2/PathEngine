//! Rigid-body and character collider physics powered by Rapier3D.

pub mod world;

pub use engine_core;
pub use rapier3d;
pub use scene;
pub use world::{
    CharacterMoveResult, CharacterPhysicsState, CollisionPair, PhysicsWorld,
};
