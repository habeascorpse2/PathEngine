//! Shared scene registration helpers for multi-material rigged characters.

use engine_core::{AnimationClip, DisneyMaterial, EntityId, MeshData, Skeleton, Transform};
use glam::Vec3;
use scene::{AnimatorComp, CharacterComp, MeshRendererComp, PhysicsComp, SceneGraph};

/// Helper to spawn a multi-material rigged character root and its skinned sub-mesh children.
pub struct CharacterSpawnSpec<'a> {
    pub root_name: &'a str,
    pub position: Vec3,
    pub skeleton: Skeleton,
    pub clips: [AnimationClip; 5],
    pub character: CharacterComp,
    pub physics: PhysicsComp,
    pub parts: Vec<(&'a str, MeshData, DisneyMaterial)>,
}

/// Registers the skeleton, clips, rest/dynamic meshes, materials, and child nodes into `scene`.
pub fn spawn_character_from_spec(scene: &mut SceneGraph, spec: CharacterSpawnSpec<'_>) -> EntityId {
    let skeleton_id = scene.add_skeleton(spec.skeleton);
    let clip_ids = spec
        .clips
        .into_iter()
        .map(|c| scene.add_clip(c))
        .collect::<Vec<_>>();

    let root = scene.create_node(spec.root_name, None);
    if let Some(node) = scene.get_mut(root) {
        node.local_transform = Transform::from_position(spec.position);
        node.character = Some(spec.character);
        node.physics = Some(spec.physics);
        node.animator = Some(AnimatorComp {
            skeleton_id,
            clip_ids,
            current_clip: 0,
            time: 0.0,
            speed: 1.0,
            playing: true,
        });
    }

    for (part_name, rest_mesh, material) in spec.parts {
        let dyn_mesh = rest_mesh.clone();
        let mesh_id = scene.add_mesh(rest_mesh);
        let dyn_id = scene.add_mesh(dyn_mesh);
        let mat_id = scene.add_material(material);

        let child = scene.create_node(part_name, Some(root));
        if let Some(node) = scene.get_mut(child) {
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: Some(dyn_id),
            });
        }
    }

    scene.propagate_transforms();
    scene.sync_prev_transforms();
    root
}
