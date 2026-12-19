//! Scene graph, entity-component storage, procedural primitives, and JSON serialization for PathGame.

pub mod components;
pub mod graph;
pub mod prefab;
pub mod primitives;
pub mod serialization;

pub use components::{
    AnimatorComp, AudioComp, BodyKind, CameraComp, CharacterComp, ColliderShape, FurComp,
    MeshRendererComp, PhysicsComp, ScriptComp,
};
pub use engine_core;
pub use graph::{SceneGraph, SceneNode};
pub use prefab::{
    apply_prefab_overrides, extract_prefab, instantiate_prefab, load_prefab_json,
    revert_prefab_instance, save_prefab_json, unpack_prefab, PrefabAsset, PREFAB_EXTENSION,
};
pub use primitives::{
    create_archway, create_box, create_capsule, create_cube, create_cylinder, create_pedestal,
    create_plane, create_uv_sphere,
};
pub use serialization::{
    from_json_string, load_scene_json, save_scene_json, save_scene_json_compact,
    to_compact_json_string, to_json_string,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{
        AnimationClip, DisneyMaterial, EntityId, Interpolation, Joint, JointChannel, KeyframeTrack,
        LightData, LightKind, MeshData, Skeleton, TextureData, Transform,
    };
    use glam::{Mat4, Quat, Vec3};
    use std::f32::consts::FRAC_PI_2;

    fn assert_vec3_near(a: Vec3, b: Vec3, eps: f32) {
        assert!(
            (a - b).length() < eps,
            "expected {b:?}, got {a:?} (diff={})",
            (a - b).length()
        );
    }

    fn assert_mat4_near(a: Mat4, b: Mat4, eps: f32) {
        for col in 0..4 {
            for row in 0..4 {
                let da = a.col(col)[row];
                let db = b.col(col)[row];
                assert!(
                    (da - db).abs() < eps,
                    "matrix mismatch at ({col},{row}): {da} vs {db}"
                );
            }
        }
    }

    #[test]
    fn tree_creation_and_transform_propagation() {
        let mut scene = SceneGraph::new();
        let root = scene.create_node("Root", None);
        let child = scene.create_node("Child", Some(root));
        let grandchild = scene.create_node("Grandchild", Some(child));

        assert_eq!(scene.roots(), &[root]);
        assert_eq!(scene.get(root).unwrap().children, vec![child]);
        assert_eq!(scene.get(child).unwrap().parent, Some(root));

        scene.get_mut(root).unwrap().local_transform =
            Transform::from_trs(Vec3::new(10.0, 0.0, 0.0), Quat::from_rotation_y(FRAC_PI_2), Vec3::ONE);
        scene.get_mut(child).unwrap().local_transform =
            Transform::from_position(Vec3::new(0.0, 2.0, -3.0));
        scene.get_mut(grandchild).unwrap().local_transform =
            Transform::from_trs(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY, Vec3::splat(2.0));

        scene.propagate_transforms();
        scene.sync_prev_transforms();

        let expected_root = scene.get(root).unwrap().local_transform.to_matrix();
        let expected_child = expected_root * scene.get(child).unwrap().local_transform.to_matrix();
        let expected_grandchild =
            expected_child * scene.get(grandchild).unwrap().local_transform.to_matrix();

        assert_mat4_near(scene.get(root).unwrap().world_matrix, expected_root, 1e-5);
        assert_mat4_near(scene.get(child).unwrap().world_matrix, expected_child, 1e-5);
        assert_mat4_near(
            scene.get(grandchild).unwrap().world_matrix,
            expected_grandchild,
            1e-5,
        );
        // After sync_prev_transforms, prev_world_matrix equals world_matrix.
        assert_mat4_near(
            scene.get(grandchild).unwrap().prev_world_matrix,
            expected_grandchild,
            1e-5,
        );

        // Move child on next frame and verify prev_world_matrix tracks previous frame.
        scene.get_mut(child).unwrap().local_transform.position = Vec3::new(0.0, 5.0, -3.0);
        scene.propagate_transforms();

        assert_mat4_near(
            scene.get(child).unwrap().prev_world_matrix,
            expected_child,
            1e-5,
        );
        let new_expected_child =
            expected_root * scene.get(child).unwrap().local_transform.to_matrix();
        assert_mat4_near(
            scene.get(child).unwrap().world_matrix,
            new_expected_child,
            1e-5,
        );

        // Rotate +90 deg around Y maps -Z to -X, so (0, 2, -3) becomes (10 - 3, 5, 0) = (7, 5, 0).
        assert_vec3_near(scene.world_position(child), Vec3::new(7.0, 5.0, 0.0), 1e-5);
    }

    #[test]
    fn reparent_and_cycle_rejection() {
        let mut scene = SceneGraph::new();
        let a = scene.create_node("A", None);
        let b = scene.create_node("B", Some(a));
        let c = scene.create_node("C", Some(b));
        let d = scene.create_node("D", None);

        // Self-parenting must fail.
        assert!(scene.reparent(a, Some(a)).is_err());
        // Parenting ancestor under descendant must fail (cycle).
        assert!(scene.reparent(a, Some(c)).is_err());
        assert!(scene.reparent(b, Some(c)).is_err());
        // Missing entity/parent must fail.
        assert!(scene.reparent(EntityId(999), Some(d)).is_err());
        assert!(scene.reparent(c, Some(EntityId(999))).is_err());

        // Valid reparent: move B under D.
        scene.reparent(b, Some(d)).unwrap();
        assert!(scene.get(a).unwrap().children.is_empty());
        assert_eq!(scene.get(d).unwrap().children, vec![b]);
        assert_eq!(scene.get(b).unwrap().parent, Some(d));

        // Move C to root.
        scene.reparent(c, None).unwrap();
        assert_eq!(scene.roots(), &[a, d, c]);
        assert_eq!(scene.get(c).unwrap().parent, None);
        assert!(scene.get(b).unwrap().children.is_empty());
    }

    #[test]
    fn delete_duplicate_find_descendants_and_enabled() {
        let mut scene = SceneGraph::new();
        let mesh_id = scene.add_mesh(create_cube(1.0));
        let dyn_mesh_id = scene.add_mesh(create_uv_sphere(0.5, 12, 8));
        let mat_id = scene.add_material(DisneyMaterial::gold());

        let root = scene.create_node("Hero", None);
        let weapon = scene.create_node("Weapon", Some(root));
        let tip = scene.create_node("Tip", Some(weapon));

        {
            let root_node = scene.get_mut(root).unwrap();
            root_node.mesh_renderer = Some(MeshRendererComp {
                mesh_id,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: Some(dyn_mesh_id),
            });
            root_node.character = Some(CharacterComp {
                character_id: "hero".to_string(),
                display_name: "Hero".to_string(),
                active: true,
                ..Default::default()
            });
        }

        assert_eq!(scene.find_by_name("Weapon"), Some(weapon));
        assert_eq!(scene.find_by_name("Missing"), None);
        assert_eq!(scene.descendants(root), vec![weapon, tip]);
        assert!(scene.is_effectively_enabled(tip));

        // Disabling root disables effective state of descendants.
        scene.get_mut(root).unwrap().enabled = false;
        assert!(!scene.is_effectively_enabled(tip));
        scene.get_mut(root).unwrap().enabled = true;
        assert!(scene.is_effectively_enabled(tip));

        // Duplicate subtree.
        let dup_root = scene.duplicate_subtree(root).unwrap();
        assert_ne!(dup_root, root);
        assert_eq!(scene.roots(), &[root, dup_root]);
        let dup_desc = scene.descendants(dup_root);
        assert_eq!(dup_desc.len(), 2);
        for d in &dup_desc {
            assert_ne!(*d, weapon);
            assert_ne!(*d, tip);
        }

        // Dynamic mesh was cloned into a new slot; duplicated character was deactivated.
        let dup_node = scene.get(dup_root).unwrap();
        let dup_dyn = dup_node.mesh_renderer.unwrap().dynamic_mesh.unwrap();
        assert_ne!(dup_dyn, dyn_mesh_id);
        assert!(scene.get_mesh(dup_dyn).is_some());
        assert!(!dup_node.character.as_ref().unwrap().active);
        assert!(scene.get(root).unwrap().character.as_ref().unwrap().active);

        // Delete duplicated subtree recursively.
        let deleted = scene.delete_node_recursive(dup_root);
        assert_eq!(deleted.len(), 3);
        assert_eq!(scene.roots(), &[root]);
        assert!(scene.get(dup_root).is_none());
        assert!(scene.get(dup_desc[0]).is_none());
        assert!(scene.get(dup_desc[1]).is_none());
    }

    fn verify_mesh_integrity(mesh: &MeshData) {
        assert!(!mesh.vertices.is_empty(), "{} has no vertices", mesh.name);
        assert!(!mesh.indices.is_empty(), "{} has no indices", mesh.name);
        assert_eq!(
            mesh.indices.len() % 3,
            0,
            "{} indices not multiple of 3",
            mesh.name
        );
        assert!(mesh.aabb.is_valid(), "{} has invalid AABB", mesh.name);

        let vert_count = mesh.vertices.len() as u32;
        for &idx in &mesh.indices {
            assert!(idx < vert_count, "{} index {idx} out of bounds", mesh.name);
        }

        for (i, v) in mesh.vertices.iter().enumerate() {
            let p = Vec3::from_array(v.position);
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            let uv = glam::Vec2::from_array(v.uv);

            assert!(p.is_finite(), "{} v{i} position non-finite", mesh.name);
            assert!(n.is_finite(), "{} v{i} normal non-finite", mesh.name);
            assert!(t.is_finite(), "{} v{i} tangent non-finite", mesh.name);
            assert!(uv.is_finite(), "{} v{i} uv non-finite", mesh.name);
            assert!(
                v.tangent[3] == 1.0 || v.tangent[3] == -1.0,
                "{} v{i} tangent handedness invalid: {}",
                mesh.name,
                v.tangent[3]
            );
            assert!(
                (n.length() - 1.0).abs() < 1e-4,
                "{} v{i} normal not unit: {:?}",
                mesh.name,
                n
            );
            assert!(
                (t.length() - 1.0).abs() < 1e-4,
                "{} v{i} tangent not unit: {:?}",
                mesh.name,
                t
            );
            assert!(
                n.dot(t).abs() < 1e-3,
                "{} v{i} tangent not orthogonal to normal",
                mesh.name
            );
            assert!(
                p.x >= mesh.aabb.min.x - 1e-5
                    && p.y >= mesh.aabb.min.y - 1e-5
                    && p.z >= mesh.aabb.min.z - 1e-5
                    && p.x <= mesh.aabb.max.x + 1e-5
                    && p.y <= mesh.aabb.max.y + 1e-5
                    && p.z <= mesh.aabb.max.z + 1e-5,
                "{} v{i} outside AABB",
                mesh.name
            );
        }

        // Verify no degenerate triangles and outward winding aligns with vertex normals.
        let (triangles, _) = mesh.indices.as_chunks::<3>();
        for &tri in triangles {
            let v0 = &mesh.vertices[tri[0] as usize];
            let v1 = &mesh.vertices[tri[1] as usize];
            let v2 = &mesh.vertices[tri[2] as usize];
            let p0 = Vec3::from_array(v0.position);
            let p1 = Vec3::from_array(v1.position);
            let p2 = Vec3::from_array(v2.position);
            let face_normal = (p1 - p0).cross(p2 - p0);
            assert!(
                face_normal.length_squared() > 1e-12,
                "{} has degenerate triangle {:?}",
                mesh.name,
                tri
            );
            let avg_vertex_normal =
                Vec3::from_array(v0.normal) + Vec3::from_array(v1.normal) + Vec3::from_array(v2.normal);
            assert!(
                face_normal.dot(avg_vertex_normal) > 0.0,
                "{} triangle {:?} winding disagrees with vertex normals",
                mesh.name,
                tri
            );
        }
    }

    #[test]
    fn all_procedural_primitives_valid() {
        let primitives = [
            create_cube(2.0),
            create_box(Vec3::new(1.5, 0.5, 2.5)),
            create_uv_sphere(1.25, 24, 16),
            create_capsule(0.4, 0.9, 16, 8),
            create_cylinder(0.75, 2.5, 20),
            create_plane(10.0, 8.0, 4),
            create_archway(4.0, 5.0, 1.0, 0.6),
            create_pedestal(0.8, 1.6),
        ];

        for mesh in &primitives {
            verify_mesh_integrity(mesh);
        }

        // Spot check bounding dimensions.
        let cube = &primitives[0];
        assert_vec3_near(cube.aabb.min, Vec3::splat(-1.0), 1e-5);
        assert_vec3_near(cube.aabb.max, Vec3::splat(1.0), 1e-5);

        let capsule = &primitives[3];
        assert!((capsule.aabb.max.y - 1.3).abs() < 1e-4);
        assert!((capsule.aabb.min.y + 1.3).abs() < 1e-4);

        let arch = &primitives[6];
        assert!((arch.aabb.min.y - 0.0).abs() < 1e-5);
        assert!((arch.aabb.max.y - 5.0).abs() < 1e-4);
        assert!((arch.aabb.max.x - 2.0).abs() < 1e-4);
    }

    #[test]
    fn json_save_and_load_roundtrip() {
        let mut scene = SceneGraph::new();
        let mesh_id = scene.add_mesh(create_pedestal(0.5, 1.2));
        let mat_id = scene.add_material(DisneyMaterial::subsurface_jade());
        let tex_id = scene.add_texture(TextureData {
            name: "Checker".to_string(),
            width: 2,
            height: 2,
            rgba8: vec![255; 16],
            srgb: true,
        });
        scene.get_material_mut(mat_id).unwrap().base_color_tex = Some(tex_id);

        let skel_id = scene.add_skeleton(Skeleton {
            name: "Rig".to_string(),
            joints: vec![Joint {
                name: "Root".to_string(),
                parent: None,
                inverse_bind_matrix: Mat4::IDENTITY,
                rest_local: Transform::IDENTITY,
            }],
        });
        let clip_id = scene.add_clip(AnimationClip {
            name: "Idle".to_string(),
            duration: 1.5,
            looping: true,
            channels: vec![JointChannel {
                joint_index: 0,
                translation: Some(KeyframeTrack {
                    times: vec![0.0, 1.5],
                    values: vec![Vec3::ZERO, Vec3::Y],
                    interpolation: Interpolation::Linear,
                }),
                rotation: None,
                scale: None,
            }],
        });

        let root = scene.create_node("Stage", None);
        let statue = scene.create_node("Statue", Some(root));
        let light = scene.create_node("KeyLight", Some(root));

        {
            let s = scene.get_mut(statue).unwrap();
            s.local_transform = Transform::from_position(Vec3::new(0.0, 1.0, 0.0));
            s.mesh_renderer = Some(MeshRendererComp {
                mesh_id,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            s.physics = Some(PhysicsComp {
                body_kind: BodyKind::Dynamic,
                shape: ColliderShape::Capsule {
                    half_height: 0.5,
                    radius: 0.3,
                },
                mass: 5.0,
                friction: 0.6,
                restitution: 0.1,
            });
            s.animator = Some(AnimatorComp {
                skeleton_id: skel_id,
                clip_ids: vec![clip_id],
                current_clip: 0,
                time: 0.25,
                speed: 1.0,
                playing: true,
            });
            s.script = Some(ScriptComp {
                name: "Rotate".to_string(),
                source: "fn update(dt) {}".to_string(),
                enabled: true,
            });
            s.audio = Some(AudioComp {
                clip_name: "chime.wav".to_string(),
                volume: 0.8,
                pitch: 1.0,
                looping: true,
                spatial_3d: true,
                min_distance: 1.0,
                max_distance: 25.0,
                playing: false,
            });
            s.character = Some(CharacterComp {
                character_id: "sentinel".to_string(),
                display_name: "Sentinel".to_string(),
                move_speed: 4.5,
                sprint_speed: 7.5,
                jump_speed: 6.0,
                active: true,
            });
        }

        scene.get_mut(light).unwrap().light = Some(LightData {
            kind: LightKind::AreaQuad {
                width: 2.0,
                height: 2.0,
            },
            color: [1.0, 0.9, 0.8],
            intensity: 20.0,
            range: 30.0,
            inner_cone: 0.2,
            outer_cone: 0.5,
        });

        scene.propagate_transforms();
        scene.sync_prev_transforms();

        // String round-trip
        let json = scene.to_json_string().unwrap();
        let parsed = SceneGraph::from_json_string(&json).unwrap();
        assert_eq!(parsed, scene);

        // File round-trip
        let tmp_path = std::env::temp_dir().join(format!(
            "pathgame_scene_test_{}.json",
            std::process::id()
        ));
        scene.save_scene_json(&tmp_path).unwrap();
        let loaded = SceneGraph::load_scene_json(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(loaded, scene);
        assert_eq!(loaded.find_by_name("Statue"), Some(statue));
        assert_vec3_near(loaded.world_position(statue), Vec3::new(0.0, 1.0, 0.0), 1e-5);
    }
}
