//! Playable rigged humanoid characters (**Aegis** and **Lyra**), procedural skeletal clips,
//! and multi-material skinned mesh evaluation helpers for PathGame.

pub mod aegis;
pub mod clips;
pub mod lyra;
pub mod marco;
pub mod mesh_builder;
pub mod skeleton;
pub mod spawn_utils;

pub use aegis::spawn_aegis;
pub use animation::{
    self, apply_skin_matrices_to_subtree, evaluate_and_apply_animator, update_character_animation,
    LocomotionState, ThirdPersonAnimController,
};
pub use engine_core;
pub use glam::Vec3;
pub use lyra::spawn_lyra;
pub use marco::{apply_marco_powerup_visual, spawn_marco, PowerUpVisualForm};
pub use scene::{self, SceneGraph};
pub use skeleton::{bone, build_humanoid_skeleton, RigProportions};

use engine_core::EntityId;

/// Spawns both **Aegis** (active at `(-1.2, 0.0, 0.0)`) and **Lyra** (inactive at `(1.2, 0.0, 0.0)`),
/// returning `(aegis_id, lyra_id)`.
pub fn spawn_both_characters(scene: &mut SceneGraph) -> (EntityId, EntityId) {
    let aegis_id = spawn_aegis(scene, Vec3::new(-1.2, 0.0, 0.0), true);
    let lyra_id = spawn_lyra(scene, Vec3::new(1.2, 0.0, 0.0), false);
    (aegis_id, lyra_id)
}

/// Returns the first effectively enabled entity with an active [`scene::CharacterComp`].
pub fn active_character_entity(scene: &SceneGraph) -> Option<EntityId> {
    let mut ids: Vec<EntityId> = scene
        .nodes()
        .iter()
        .filter_map(|(&id, node)| {
            if node.character.as_ref().is_some_and(|c| c.active) && scene.is_effectively_enabled(id)
            {
                Some(id)
            } else {
                None
            }
        })
        .collect();
    ids.sort();
    ids.into_iter().next()
}

/// Evaluates the current `AnimatorComp` on every character entity in `scene` and updates all
/// skinned child `MeshRendererComp::dynamic_mesh` buffers.
pub fn update_all_character_meshes(scene: &mut SceneGraph) {
    let mut animated_ids: Vec<EntityId> = scene
        .nodes()
        .iter()
        .filter_map(|(&id, node)| {
            if node.animator.is_some() {
                Some(id)
            } else {
                None
            }
        })
        .collect();
    animated_ids.sort();

    for id in animated_ids {
        evaluate_and_apply_animator(scene, id);
    }
}

/// Advances playback timers on all inactive character `AnimatorComp` nodes by `dt` and updates
/// every character's skinned child `dynamic_mesh` buffers.
pub fn update_all_character_meshes_with_dt(scene: &mut SceneGraph, dt: f32) {
    let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    let mut animated_ids: Vec<EntityId> = scene
        .nodes()
        .iter()
        .filter_map(|(&id, node)| {
            if node.animator.is_some() {
                Some(id)
            } else {
                None
            }
        })
        .collect();
    animated_ids.sort();

    for id in animated_ids {
        if dt > 0.0 {
            let clip_info = scene.get(id).and_then(|n| {
                let a = n.animator.as_ref()?;
                let cid = *a.clip_ids.get(a.current_clip)?;
                let c = scene.get_clip(cid)?;
                Some((c.duration, c.looping))
            });
            if let Some((dur, looping)) = clip_info {
                if let Some(anim) = scene.get_mut(id).and_then(|n| n.animator.as_mut()) {
                    if anim.playing {
                        anim.time += dt * anim.speed.max(0.0);
                        if dur > 0.0 {
                            anim.time = if looping {
                                anim.time.rem_euclid(dur)
                            } else {
                                anim.time.clamp(0.0, dur)
                            };
                        }
                    }
                }
            }
        }
        evaluate_and_apply_animator(scene, id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use animation::{compute_skin_matrices, evaluate_clip};
    use engine_core::{LightKind, MeshData, Skeleton, Transform};
    use glam::Mat4;

    fn verify_skinned_mesh(mesh: &MeshData, joint_count: usize, check_weights: bool) {
        assert!(!mesh.vertices.is_empty(), "{} has no vertices", mesh.name);
        assert!(!mesh.indices.is_empty(), "{} has no indices", mesh.name);
        assert_eq!(mesh.indices.len() % 3, 0, "{} indices not multiple of 3", mesh.name);
        assert!(mesh.aabb.is_valid(), "{} invalid AABB", mesh.name);

        let vcount = mesh.vertices.len() as u32;
        for &idx in &mesh.indices {
            assert!(idx < vcount, "{} index {idx} out of bounds ({vcount})", mesh.name);
        }

        for (i, v) in mesh.vertices.iter().enumerate() {
            let p = Vec3::from_array(v.position);
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            let uv = glam::Vec2::from_array(v.uv);

            assert!(p.is_finite(), "{} v{i} pos non-finite", mesh.name);
            assert!(n.is_finite(), "{} v{i} norm non-finite", mesh.name);
            assert!(t.is_finite(), "{} v{i} tan non-finite", mesh.name);
            assert!(uv.is_finite(), "{} v{i} uv non-finite", mesh.name);
            assert!(
                (n.length() - 1.0).abs() < 1e-3,
                "{} v{i} normal length {}",
                mesh.name,
                n.length()
            );
            assert!(
                (t.length() - 1.0).abs() < 1e-3,
                "{} v{i} tangent length {}",
                mesh.name,
                t.length()
            );
            assert!(n.dot(t).abs() < 1e-3, "{} v{i} tangent not orthogonal", mesh.name);
            assert!(
                v.tangent[3] == 1.0 || v.tangent[3] == -1.0,
                "{} v{i} invalid handedness",
                mesh.name
            );
            assert!(
                p.x >= mesh.aabb.min.x - 1e-4
                    && p.y >= mesh.aabb.min.y - 1e-4
                    && p.z >= mesh.aabb.min.z - 1e-4
                    && p.x <= mesh.aabb.max.x + 1e-4
                    && p.y <= mesh.aabb.max.y + 1e-4
                    && p.z <= mesh.aabb.max.z + 1e-4,
                "{} v{i} outside AABB",
                mesh.name
            );
        }

        // Check outward triangle winding vs vertex normals and non-degenerate area.
        let (tris, _) = mesh.indices.as_chunks::<3>();
        for &tri in tris {
            let v0 = &mesh.vertices[tri[0] as usize];
            let v1 = &mesh.vertices[tri[1] as usize];
            let v2 = &mesh.vertices[tri[2] as usize];
            let p0 = Vec3::from_array(v0.position);
            let p1 = Vec3::from_array(v1.position);
            let p2 = Vec3::from_array(v2.position);
            let face_n = (p1 - p0).cross(p2 - p0);
            assert!(
                face_n.length_squared() > 1e-12,
                "{} degenerate triangle {:?}",
                mesh.name,
                tri
            );
            let avg_n = Vec3::from_array(v0.normal)
                + Vec3::from_array(v1.normal)
                + Vec3::from_array(v2.normal);
            assert!(
                face_n.dot(avg_n) > 0.0,
                "{} inverted winding on triangle {:?}",
                mesh.name,
                tri
            );
        }

        if check_weights {
            let skin = mesh.skin.as_ref().expect("character submesh must have skin weights");
            assert_eq!(skin.len(), mesh.vertices.len());
            for (i, sw) in skin.iter().enumerate() {
                let mut sum = 0.0_f32;
                for k in 0..4 {
                    assert!(sw.weights[k].is_finite() && sw.weights[k] >= 0.0);
                    if sw.weights[k] > 0.0 {
                        assert!(
                            (sw.joints[k] as usize) < joint_count,
                            "{} v{i} joint {} out of range ({joint_count})",
                            mesh.name,
                            sw.joints[k]
                        );
                    }
                    sum += sw.weights[k];
                }
                assert!(
                    (sum - 1.0).abs() < 1e-4,
                    "{} v{i} skin weights sum to {sum}",
                    mesh.name
                );
            }
        }
    }

    fn verify_skeleton_hierarchy(skel: &Skeleton) {
        assert_eq!(skel.joints.len(), bone::BONE_COUNT);
        for (idx, joint) in skel.joints.iter().enumerate() {
            if let Some(p) = joint.parent {
                assert!(p < idx, "joint {idx} ({}) has parent {p} >= idx", joint.name);
            } else {
                assert_eq!(idx, 0, "only root joint should have parent None");
            }
        }

        // Rest pose skin matrices must equal identity
        let rest_poses: Vec<Transform> = skel.joints.iter().map(|j| j.rest_local).collect();
        let mats = compute_skin_matrices(skel, &rest_poses);
        for (i, m) in mats.iter().enumerate() {
            assert!(
                (*m - Mat4::IDENTITY).abs_diff_eq(Mat4::ZERO, 1e-5),
                "joint {i} bind matrix not identity in rest pose"
            );
        }
    }

    #[test]
    fn aegis_and_lyra_spawn_with_valid_rigs_materials_and_meshes() {
        let mut scene = SceneGraph::new();
        let (aegis_id, lyra_id) = spawn_both_characters(&mut scene);

        assert_eq!(active_character_entity(&scene), Some(aegis_id));
        assert_ne!(aegis_id, lyra_id);

        for (char_id, expected_id, min_parts) in [(aegis_id, "aegis", 4usize), (lyra_id, "lyra", 7usize)]
        {
            let node = scene.get(char_id).unwrap();
            assert_eq!(node.character.as_ref().unwrap().character_id, expected_id);
            let anim = node.animator.as_ref().unwrap();
            assert_eq!(anim.clip_ids.len(), 5);
            let skel = scene.get_skeleton(anim.skeleton_id).unwrap();
            verify_skeleton_hierarchy(skel);

            let children = scene.descendants(char_id);
            let mut mesh_part_count = 0usize;
            for cid in children {
                let cnode = scene.get(cid).unwrap();
                if let Some(mr) = cnode.mesh_renderer {
                    mesh_part_count += 1;
                    let rest = scene.get_mesh(mr.mesh_id).unwrap();
                    verify_skinned_mesh(rest, skel.joints.len(), true);
                    let dyn_id = mr.dynamic_mesh.expect("submesh needs dynamic_mesh");
                    let dyn_mesh = scene.get_mesh(dyn_id).unwrap();
                    verify_skinned_mesh(dyn_mesh, skel.joints.len(), true);
                    assert!(scene.get_material(mr.material_id).is_some());
                }
            }
            assert!(mesh_part_count >= min_parts);
        }

        // Verify Lyra has her refractive glass lantern + amber crystal + Point light
        let lyra_desc = scene.descendants(lyra_id);
        let light_node = lyra_desc
            .iter()
            .filter_map(|&id| scene.get(id))
            .find(|n| n.light.is_some())
            .expect("Lyra must have attached Point light");
        assert_eq!(light_node.light.unwrap().kind, LightKind::Point);

        let glass_node = lyra_desc
            .iter()
            .filter_map(|&id| scene.get(id))
            .find(|n| n.name == "Lyra_ArcaneGlass")
            .expect("Lyra must have Arcane Glass node");
        let glass_mat = scene
            .get_material(glass_node.mesh_renderer.unwrap().material_id)
            .unwrap();
        assert!((glass_mat.transmission - 0.92).abs() < 1e-4);
        assert!((glass_mat.ior - 1.52).abs() < 1e-4);
        assert!(glass_mat.roughness < 0.06);
    }

    #[test]
    fn running_all_clips_and_locomotion_produces_valid_bounded_skinned_meshes() {
        let mut scene = SceneGraph::new();
        let (aegis_id, lyra_id) = spawn_both_characters(&mut scene);

        // Test every clip at multiple timestamps for both characters
        for char_id in [aegis_id, lyra_id] {
            let anim = scene.get(char_id).unwrap().animator.clone().unwrap();
            let skel = scene.get_skeleton(anim.skeleton_id).unwrap().clone();
            for (clip_idx, &clip_id) in anim.clip_ids.iter().enumerate() {
                let clip = scene.get_clip(clip_id).unwrap().clone();
                for frac in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
                    let poses = evaluate_clip(&clip, &skel, clip.duration * frac);
                    let mats = compute_skin_matrices(&skel, &poses);
                    assert_eq!(mats.len(), bone::BONE_COUNT);

                    if let Some(a) = scene.get_mut(char_id).and_then(|n| n.animator.as_mut()) {
                        a.current_clip = clip_idx;
                        a.time = clip.duration * frac;
                    }
                    evaluate_and_apply_animator(&mut scene, char_id);

                    for child_id in scene.descendants(char_id) {
                        if let Some(mr) = scene.get(child_id).and_then(|n| n.mesh_renderer) {
                            let dyn_mesh = scene.get_mesh(mr.dynamic_mesh.unwrap()).unwrap();
                            // Verify finite bounded deformed vertices and valid AABB
                            assert!(dyn_mesh.aabb.is_valid());
                            assert!(dyn_mesh.aabb.extents().length() < 5.0);
                            for v in &dyn_mesh.vertices {
                                assert!(Vec3::from_array(v.position).is_finite());
                                assert!(Vec3::from_array(v.normal).is_finite());
                            }
                        }
                    }
                }
            }
        }

        // Exercise full ThirdPersonAnimController + update_all_character_meshes
        let mut ctrl = ThirdPersonAnimController::new();
        let mut footsteps = 0usize;
        for _ in 0..30 {
            if update_character_animation(&mut scene, aegis_id, 4.8, true, 0.0, &mut ctrl, 0.05) {
                footsteps += 1;
            }
        }
        assert_eq!(ctrl.current_state, LocomotionState::Walk);
        assert!(footsteps >= 2);

        update_all_character_meshes_with_dt(&mut scene, 0.05);
        // Verify Lyra's meshes remain valid & bounded after update_all_character_meshes
        for child_id in scene.descendants(lyra_id) {
            if let Some(mr) = scene.get(child_id).and_then(|n| n.mesh_renderer) {
                let dyn_mesh = scene.get_mesh(mr.dynamic_mesh.unwrap()).unwrap();
                verify_skinned_mesh(dyn_mesh, bone::BONE_COUNT, false);
            }
        }
    }

    #[test]
    fn anatomical_stride_directions_and_grounded_heights() {
        let mut scene = SceneGraph::new();
        let (aegis_id, lyra_id) = spawn_both_characters(&mut scene);

        // Verify feet rest at y = 0 in bind pose
        let aegis_armor = scene
            .descendants(aegis_id)
            .into_iter()
            .find_map(|id| {
                let n = scene.get(id)?;
                (n.name == "Aegis_Armor").then(|| n.mesh_renderer.unwrap().mesh_id)
            })
            .unwrap();
        let aegis_aabb = scene.get_mesh(aegis_armor).unwrap().aabb;
        assert!(aegis_aabb.min.y.abs() < 1e-3, "Aegis boot sole should rest at y=0, got {}", aegis_aabb.min.y);
        assert!(aegis_aabb.max.y > 1.70 && aegis_aabb.max.y < 1.90);

        let lyra_leather = scene
            .descendants(lyra_id)
            .into_iter()
            .find_map(|id| {
                let n = scene.get(id)?;
                (n.name == "Lyra_Leather").then(|| n.mesh_renderer.unwrap().mesh_id)
            })
            .unwrap();
        let lyra_aabb = scene.get_mesh(lyra_leather).unwrap().aabb;
        assert!(lyra_aabb.min.y.abs() < 1e-3, "Lyra boot sole should rest at y=0, got {}", lyra_aabb.min.y);

        // Check Walk clip joint world Z positions:
        // At phase 0.0, Left Foot is forward (-Z) relative to Right Foot (+Z).
        // At phase 0.5, Right Foot is forward (-Z) relative to Left Foot (+Z).
        let aegis_anim = scene.get(aegis_id).unwrap().animator.clone().unwrap();
        let skel = scene.get_skeleton(aegis_anim.skeleton_id).unwrap();
        let walk_clip = scene.get_clip(aegis_anim.clip_ids[LocomotionState::Walk.clip_index()]).unwrap();

        let world_joint_pos = |poses: &[Transform], joint_idx: usize| -> Vec3 {
            let mats = compute_skin_matrices(skel, poses);
            let bind_pos = RigProportions::aegis().positions[joint_idx];
            mats[joint_idx].transform_point3(bind_pos)
        };

        let poses_0 = evaluate_clip(walk_clip, skel, 0.0);
        let l_foot_0 = world_joint_pos(&poses_0, bone::L_FOOT);
        let r_foot_0 = world_joint_pos(&poses_0, bone::R_FOOT);
        assert!(
            l_foot_0.z < r_foot_0.z - 0.2,
            "at phase 0.0 L_Foot ({l_foot_0:?}) should be forward (-Z) of R_Foot ({r_foot_0:?})"
        );

        let poses_half = evaluate_clip(walk_clip, skel, walk_clip.duration * 0.5);
        let l_foot_half = world_joint_pos(&poses_half, bone::L_FOOT);
        let r_foot_half = world_joint_pos(&poses_half, bone::R_FOOT);
        assert!(
            r_foot_half.z < l_foot_half.z - 0.2,
            "at phase 0.5 R_Foot ({r_foot_half:?}) should be forward (-Z) of L_Foot ({l_foot_half:?})"
        );
    }

    #[test]
    fn marco_spawns_with_valid_rig_powerup_forms_and_grounded_boots() {
        let mut scene = SceneGraph::new();
        let marco_id = spawn_marco(&mut scene, Vec3::ZERO, true);
        let node = scene.get(marco_id).expect("Marco root must exist");
        assert_eq!(node.character.as_ref().unwrap().character_id, "marco");
        assert!(node.character.as_ref().unwrap().active);

        let descendants = scene.descendants(marco_id);
        assert_eq!(descendants.len(), 8);

        for &cid in &descendants {
            let mr = scene.get(cid).unwrap().mesh_renderer.unwrap();
            let mesh = scene.get_mesh(mr.mesh_id).unwrap();
            assert!(!mesh.vertices.is_empty());
            let skin = mesh.skin.as_ref().unwrap();
            for sw in skin {
                let sum: f32 = sw.weights.iter().sum();
                assert!((sum - 1.0).abs() < 1e-3);
            }
        }

        // Verify boot sole rests at y=0
        let boots_mesh = descendants
            .iter()
            .find_map(|&cid| {
                let n = scene.get(cid)?;
                (n.name == "Marco_Boots").then(|| n.mesh_renderer.unwrap().mesh_id)
            })
            .unwrap();
        let boot_aabb = scene.get_mesh(boots_mesh).unwrap().aabb;
        assert!(boot_aabb.min.y.abs() < 1e-3, "Marco boots at y=0, got {}", boot_aabb.min.y);

        // Verify all 4 power-up visual forms update scale and materials cleanly
        for (form, expected_scale) in [
            (PowerUpVisualForm::Normal, 1.0_f32),
            (PowerUpVisualForm::Super, 1.18),
            (PowerUpVisualForm::Fire, 1.18),
            (PowerUpVisualForm::BellCat, 1.18),
        ] {
            apply_marco_powerup_visual(&mut scene, marco_id, form);
            let s = scene.get(marco_id).unwrap().local_transform.scale.x;
            assert!((s - expected_scale).abs() < 1e-4);
        }

        update_all_character_meshes_with_dt(&mut scene, 0.25);
        for &cid in &descendants {
            let dyn_id = scene.get(cid).unwrap().mesh_renderer.unwrap().dynamic_mesh.unwrap();
            let m = scene.get_mesh(dyn_id).unwrap();
            assert!(m.aabb.is_valid());
        }
    }
}
