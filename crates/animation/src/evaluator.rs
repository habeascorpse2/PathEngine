//! Skeletal clip evaluation, pose blending, skin matrix computation, and CPU Linear Blend Skinning.

use engine_core::{
    AnimationClip, Interpolation, KeyframeTrack, MeshData, Skeleton, Transform, Vertex,
};
use glam::{Mat3, Mat4, Quat, Vec3};

/// Wraps or clamps `time` into `[0, clip.duration]` according to `clip.looping`.
#[inline]
pub fn normalize_clip_time(clip: &AnimationClip, time: f32) -> f32 {
    if !time.is_finite() || clip.duration <= 0.0 || !clip.duration.is_finite() {
        return 0.0;
    }
    if clip.looping {
        time.rem_euclid(clip.duration)
    } else {
        time.clamp(0.0, clip.duration)
    }
}

/// Finds the keyframe segment `(i0, i1, alpha)` for `time` inside sorted `times`.
fn find_keyframe_segment(times: &[f32], time: f32) -> (usize, usize, f32) {
    debug_assert!(!times.is_empty());
    let n = times.len();
    if n == 1 || time <= times[0] {
        return (0, 0, 0.0);
    }
    if time >= times[n - 1] {
        return (n - 1, n - 1, 0.0);
    }

    // `partition_point` finds first index where `times[idx] > time`.
    let upper = times.partition_point(|&t| t <= time).clamp(1, n - 1);
    let i0 = upper - 1;
    let i1 = upper;
    let dt = times[i1] - times[i0];
    let alpha = if dt > 1e-6 {
        ((time - times[i0]) / dt).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (i0, i1, alpha)
}

fn sample_vec3_track(track: &KeyframeTrack<Vec3>, time: f32) -> Option<Vec3> {
    let n = track.times.len().min(track.values.len());
    if n == 0 {
        return None;
    }
    let (i0, i1, alpha) = find_keyframe_segment(&track.times[..n], time);
    if i0 == i1 || track.interpolation == Interpolation::Step {
        Some(track.values[i0])
    } else {
        Some(track.values[i0].lerp(track.values[i1], alpha))
    }
}

fn sample_quat_track(track: &KeyframeTrack<Quat>, time: f32) -> Option<Quat> {
    let n = track.times.len().min(track.values.len());
    if n == 0 {
        return None;
    }
    let (i0, i1, alpha) = find_keyframe_segment(&track.times[..n], time);
    let q0 = track.values[i0].normalize();
    if i0 == i1 || track.interpolation == Interpolation::Step {
        return Some(q0);
    }
    let mut q1 = track.values[i1].normalize();
    // Enforce shortest-arc slerp across antipodal quaternions.
    if q0.dot(q1) < 0.0 {
        q1 = -q1;
    }
    Some(q0.slerp(q1, alpha).normalize())
}

/// Evaluates `clip` on `skeleton` at `time`, returning local joint [`Transform`]s.
///
/// Joints without animation channels retain their `rest_local` transforms.
pub fn evaluate_clip(clip: &AnimationClip, skeleton: &Skeleton, time: f32) -> Vec<Transform> {
    let mut poses: Vec<Transform> = skeleton.joints.iter().map(|j| j.rest_local).collect();
    let t = normalize_clip_time(clip, time);

    for channel in &clip.channels {
        let Some(pose) = poses.get_mut(channel.joint_index) else {
            continue;
        };
        if let Some(ref track) = channel.translation {
            if let Some(v) = sample_vec3_track(track, t) {
                pose.position = v;
            }
        }
        if let Some(ref track) = channel.rotation {
            if let Some(q) = sample_quat_track(track, t) {
                pose.rotation = q;
            }
        }
        if let Some(ref track) = channel.scale {
            if let Some(s) = sample_vec3_track(track, t) {
                pose.scale = s;
            }
        }
    }

    poses
}

/// Smoothly crossfades two local-space joint pose slices (`alpha = 0` -> `pose_a`, `1` -> `pose_b`).
pub fn blend_poses(pose_a: &[Transform], pose_b: &[Transform], alpha: f32) -> Vec<Transform> {
    let a = alpha.clamp(0.0, 1.0);
    let count = pose_a.len().max(pose_b.len());
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        match (pose_a.get(i), pose_b.get(i)) {
            (Some(ta), Some(tb)) => {
                let ra = ta.rotation.normalize();
                let mut rb = tb.rotation.normalize();
                if ra.dot(rb) < 0.0 {
                    rb = -rb;
                }
                out.push(Transform {
                    position: ta.position.lerp(tb.position, a),
                    rotation: ra.slerp(rb, a).normalize(),
                    scale: ta.scale.lerp(tb.scale, a),
                });
            }
            (Some(ta), None) => out.push(*ta),
            (None, Some(tb)) => out.push(*tb),
            (None, None) => {}
        }
    }

    out
}

fn resolve_joint_world(
    idx: usize,
    skeleton: &Skeleton,
    local_poses: &[Transform],
    world_mats: &mut [Mat4],
    visit_state: &mut [u8],
) -> Mat4 {
    match visit_state[idx] {
        2 => return world_mats[idx],
        1 => return Mat4::IDENTITY, // Cycle guard
        _ => {}
    }
    visit_state[idx] = 1;

    let joint = &skeleton.joints[idx];
    let local_mat = local_poses
        .get(idx)
        .copied()
        .unwrap_or(joint.rest_local)
        .to_matrix();

    let world = match joint.parent {
        Some(p) if p < skeleton.joints.len() && p != idx => {
            let parent_world =
                resolve_joint_world(p, skeleton, local_poses, world_mats, visit_state);
            parent_world * local_mat
        }
        _ => local_mat,
    };

    world_mats[idx] = world;
    visit_state[idx] = 2;
    world
}

/// Computes entity-local joint world matrices (without multiplying by `inverse_bind_matrix`).
pub fn compute_joint_world_matrices(skeleton: &Skeleton, local_poses: &[Transform]) -> Vec<Mat4> {
    let n = skeleton.joints.len();
    if n == 0 {
        return Vec::new();
    }

    let mut world_mats = vec![Mat4::IDENTITY; n];
    let mut visit_state = vec![0u8; n];

    for i in 0..n {
        if visit_state[i] == 0 {
            let joint = &skeleton.joints[i];
            let local_mat = local_poses
                .get(i)
                .copied()
                .unwrap_or(joint.rest_local)
                .to_matrix();

            match joint.parent {
                None => {
                    world_mats[i] = local_mat;
                    visit_state[i] = 2;
                }
                Some(p) if p < i && visit_state[p] == 2 => {
                    world_mats[i] = world_mats[p] * local_mat;
                    visit_state[i] = 2;
                }
                _ => {
                    resolve_joint_world(i, skeleton, local_poses, &mut world_mats, &mut visit_state);
                }
            }
        }
    }

    world_mats
}

/// Propagates parent-to-child joint transforms and multiplies each by `joint.inverse_bind_matrix`.
pub fn compute_skin_matrices(skeleton: &Skeleton, local_poses: &[Transform]) -> Vec<Mat4> {
    let world_mats = compute_joint_world_matrices(skeleton, local_poses);
    let mut skin_mats = Vec::with_capacity(world_mats.len());
    for (world, joint) in world_mats.into_iter().zip(&skeleton.joints) {
        skin_mats.push(world * joint.inverse_bind_matrix);
    }
    skin_mats
}

/// Applies CPU Linear Blend Skinning from `rest_mesh` using `skin_matrices` into `out_mesh`,
/// safely normalizing normals/tangents and updating `out_mesh.aabb`.
pub fn skin_mesh(rest_mesh: &MeshData, skin_matrices: &[Mat4], out_mesh: &mut MeshData) {
    if out_mesh.vertices.len() != rest_mesh.vertices.len() {
        out_mesh.vertices.clone_from(&rest_mesh.vertices);
    }
    if out_mesh.indices.len() != rest_mesh.indices.len() {
        out_mesh.indices.clone_from(&rest_mesh.indices);
    }

    let Some(skin) = rest_mesh.skin.as_ref() else {
        out_mesh.vertices.clone_from(&rest_mesh.vertices);
        out_mesh.recompute_aabb();
        return;
    };

    if skin.len() != rest_mesh.vertices.len() || skin_matrices.is_empty() {
        out_mesh.vertices.clone_from(&rest_mesh.vertices);
        out_mesh.recompute_aabb();
        return;
    }

    let joint_count = skin_matrices.len();

    for ((src, sw), dst) in rest_mesh
        .vertices
        .iter()
        .zip(skin.iter())
        .zip(out_mesh.vertices.iter_mut())
    {
        let mut blended = Mat4::ZERO;
        let mut weight_sum = 0.0_f32;

        for k in 0..4 {
            let w = sw.weights[k];
            if w <= 0.0 || !w.is_finite() {
                continue;
            }
            let j = sw.joints[k] as usize;
            if j < joint_count {
                blended += skin_matrices[j] * w;
                weight_sum += w;
            }
        }

        let skin_mat = if weight_sum > 1e-6 {
            if (weight_sum - 1.0).abs() > 1e-4 {
                blended * (1.0 / weight_sum)
            } else {
                blended
            }
        } else {
            Mat4::IDENTITY
        };

        let pos = skin_mat.transform_point3(Vec3::from_array(src.position));

        let mat3 = Mat3::from_mat4(skin_mat);
        let raw_n = mat3 * Vec3::from_array(src.normal);
        let n = raw_n.normalize_or(Vec3::from_array(src.normal).normalize_or(Vec3::Y));

        let raw_t = mat3 * Vec3::new(src.tangent[0], src.tangent[1], src.tangent[2]);
        let mut t = (raw_t - n * n.dot(raw_t)).normalize_or_zero();
        if t.length_squared() < 1e-8 {
            let helper = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            t = n.cross(helper).normalize();
        }

        let handedness = if src.tangent[3] < 0.0 { -1.0 } else { 1.0 };

        *dst = Vertex {
            position: pos.to_array(),
            normal: n.to_array(),
            tangent: [t.x, t.y, t.z, handedness],
            uv: src.uv,
        };
    }

    out_mesh.recompute_aabb();
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{Aabb, Joint, JointChannel, SkinWeights};
    use std::f32::consts::{FRAC_PI_2, PI};

    fn assert_vec3_near(a: Vec3, b: Vec3, eps: f32) {
        assert!(
            (a - b).length() < eps,
            "expected {b:?}, got {a:?} (diff={})",
            (a - b).length()
        );
    }

    fn make_two_bone_skeleton() -> Skeleton {
        let j0_rest = Transform::IDENTITY;
        let j1_rest = Transform::from_position(Vec3::new(0.0, 2.0, 0.0));
        let j1_world = j0_rest.to_matrix() * j1_rest.to_matrix();
        Skeleton {
            name: "TwoBone".to_string(),
            joints: vec![
                Joint {
                    name: "Root".to_string(),
                    parent: None,
                    inverse_bind_matrix: j0_rest.to_matrix().inverse(),
                    rest_local: j0_rest,
                },
                Joint {
                    name: "Child".to_string(),
                    parent: Some(0),
                    inverse_bind_matrix: j1_world.inverse(),
                    rest_local: j1_rest,
                },
            ],
        }
    }

    #[test]
    fn evaluate_clip_looping_clamping_and_step() {
        let skel = make_two_bone_skeleton();
        let clip = AnimationClip {
            name: "Move".to_string(),
            duration: 2.0,
            looping: true,
            channels: vec![
                JointChannel {
                    joint_index: 0,
                    translation: Some(KeyframeTrack {
                        times: vec![0.0, 2.0],
                        values: vec![Vec3::ZERO, Vec3::new(4.0, 0.0, 0.0)],
                        interpolation: Interpolation::Linear,
                    }),
                    rotation: Some(KeyframeTrack {
                        times: vec![0.0, 2.0],
                        values: vec![Quat::IDENTITY, Quat::from_rotation_y(FRAC_PI_2)],
                        interpolation: Interpolation::Linear,
                    }),
                    scale: Some(KeyframeTrack {
                        times: vec![0.0, 1.0, 2.0],
                        values: vec![Vec3::ONE, Vec3::splat(3.0), Vec3::ONE],
                        interpolation: Interpolation::Step,
                    }),
                },
            ],
        };

        // At t = 3.0 (wraps to 1.0 when looping)
        let poses = evaluate_clip(&clip, &skel, 3.0);
        assert_vec3_near(poses[0].position, Vec3::new(2.0, 0.0, 0.0), 1e-5);
        assert!((poses[0].rotation.dot(Quat::from_rotation_y(FRAC_PI_2 * 0.5)).abs() - 1.0).abs() < 1e-5);
        // Step at t = 1.0 hits value[1]
        assert_vec3_near(poses[0].scale, Vec3::splat(3.0), 1e-5);
        // Joint 1 without channel keeps rest_local
        assert_vec3_near(poses[1].position, Vec3::new(0.0, 2.0, 0.0), 1e-5);

        // Non-looping clamps at duration and 0
        let mut clamped_clip = clip.clone();
        clamped_clip.looping = false;
        let end_poses = evaluate_clip(&clamped_clip, &skel, 5.0);
        assert_vec3_near(end_poses[0].position, Vec3::new(4.0, 0.0, 0.0), 1e-5);
        let neg_poses = evaluate_clip(&clamped_clip, &skel, -1.0);
        assert_vec3_near(neg_poses[0].position, Vec3::ZERO, 1e-5);
    }

    #[test]
    fn blend_poses_handles_antipodal_quaternions() {
        let a = vec![Transform::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE)];
        let b = vec![Transform::from_trs(
            Vec3::new(2.0, 4.0, 0.0),
            -Quat::from_rotation_y(FRAC_PI_2),
            Vec3::splat(3.0),
        )];

        let mid = blend_poses(&a, &b, 0.5);
        assert_vec3_near(mid[0].position, Vec3::new(1.0, 2.0, 0.0), 1e-5);
        assert_vec3_near(mid[0].scale, Vec3::splat(2.0), 1e-5);
        let expected_rot = Quat::from_rotation_y(FRAC_PI_2 * 0.5);
        assert!((mid[0].rotation.dot(expected_rot).abs() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn compute_skin_matrices_and_skin_mesh_accuracy() {
        let skel = make_two_bone_skeleton();

        // Bind pose should produce identity skin matrices.
        let rest_poses: Vec<Transform> = skel.joints.iter().map(|j| j.rest_local).collect();
        let bind_mats = compute_skin_matrices(&skel, &rest_poses);
        for m in &bind_mats {
            assert!((*m - Mat4::IDENTITY).abs_diff_eq(Mat4::ZERO, 1e-5));
        }

        // Rotate child joint by +90 deg around Z at (0, 2, 0).
        // A vertex at (0, 3, 0) bound 100% to Child is at local (0, 1, 0) relative to Child,
        // so +90 deg around Z sends (0, 1, 0) -> (-1, 0, 0), giving world (-1, 2, 0).
        let mut posed = rest_poses.clone();
        posed[1].rotation = Quat::from_rotation_z(FRAC_PI_2);
        let skin_mats = compute_skin_matrices(&skel, &posed);

        let rest_mesh = MeshData {
            name: "Arm".to_string(),
            vertices: vec![
                Vertex {
                    position: [0.0, 3.0, 0.0],
                    normal: [1.0, 0.0, 0.0],
                    tangent: [0.0, 0.0, 1.0, 1.0],
                    uv: [0.5, 0.5],
                },
                Vertex {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, -1.0],
                    uv: [0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 0],
            skin: Some(vec![
                SkinWeights {
                    joints: [1, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                SkinWeights {
                    joints: [0, 1, 0, 0],
                    weights: [0.5, 0.5, 0.0, 0.0],
                },
            ]),
            aabb: Aabb::empty(),
        };

        let mut out_mesh = rest_mesh.clone();
        skin_mesh(&rest_mesh, &skin_mats, &mut out_mesh);

        // Vertex 0: bound 100% to joint 1 -> (-1, 2, 0), normal rotated +90Z -> (0, 1, 0)
        assert_vec3_near(
            Vec3::from_array(out_mesh.vertices[0].position),
            Vec3::new(-1.0, 2.0, 0.0),
            1e-5,
        );
        assert_vec3_near(
            Vec3::from_array(out_mesh.vertices[0].normal),
            Vec3::Y,
            1e-5,
        );
        let t0 = Vec3::new(
            out_mesh.vertices[0].tangent[0],
            out_mesh.vertices[0].tangent[1],
            out_mesh.vertices[0].tangent[2],
        );
        assert!((t0.length() - 1.0).abs() < 1e-5);
        assert!(Vec3::from_array(out_mesh.vertices[0].normal).dot(t0).abs() < 1e-5);
        assert_eq!(out_mesh.vertices[0].tangent[3], 1.0);

        // Vertex 1: 50% joint 0 (identity -> (0,1,0)) + 50% joint 1 (+90Z around (0,2,0): (0,1,0)->(1,2,0))
        // Average = (0.5, 1.5, 0)
        assert_vec3_near(
            Vec3::from_array(out_mesh.vertices[1].position),
            Vec3::new(0.5, 1.5, 0.0),
            1e-5,
        );
        assert_eq!(out_mesh.vertices[1].tangent[3], -1.0);
        assert!(out_mesh.aabb.is_valid());
    }

    #[test]
    fn unsorted_joint_hierarchy_computes_correctly() {
        let j0_local = Transform::from_position(Vec3::new(0.0, 1.0, 0.0));
        let j1_local = Transform::from_rotation_y_pos();
        let skel = Skeleton {
            name: "Unsorted".to_string(),
            joints: vec![
                Joint {
                    name: "ChildFirst".to_string(),
                    parent: Some(1),
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_local: j0_local,
                },
                Joint {
                    name: "ParentSecond".to_string(),
                    parent: None,
                    inverse_bind_matrix: Mat4::IDENTITY,
                    rest_local: j1_local,
                },
            ],
        };
        let mats = compute_skin_matrices(&skel, &[j0_local, j1_local]);
        let expected_child = j1_local.to_matrix() * j0_local.to_matrix();
        assert!((mats[0] - expected_child).abs_diff_eq(Mat4::ZERO, 1e-5));

        let world_mats = compute_joint_world_matrices(&skel, &[j0_local, j1_local]);
        assert!((world_mats[0] - expected_child).abs_diff_eq(Mat4::ZERO, 1e-5));
        assert!((world_mats[1] - j1_local.to_matrix()).abs_diff_eq(Mat4::ZERO, 1e-5));
        let _ = PI;
    }

    trait HelperRot {
        fn from_rotation_y_pos() -> Self;
    }
    impl HelperRot for Transform {
        fn from_rotation_y_pos() -> Self {
            Transform::from_trs(Vec3::new(2.0, 0.0, 0.0), Quat::from_rotation_y(FRAC_PI_2), Vec3::ONE)
        }
    }
}
