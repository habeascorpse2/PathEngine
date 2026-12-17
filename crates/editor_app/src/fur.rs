//! Procedural Hair / Fur generator with world-space gravity, configurable strand length/thickness,
//! and multi-frequency wind + motion-lag animation across both Editor Raster and Play Path Tracer.

use std::collections::HashMap;
use std::f32::consts::TAU;

use engine_core::{Aabb, DisneyMaterial, EntityId, MaterialId, MeshData, MeshId, Transform, Vertex};
use glam::Vec3;
use scene::{FurComp, MeshRendererComp, SceneGraph};

use crate::engine_state::EngineState;

#[derive(Debug, Clone)]
struct FurRootSample {
    pos: Vec3,
    normal: Vec3,
    tangent: Vec3,
    seed: f32,
    length_jitter: f32,
}

#[derive(Debug, Clone)]
struct CachedFurEntity {
    child_entity: EntityId,
    mesh_id: MeshId,
    material_id: MaterialId,
    source_mesh_id: MeshId,
    strand_count: u32,
    segments: u8,
    randomness: f32,
    roots: Vec<FurRootSample>,
    prev_world_pos: Vec3,
    inertia_offset: Vec3,
}

/// Persistent runtime cache for active procedural fur systems.
#[derive(Debug, Default)]
pub struct FurRuntimeState {
    cached: HashMap<EntityId, CachedFurEntity>,
}

impl FurRuntimeState {
    pub fn clear(&mut self) {
        self.cached.clear();
    }
}

/// Deterministic LCG pseudo-random helper in `[0.0, 1.0)`.
#[inline]
fn next_rand(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    bits.clamp(0.0, 0.999_999)
}

fn sample_mesh_roots(mesh: &MeshData, strand_count: u32, randomness: f32, seed: u64) -> Vec<FurRootSample> {
    let tri_count = mesh.indices.len() / 3;
    if tri_count == 0 || strand_count == 0 {
        return Vec::new();
    }

    let mut cdf = Vec::with_capacity(tri_count);
    let mut total_area = 0.0_f32;
    for t in 0..tri_count {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let p0 = mesh.vertices.get(i0).map(|v| Vec3::from_array(v.position)).unwrap_or(Vec3::ZERO);
        let p1 = mesh.vertices.get(i1).map(|v| Vec3::from_array(v.position)).unwrap_or(Vec3::ZERO);
        let p2 = mesh.vertices.get(i2).map(|v| Vec3::from_array(v.position)).unwrap_or(Vec3::ZERO);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        total_area += area.max(1e-6);
        cdf.push(total_area);
    }

    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let count = strand_count.clamp(16, 4000) as usize;
    let mut roots = Vec::with_capacity(count);

    for _ in 0..count {
        let target = next_rand(&mut rng) * total_area;
        let tri_idx = cdf
            .partition_point(|&a| a < target)
            .min(tri_count - 1);

        let i0 = mesh.indices[tri_idx * 3] as usize;
        let i1 = mesh.indices[tri_idx * 3 + 1] as usize;
        let i2 = mesh.indices[tri_idx * 3 + 2] as usize;
        let (Some(v0), Some(v1), Some(v2)) = (mesh.vertices.get(i0), mesh.vertices.get(i1), mesh.vertices.get(i2)) else {
            continue;
        };

        let r1 = next_rand(&mut rng).sqrt();
        let r2 = next_rand(&mut rng);
        let w0 = 1.0 - r1;
        let w1 = r1 * (1.0 - r2);
        let w2 = r1 * r2;

        let pos = Vec3::from_array(v0.position) * w0
            + Vec3::from_array(v1.position) * w1
            + Vec3::from_array(v2.position) * w2;
        let norm = (Vec3::from_array(v0.normal) * w0
            + Vec3::from_array(v1.normal) * w1
            + Vec3::from_array(v2.normal) * w2)
            .normalize_or(Vec3::Y);

        let fallback_t = if norm.abs_diff_eq(Vec3::Y, 0.05) || norm.abs_diff_eq(Vec3::NEG_Y, 0.05) {
            Vec3::X
        } else {
            Vec3::Y
        };
        let base_tangent = norm.cross(fallback_t).normalize_or(Vec3::X);
        let bitangent = norm.cross(base_tangent).normalize_or(Vec3::Z);
        let angle = next_rand(&mut rng) * TAU;
        let jitter_tangent = (base_tangent * angle.cos() + bitangent * angle.sin()).normalize_or(Vec3::X);

        let j_amt = randomness.clamp(0.0, 1.0);
        let dir_jitter = (norm + jitter_tangent * (j_amt * 0.42 * (next_rand(&mut rng) - 0.5))).normalize_or(norm);

        roots.push(FurRootSample {
            pos,
            normal: dir_jitter,
            tangent: jitter_tangent,
            seed: next_rand(&mut rng),
            length_jitter: 1.0 + j_amt * 0.45 * (next_rand(&mut rng) - 0.5),
        });
    }

    roots
}

fn build_fur_mesh_topology(roots: &[FurRootSample], segments: u8) -> MeshData {
    let segs = segments.clamp(2, 8) as usize;
    let verts_per_strand = segs * 2 + 1;
    let tris_per_strand = segs * 2 - 1;
    let mut vertices = Vec::with_capacity(roots.len() * verts_per_strand);
    let mut indices = Vec::with_capacity(roots.len() * tris_per_strand * 3);

    for (s_idx, root) in roots.iter().enumerate() {
        let base_v = (s_idx * verts_per_strand) as u32;
        for step in 0..=segs {
            let v_coord = step as f32 / segs as f32;
            if step == segs {
                vertices.push(Vertex {
                    position: root.pos.to_array(),
                    normal: root.normal.to_array(),
                    tangent: [root.tangent.x, root.tangent.y, root.tangent.z, 1.0],
                    uv: [0.5, v_coord],
                });
            } else {
                for u_coord in [0.0_f32, 1.0_f32] {
                    vertices.push(Vertex {
                        position: root.pos.to_array(),
                        normal: root.normal.to_array(),
                        tangent: [root.tangent.x, root.tangent.y, root.tangent.z, 1.0],
                        uv: [u_coord, v_coord],
                    });
                }
            }
        }

        for step in 0..(segs - 1) {
            let a = base_v + (step as u32) * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
        let last_base = base_v + ((segs - 1) as u32) * 2;
        indices.extend_from_slice(&[last_base, last_base + 1, last_base + 2]);
    }

    MeshData {
        name: "ProceduralFur".to_string(),
        vertices,
        indices,
        skin: None,
        aabb: Aabb::empty(),
    }
}

fn update_fur_mesh_vertices(
    out_mesh: &mut MeshData,
    roots: &[FurRootSample],
    fur: &FurComp,
    gravity_local: Vec3,
    inertia_local: Vec3,
    time_sec: f32,
) {
    let segs = fur.segments.clamp(2, 8) as usize;
    let verts_per_strand = segs * 2 + 1;
    if out_mesh.vertices.len() != roots.len() * verts_per_strand {
        return;
    }

    let base_len = fur.length.clamp(0.01, 2.5);
    let base_half_w = (fur.thickness * 0.5).clamp(0.001, 0.25);
    let stiffness = fur.stiffness.clamp(0.05, 1.0);
    let flex = 1.0 - stiffness * 0.65;
    let grav_vec = if fur.gravity_enabled {
        gravity_local * (fur.gravity_strength.clamp(0.0, 4.0) * 1.35 * flex)
    } else {
        Vec3::ZERO
    };

    for (s_idx, root) in roots.iter().enumerate() {
        let strand_len = (base_len * root.length_jitter).max(0.008);
        let seg_len = strand_len / segs as f32;
        let base_v = s_idx * verts_per_strand;

        let phase = root.seed * TAU + root.pos.x * 2.7 + root.pos.z * 3.1;
        let wind_dir = if fur.animation_enabled {
            let s1 = (time_sec * fur.wind_speed + phase).sin();
            let s2 = (time_sec * fur.wind_speed * 1.67 + phase * 1.4).cos();
            let s3 = (time_sec * fur.wind_speed * 0.55 + root.pos.y * 2.1).sin();
            (root.tangent * (s1 + 0.45 * s2)
                + root.normal.cross(root.tangent) * (0.65 * s2 + 0.35 * s3))
                * (fur.wind_strength.clamp(0.0, 3.0) * 0.9 * flex)
        } else {
            Vec3::ZERO
        };

        let mut p = root.pos;
        let total_ext_force = grav_vec + wind_dir + inertia_local;

        for step in 0..=segs {
            let frac = step as f32 / segs as f32;
            if step > 0 {
                let bend = frac * frac;
                let flutter = if fur.animation_enabled {
                    root.tangent * ((time_sec * fur.wind_speed * 2.1 + phase + frac * 1.8).sin()
                        * fur.wind_strength
                        * 0.16
                        * frac)
                } else {
                    Vec3::ZERO
                };
                let dir = (root.normal + total_ext_force * bend + flutter).normalize_or(root.normal);
                p += dir * seg_len;
            }

            let shade_norm = (root.normal + total_ext_force * (0.35 * frac)).normalize_or(root.normal);
            if step == segs {
                out_mesh.vertices[base_v + step * 2].position = p.to_array();
                out_mesh.vertices[base_v + step * 2].normal = shade_norm.to_array();
            } else {
                let half_w = base_half_w * (1.0 - frac * 0.86);
                let side = root.tangent * half_w;
                let idx_l = base_v + step * 2;
                let idx_r = idx_l + 1;
                out_mesh.vertices[idx_l].position = (p - side).to_array();
                out_mesh.vertices[idx_l].normal = shade_norm.to_array();
                out_mesh.vertices[idx_r].position = (p + side).to_array();
                out_mesh.vertices[idx_r].normal = shade_norm.to_array();
            }
        }
    }

    out_mesh.recompute_aabb();
}

/// Removes [`FurComp`] and deletes its managed child strand mesh entity cleanly.
pub fn remove_fur_from_entity(state: &mut EngineState, entity: EntityId) {
    let child_id = state
        .scene
        .get_mut(entity)
        .and_then(|n| n.fur.take())
        .and_then(|f| f.fur_child_entity);
    if let Some(cached) = state.fur_runtime.cached.remove(&entity) {
        if state.scene.get(cached.child_entity).is_some() {
            state.scene.delete_node_recursive(cached.child_entity);
        }
    } else if let Some(cid) = child_id {
        if state.scene.get(cid).is_some() {
            state.scene.delete_node_recursive(cid);
        }
    }
    state.scene_needs_full_rebuild = true;
}

/// Updates all active procedural fur entities in `state.scene`, rebuilding strand topology only
/// when counts/segments change and performing fast vertex updates + `mark_mesh_dirty` each frame.
pub fn step_fur_system(state: &mut EngineState, dt: f32) {
    let mut fur_hosts: Vec<EntityId> = state
        .scene
        .nodes()
        .iter()
        .filter_map(|(&id, n)| n.fur.is_some().then_some(id))
        .collect();
    fur_hosts.sort_unstable();

    // Clean stale cache entries for deleted entities
    state
        .fur_runtime
        .cached
        .retain(|eid, _| state.scene.get(*eid).is_some_and(|n| n.fur.is_some()));

    for host_id in fur_hosts {
        let Some((host_name, mut fur, host_mr, host_world)) = state.scene.get(host_id).and_then(|n| {
            let f = n.fur.clone()?;
            let mr = n.mesh_renderer?;
            Some((n.name.clone(), f, mr, n.world_matrix))
        }) else {
            continue;
        };

        let host_enabled = state.scene.is_effectively_enabled(host_id) && fur.enabled;
        let source_mesh_id = host_mr.dynamic_mesh.unwrap_or(host_mr.mesh_id);

        let needs_rebuild = match state.fur_runtime.cached.get(&host_id) {
            None => true,
            Some(c) => {
                c.source_mesh_id != source_mesh_id
                    || c.strand_count != fur.strand_count
                    || c.segments != fur.segments
                    || (c.randomness - fur.randomness).abs() > 1e-3
                    || state.scene.get(c.child_entity).is_none()
            }
        };

        if needs_rebuild {
            if let Some(old) = state.fur_runtime.cached.remove(&host_id) {
                if state.scene.get(old.child_entity).is_some() {
                    state.scene.delete_node_recursive(old.child_entity);
                }
            }
            if let Some(old_cid) = fur.fur_child_entity.take() {
                if state.scene.get(old_cid).is_some() {
                    state.scene.delete_node_recursive(old_cid);
                }
            }

            let Some(src_mesh) = state.scene.get_mesh(source_mesh_id).cloned() else {
                continue;
            };
            let roots = sample_mesh_roots(
                &src_mesh,
                fur.strand_count,
                fur.randomness,
                host_id.0.wrapping_add(1),
            );
            let fur_mesh = build_fur_mesh_topology(&roots, fur.segments);
            let mesh_id = state.scene.add_mesh(fur_mesh);
            let mat = fur_material(&host_name, &fur);
            let material_id = state.scene.add_material(mat);

            let child_entity = state
                .scene
                .create_node(format!("{host_name}_Pelos"), Some(host_id));
            if let Some(cn) = state.scene.get_mut(child_entity) {
                cn.local_transform = Transform::IDENTITY;
                cn.enabled = host_enabled;
                cn.mesh_renderer = Some(MeshRendererComp {
                    mesh_id,
                    material_id,
                    cast_shadows: true,
                    dynamic_mesh: Some(mesh_id),
                });
            }

            fur.fur_child_entity = Some(child_entity);
            if let Some(hn) = state.scene.get_mut(host_id) {
                hn.fur = Some(fur.clone());
            }

            state.fur_runtime.cached.insert(
                host_id,
                CachedFurEntity {
                    child_entity,
                    mesh_id,
                    material_id,
                    source_mesh_id,
                    strand_count: fur.strand_count,
                    segments: fur.segments,
                    randomness: fur.randomness,
                    roots,
                    prev_world_pos: host_world.w_axis.truncate(),
                    inertia_offset: Vec3::ZERO,
                },
            );
            state.scene_needs_full_rebuild = true;
        }

        let Some(cached) = state.fur_runtime.cached.get_mut(&host_id) else {
            continue;
        };

        // Sync child enabled state
        if let Some(cn) = state.scene.get_mut(cached.child_entity) {
            if cn.enabled != host_enabled {
                cn.enabled = host_enabled;
                state.scene_needs_full_rebuild = true;
            }
        }

        // Sync fur material properties when edited
        let desired_mat = fur_material(&host_name, &fur);
        if let Some(mat) = state.scene.get_material_mut(cached.material_id) {
            if mat.base_color != desired_mat.base_color
                || (mat.roughness - desired_mat.roughness).abs() > 1e-4
                || (mat.sheen - desired_mat.sheen).abs() > 1e-4
            {
                *mat = desired_mat;
                state.scene_needs_full_rebuild = true;
            }
        }

        if !host_enabled {
            continue;
        }

        let curr_world_pos = host_world.w_axis.truncate();
        let inv_world = host_world.inverse();
        let gravity_local = inv_world
            .transform_vector3(Vec3::NEG_Y)
            .normalize_or(Vec3::NEG_Y);

        let vel_world = if dt > 1e-4 && fur.animation_enabled {
            (curr_world_pos - cached.prev_world_pos) / dt
        } else {
            Vec3::ZERO
        };
        cached.prev_world_pos = curr_world_pos;
        let target_lag = if fur.animation_enabled {
            inv_world.transform_vector3(-vel_world * 0.14).clamp_length_max(1.2)
        } else {
            Vec3::ZERO
        };
        let blend = (dt * 8.0).clamp(0.05, 1.0);
        cached.inertia_offset = cached.inertia_offset.lerp(target_lag, blend);

        let anim_t = if state.play_mode {
            state.time_sec
        } else {
            state.editor_time_sec
        };

        let fur_mesh_id = cached.mesh_id;
        let inertia = cached.inertia_offset;
        if let Some(out_mesh) = state.scene.meshes.get_mut(fur_mesh_id.0 as usize) {
            update_fur_mesh_vertices(
                out_mesh,
                &cached.roots,
                &fur,
                gravity_local,
                inertia,
                anim_t,
            );
            state.mark_mesh_dirty(fur_mesh_id);
        }
    }

    let _ = SceneGraph::roots;
}

fn fur_material(host_name: &str, fur: &FurComp) -> DisneyMaterial {
    let blend_col = [
        fur.root_color[0] * 0.35 + fur.tip_color[0] * 0.65,
        fur.root_color[1] * 0.35 + fur.tip_color[1] * 0.65,
        fur.root_color[2] * 0.35 + fur.tip_color[2] * 0.65,
    ];
    DisneyMaterial {
        name: format!("Fur_{host_name}"),
        base_color: blend_col,
        metallic: 0.0,
        roughness: fur.roughness.clamp(0.05, 1.0),
        specular: 0.35,
        sheen: fur.sheen.clamp(0.0, 1.0),
        sheen_tint: 0.75,
        ..Default::default()
    }
}
