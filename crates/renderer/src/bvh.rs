//! 12-bin Surface Area Heuristic (SAH) two-level BVH2 builder, refitter, and emissive CDF table.

use std::f32::consts::PI;

use engine_core::{Aabb, DisneyMaterial, MeshData};
use glam::{Mat4, Vec3};

use crate::gpu_types::{GpuBvhNode, GpuEmissiveTri, GpuInstance};

const SAH_BINS: usize = 12;
const TRAVERSAL_COST: f32 = 0.25;
const MAX_LEAF_TRIS: usize = 2;

/// Bottom-Level Acceleration Structure (BLAS) for a single [`MeshData`].
#[derive(Clone, Debug)]
pub struct BlasData {
    pub nodes: Vec<GpuBvhNode>,
    /// Reordered triangle vertex index triples (`len == 3 * num_tris`), local to the mesh.
    pub tri_indices: Vec<u32>,
    pub aabb: Aabb,
    pub num_tris: usize,
    pub num_vertices: usize,
}

#[derive(Clone, Copy)]
struct BuildPrim {
    aabb: Aabb,
    centroid: Vec3,
    orig_index: usize,
}

#[derive(Clone, Copy)]
struct Bin {
    aabb: Aabb,
    count: usize,
}

impl Default for Bin {
    fn default() -> Self {
        Self {
            aabb: Aabb::empty(),
            count: 0,
        }
    }
}

/// Builds a 12-bin SAH BVH2 over the triangles of `mesh`, reordering triangle triples
/// so leaf nodes reference contiguous ranges in `tri_indices`.
pub fn build_blas(mesh: &MeshData) -> BlasData {
    let raw_tris = mesh.indices.len() / 3;
    let vert_count = mesh.vertices.len();
    if raw_tris == 0 || vert_count == 0 {
        return BlasData {
            nodes: vec![GpuBvhNode::default()],
            tri_indices: Vec::new(),
            aabb: Aabb::empty(),
            num_tris: 0,
            num_vertices: vert_count,
        };
    }

    let mut prims = Vec::with_capacity(raw_tris);
    let mut mesh_aabb = Aabb::empty();
    for t in 0..raw_tris {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
            continue;
        }
        let p0 = Vec3::from_array(mesh.vertices[i0].position);
        let p1 = Vec3::from_array(mesh.vertices[i1].position);
        let p2 = Vec3::from_array(mesh.vertices[i2].position);

        let mut aabb = Aabb::empty();
        aabb.expand_point(p0);
        aabb.expand_point(p1);
        aabb.expand_point(p2);
        // Small epsilon prevents zero-thickness axis-aligned planes from missing slab tests.
        aabb.min -= Vec3::splat(1e-5);
        aabb.max += Vec3::splat(1e-5);
        mesh_aabb.expand_aabb(aabb);

        let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
        prims.push(BuildPrim {
            aabb,
            centroid,
            orig_index: t,
        });
    }

    let num_tris = prims.len();
    if num_tris == 0 {
        return BlasData {
            nodes: vec![GpuBvhNode::default()],
            tri_indices: Vec::new(),
            aabb: Aabb::empty(),
            num_tris: 0,
            num_vertices: vert_count,
        };
    }

    let mut nodes = Vec::with_capacity(num_tris * 2);
    nodes.push(GpuBvhNode::default());
    build_bvh_recursive(&mut nodes, &mut prims, 0, 0, num_tris);

    let mut tri_indices = Vec::with_capacity(num_tris * 3);
    for p in &prims {
        let base = p.orig_index * 3;
        tri_indices.push(mesh.indices[base]);
        tri_indices.push(mesh.indices[base + 1]);
        tri_indices.push(mesh.indices[base + 2]);
    }

    BlasData {
        nodes,
        tri_indices,
        aabb: mesh_aabb,
        num_tris,
        num_vertices: vert_count,
    }
}

/// Refits an existing [`BlasData`] bottom-up after vertex positions change without
/// altering triangle topology.
pub fn refit_blas(blas: &mut BlasData, mesh: &MeshData) {
    if blas.nodes.is_empty() || blas.num_tris == 0 || mesh.vertices.is_empty() {
        return;
    }
    let vert_count = mesh.vertices.len();

    // Children always have strictly larger indices than parents, so reverse order
    // guarantees children are refitted before their parent.
    for node_idx in (0..blas.nodes.len()).rev() {
        let node = blas.nodes[node_idx];
        if node.tri_count > 0 {
            let mut aabb = Aabb::empty();
            let first = node.left_first as usize;
            let end = first + node.tri_count as usize;
            for tri in first..end {
                let base = tri * 3;
                if base + 2 >= blas.tri_indices.len() {
                    continue;
                }
                let i0 = blas.tri_indices[base] as usize;
                let i1 = blas.tri_indices[base + 1] as usize;
                let i2 = blas.tri_indices[base + 2] as usize;
                if i0 < vert_count && i1 < vert_count && i2 < vert_count {
                    aabb.expand_point(Vec3::from_array(mesh.vertices[i0].position));
                    aabb.expand_point(Vec3::from_array(mesh.vertices[i1].position));
                    aabb.expand_point(Vec3::from_array(mesh.vertices[i2].position));
                }
            }
            if aabb.is_valid() {
                aabb.min -= Vec3::splat(1e-5);
                aabb.max += Vec3::splat(1e-5);
                blas.nodes[node_idx].aabb_min = aabb.min.to_array();
                blas.nodes[node_idx].aabb_max = aabb.max.to_array();
            }
        } else {
            let left = node.left_first as usize;
            let right = left + 1;
            if right < blas.nodes.len() {
                let l = &blas.nodes[left];
                let r = &blas.nodes[right];
                let mut aabb = Aabb {
                    min: Vec3::from_array(l.aabb_min),
                    max: Vec3::from_array(l.aabb_max),
                };
                aabb.expand_aabb(Aabb {
                    min: Vec3::from_array(r.aabb_min),
                    max: Vec3::from_array(r.aabb_max),
                });
                blas.nodes[node_idx].aabb_min = aabb.min.to_array();
                blas.nodes[node_idx].aabb_max = aabb.max.to_array();
            }
        }
    }

    let root = &blas.nodes[0];
    blas.aabb = Aabb {
        min: Vec3::from_array(root.aabb_min),
        max: Vec3::from_array(root.aabb_max),
    };
}

/// Builds a 12-bin SAH BVH2 over `instances` using their transformed `blas_aabbs` (indexed by
/// each instance's original slot in `instances`), reordering `instances` in-place so TLAS leaf
/// ranges index directly into `instances`.
pub fn build_tlas(instances: &mut Vec<GpuInstance>, instance_world_aabbs: &[Aabb]) -> Vec<GpuBvhNode> {
    let n = instances.len();
    if n == 0 || instance_world_aabbs.len() != n {
        return vec![GpuBvhNode::default()];
    }

    let mut prims: Vec<BuildPrim> = instance_world_aabbs
        .iter()
        .enumerate()
        .map(|(i, &aabb)| {
            let mut padded = if aabb.is_valid() {
                aabb
            } else {
                Aabb {
                    min: Vec3::ZERO,
                    max: Vec3::ZERO,
                }
            };
            padded.min -= Vec3::splat(1e-5);
            padded.max += Vec3::splat(1e-5);
            BuildPrim {
                aabb: padded,
                centroid: padded.center(),
                orig_index: i,
            }
        })
        .collect();

    let mut nodes = Vec::with_capacity(n * 2);
    nodes.push(GpuBvhNode::default());
    build_bvh_recursive(&mut nodes, &mut prims, 0, 0, n);

    let reordered: Vec<GpuInstance> = prims.iter().map(|p| instances[p.orig_index]).collect();
    *instances = reordered;
    nodes
}

/// Builds the world-space emissive triangle list with normalized power CDF for NEE and ReSTIR.
pub fn build_emissive_table(
    instances: &[GpuInstance],
    blases: &[Option<BlasData>],
    mesh_indices_for_instances: &[usize],
    global_vertices: &[crate::gpu_types::GpuVertex],
    global_tri_indices: &[u32],
    materials: &[DisneyMaterial],
) -> Vec<GpuEmissiveTri> {
    let mut out = Vec::new();
    let mut powers = Vec::new();
    let mut total_power = 0.0_f64;

    for (inst_idx, inst) in instances.iter().enumerate() {
        if inst.meta2[2] == 0 {
            continue;
        }
        let mat_id = inst.meta[2] as usize;
        let Some(mat) = materials.get(mat_id) else {
            continue;
        };
        let rad = Vec3::from_array(mat.emission) * mat.emission_strength;
        let rad_lum = luminance(rad);
        if mat.emission_strength <= 0.0 || rad_lum <= 0.0 {
            continue;
        }

        let mesh_idx = mesh_indices_for_instances[inst_idx];
        let Some(Some(blas)) = blases.get(mesh_idx) else {
            continue;
        };
        let l2w = Mat4::from_cols_array_2d(&inst.local_to_world);
        let tri_offset = inst.meta[1] as usize;

        for t in 0..blas.num_tris {
            let base = (tri_offset + t) * 3;
            if base + 2 >= global_tri_indices.len() {
                break;
            }
            let i0 = global_tri_indices[base] as usize;
            let i1 = global_tri_indices[base + 1] as usize;
            let i2 = global_tri_indices[base + 2] as usize;
            let p0 = l2w.transform_point3(Vec3::new(
                global_vertices[i0].pos_u[0],
                global_vertices[i0].pos_u[1],
                global_vertices[i0].pos_u[2],
            ));
            let p1 = l2w.transform_point3(Vec3::new(
                global_vertices[i1].pos_u[0],
                global_vertices[i1].pos_u[1],
                global_vertices[i1].pos_u[2],
            ));
            let p2 = l2w.transform_point3(Vec3::new(
                global_vertices[i2].pos_u[0],
                global_vertices[i2].pos_u[1],
                global_vertices[i2].pos_u[2],
            ));

            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
            if !area.is_finite() || area <= 1e-10 {
                continue;
            }

            let power = (area as f64) * (rad_lum as f64) * (PI as f64);
            total_power += power;
            powers.push(power);

            out.push(GpuEmissiveTri {
                v0_area: [p0.x, p0.y, p0.z, area],
                v1_cdf: [p1.x, p1.y, p1.z, 0.0],
                v2_pad: [p2.x, p2.y, p2.z, 0.0],
                emission_pad: [rad.x, rad.y, rad.z, inst_idx as f32],
            });
        }
    }

    if out.is_empty() || total_power <= 0.0 {
        return Vec::new();
    }

    // Build Vose's O(1) Alias Table:
    // - `v1_cdf[3]` stores the probability threshold in [0, 1]
    // - `v2_pad[3]` stores normalized power `p_i / total_power` (for exact PDF evaluation)
    // - `emission_pad[3]` stores `f32::from_bits(alias_idx as u32)`
    let n = out.len();
    let mut scaled = Vec::with_capacity(n);
    let mut small = Vec::with_capacity(n);
    let mut large = Vec::with_capacity(n);
    for (i, &p) in powers.iter().enumerate() {
        let norm = (p / total_power) as f32;
        out[i].v2_pad[3] = norm;
        let q = (p / total_power) * (n as f64);
        scaled.push(q);
        if q < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    while let (Some(l), Some(g)) = (small.pop(), large.pop()) {
        out[l].v1_cdf[3] = (scaled[l] as f32).clamp(0.0, 1.0);
        out[l].emission_pad[3] = f32::from_bits(g as u32);
        scaled[g] = (scaled[g] + scaled[l]) - 1.0;
        if scaled[g] < 1.0 {
            small.push(g);
        } else {
            large.push(g);
        }
    }
    for g in large {
        out[g].v1_cdf[3] = 1.0;
        out[g].emission_pad[3] = f32::from_bits(g as u32);
    }
    for l in small {
        out[l].v1_cdf[3] = 1.0;
        out[l].emission_pad[3] = f32::from_bits(l as u32);
    }

    out
}

#[inline]
fn luminance(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

fn build_bvh_recursive(
    nodes: &mut Vec<GpuBvhNode>,
    prims: &mut [BuildPrim],
    node_idx: usize,
    start: usize,
    end: usize,
) {
    let count = end - start;
    let mut node_aabb = Aabb::empty();
    let mut cent_aabb = Aabb::empty();
    for p in &prims[start..end] {
        node_aabb.expand_aabb(p.aabb);
        cent_aabb.expand_point(p.centroid);
    }

    nodes[node_idx].aabb_min = node_aabb.min.to_array();
    nodes[node_idx].aabb_max = node_aabb.max.to_array();

    if count <= MAX_LEAF_TRIS {
        nodes[node_idx].left_first = start as u32;
        nodes[node_idx].tri_count = count as u32;
        return;
    }

    let parent_area = node_aabb.surface_area().max(1e-12);
    let leaf_cost = count as f32;
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0_f32;

    for axis in 0..3 {
        let cmin = cent_aabb.min[axis];
        let cmax = cent_aabb.max[axis];
        let extent = cmax - cmin;
        if extent < 1e-6 {
            continue;
        }

        let mut bins = [Bin::default(); SAH_BINS];
        let scale = SAH_BINS as f32 / extent;
        for p in &prims[start..end] {
            let b = (((p.centroid[axis] - cmin) * scale) as usize).min(SAH_BINS - 1);
            bins[b].count += 1;
            bins[b].aabb.expand_aabb(p.aabb);
        }

        let mut left_area = [0.0_f32; SAH_BINS - 1];
        let mut left_count = [0usize; SAH_BINS - 1];
        let mut cur_aabb = Aabb::empty();
        let mut cur_count = 0usize;
        for i in 0..(SAH_BINS - 1) {
            cur_count += bins[i].count;
            cur_aabb.expand_aabb(bins[i].aabb);
            left_count[i] = cur_count;
            left_area[i] = cur_aabb.surface_area();
        }

        let mut right_area = [0.0_f32; SAH_BINS - 1];
        let mut right_count = [0usize; SAH_BINS - 1];
        cur_aabb = Aabb::empty();
        cur_count = 0;
        for i in (1..SAH_BINS).rev() {
            cur_count += bins[i].count;
            cur_aabb.expand_aabb(bins[i].aabb);
            right_count[i - 1] = cur_count;
            right_area[i - 1] = cur_aabb.surface_area();
        }

        for i in 0..(SAH_BINS - 1) {
            if left_count[i] == 0 || right_count[i] == 0 {
                continue;
            }
            let cost = TRAVERSAL_COST
                + (left_area[i] * left_count[i] as f32 + right_area[i] * right_count[i] as f32)
                    / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split_pos = cmin + (i + 1) as f32 * (extent / SAH_BINS as f32);
            }
        }
    }

    let mid = if best_cost < leaf_cost {
        let mut i = start;
        let mut j = end;
        while i < j {
            if prims[i].centroid[best_axis] < best_split_pos {
                i += 1;
            } else {
                j -= 1;
                prims.swap(i, j);
            }
        }
        i
    } else if count <= 4 {
        nodes[node_idx].left_first = start as u32;
        nodes[node_idx].tri_count = count as u32;
        return;
    } else {
        // Fallback object median along longest centroid axis.
        let ext = cent_aabb.max - cent_aabb.min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let half = start + count / 2;
        prims[start..end].select_nth_unstable_by(half - start, |a, b| {
            a.centroid[axis]
                .partial_cmp(&b.centroid[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        half
    };

    if mid == start || mid == end {
        let half = start + count / 2;
        if half == start || half == end {
            nodes[node_idx].left_first = start as u32;
            nodes[node_idx].tri_count = count as u32;
            return;
        }
        return split_children(nodes, prims, node_idx, start, half, end);
    }

    split_children(nodes, prims, node_idx, start, mid, end);
}

fn split_children(
    nodes: &mut Vec<GpuBvhNode>,
    prims: &mut [BuildPrim],
    node_idx: usize,
    start: usize,
    mid: usize,
    end: usize,
) {
    let left_idx = nodes.len();
    let right_idx = left_idx + 1;
    nodes.push(GpuBvhNode::default());
    nodes.push(GpuBvhNode::default());
    nodes[node_idx].left_first = left_idx as u32;
    nodes[node_idx].tri_count = 0;

    build_bvh_recursive(nodes, prims, left_idx, start, mid);
    build_bvh_recursive(nodes, prims, right_idx, mid, end);
}

// =============================================================================
// CPU Ray-BVH Intersection Helpers (for unit verification & tooling)
// =============================================================================

/// CPU ray intersection hit result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_index: usize,
    pub instance_index: usize,
}

/// Safe inverse ray direction avoiding `0.0 * inf = NaN`.
#[inline]
pub fn safe_inv_dir(dir: Vec3) -> Vec3 {
    Vec3::new(
        1.0 / if dir.x.abs() < 1e-8 {
            if dir.x >= 0.0 { 1e-8 } else { -1e-8 }
        } else {
            dir.x
        },
        1.0 / if dir.y.abs() < 1e-8 {
            if dir.y >= 0.0 { 1e-8 } else { -1e-8 }
        } else {
            dir.y
        },
        1.0 / if dir.z.abs() < 1e-8 {
            if dir.z >= 0.0 { 1e-8 } else { -1e-8 }
        } else {
            dir.z
        },
    )
}

/// Slab test returning the entry distance if `[t_min, t_max]` overlaps `[0, max_t]`.
#[inline]
pub fn ray_aabb(origin: Vec3, inv_dir: Vec3, min: Vec3, max: Vec3, max_t: f32) -> Option<f32> {
    let t0 = (min - origin) * inv_dir;
    let t1 = (max - origin) * inv_dir;
    let tmin = t0.min(t1);
    let tmax = t0.max(t1);
    let enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
    let exit = tmax.x.min(tmax.y).min(tmax.z).min(max_t);
    if enter <= exit {
        Some(enter)
    } else {
        None
    }
}

/// Möller–Trumbore ray-triangle intersection returning `(t, u, v)`.
#[inline]
pub fn ray_triangle(
    origin: Vec3,
    dir: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    max_t: f32,
) -> Option<(f32, f32, f32)> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t > 1e-5 && t < max_t {
        Some((t, u, v))
    } else {
        None
    }
}

/// Traces a local-space ray against a single [`BlasData`] and its [`MeshData`] vertices.
pub fn trace_blas(blas: &BlasData, mesh: &MeshData, origin: Vec3, dir: Vec3, max_t: f32) -> Option<CpuHit> {
    if blas.num_tris == 0 || blas.nodes.is_empty() {
        return None;
    }
    let inv_dir = safe_inv_dir(dir);
    let mut best_t = max_t;
    let mut best: Option<CpuHit> = None;
    let mut stack = [0usize; 64];
    let mut sp = 0usize;
    if ray_aabb(
        origin,
        inv_dir,
        Vec3::from_array(blas.nodes[0].aabb_min),
        Vec3::from_array(blas.nodes[0].aabb_max),
        best_t,
    )
    .is_some()
    {
        stack[0] = 0;
        sp = 1;
    }

    while sp > 0 {
        sp -= 1;
        let node = blas.nodes[stack[sp]];
        if node.tri_count > 0 {
            let first = node.left_first as usize;
            let end = first + node.tri_count as usize;
            for tri_idx in first..end {
                let i0 = blas.tri_indices[tri_idx * 3] as usize;
                let i1 = blas.tri_indices[tri_idx * 3 + 1] as usize;
                let i2 = blas.tri_indices[tri_idx * 3 + 2] as usize;
                let v0 = Vec3::from_array(mesh.vertices[i0].position);
                let v1 = Vec3::from_array(mesh.vertices[i1].position);
                let v2 = Vec3::from_array(mesh.vertices[i2].position);
                if let Some((t, u, v)) = ray_triangle(origin, dir, v0, v1, v2, best_t) {
                    best_t = t;
                    best = Some(CpuHit {
                        t,
                        u,
                        v,
                        tri_index: tri_idx,
                        instance_index: 0,
                    });
                }
            }
        } else {
            let left = node.left_first as usize;
            let right = left + 1;
            let dl = ray_aabb(
                origin,
                inv_dir,
                Vec3::from_array(blas.nodes[left].aabb_min),
                Vec3::from_array(blas.nodes[left].aabb_max),
                best_t,
            );
            let dr = ray_aabb(
                origin,
                inv_dir,
                Vec3::from_array(blas.nodes[right].aabb_min),
                Vec3::from_array(blas.nodes[right].aabb_max),
                best_t,
            );
            match (dl, dr) {
                (Some(tl), Some(tr)) => {
                    if tl < tr {
                        stack[sp] = right;
                        stack[sp + 1] = left;
                    } else {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                    }
                    sp += 2;
                }
                (Some(_), None) => {
                    stack[sp] = left;
                    sp += 1;
                }
                (None, Some(_)) => {
                    stack[sp] = right;
                    sp += 1;
                }
                (None, None) => {}
            }
        }
    }

    best
}

/// Traces a world-space ray against TLAS + BLAS hierarchy.
#[allow(clippy::too_many_arguments)]
pub fn trace_tlas(
    tlas_nodes: &[GpuBvhNode],
    instances: &[GpuInstance],
    mesh_indices_for_instances: &[usize],
    blases: &[BlasData],
    meshes: &[MeshData],
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
) -> Option<CpuHit> {
    if instances.is_empty() || tlas_nodes.is_empty() {
        return None;
    }
    let inv_dir = safe_inv_dir(dir);
    let mut best_t = max_t;
    let mut best: Option<CpuHit> = None;
    let mut stack = [0usize; 64];
    let mut sp = 0usize;

    if ray_aabb(
        origin,
        inv_dir,
        Vec3::from_array(tlas_nodes[0].aabb_min),
        Vec3::from_array(tlas_nodes[0].aabb_max),
        best_t,
    )
    .is_some()
    {
        stack[0] = 0;
        sp = 1;
    }

    while sp > 0 {
        sp -= 1;
        let node = tlas_nodes[stack[sp]];
        if node.tri_count > 0 {
            let first = node.left_first as usize;
            let end = first + node.tri_count as usize;
            for inst_idx in first..end {
                let inst = &instances[inst_idx];
                let w2l = Mat4::from_cols_array_2d(&inst.world_to_local);
                let local_orig = w2l.transform_point3(origin);
                let local_dir = w2l.transform_vector3(dir);
                let mesh_idx = mesh_indices_for_instances[inst_idx];
                if let Some(mut hit) = trace_blas(&blases[mesh_idx], &meshes[mesh_idx], local_orig, local_dir, best_t) {
                    best_t = hit.t;
                    hit.instance_index = inst_idx;
                    best = Some(hit);
                }
            }
        } else {
            let left = node.left_first as usize;
            let right = left + 1;
            let dl = ray_aabb(
                origin,
                inv_dir,
                Vec3::from_array(tlas_nodes[left].aabb_min),
                Vec3::from_array(tlas_nodes[left].aabb_max),
                best_t,
            );
            let dr = ray_aabb(
                origin,
                inv_dir,
                Vec3::from_array(tlas_nodes[right].aabb_min),
                Vec3::from_array(tlas_nodes[right].aabb_max),
                best_t,
            );
            match (dl, dr) {
                (Some(tl), Some(tr)) => {
                    if tl < tr {
                        stack[sp] = right;
                        stack[sp + 1] = left;
                    } else {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                    }
                    sp += 2;
                }
                (Some(_), None) => {
                    stack[sp] = left;
                    sp += 1;
                }
                (None, Some(_)) => {
                    stack[sp] = right;
                    sp += 1;
                }
                (None, None) => {}
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    use scene::{create_archway, create_cube, create_uv_sphere};

    fn brute_force_mesh(mesh: &MeshData, origin: Vec3, dir: Vec3, max_t: f32) -> Option<f32> {
        let mut best_t = max_t;
        let mut hit = false;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = Vec3::from_array(mesh.vertices[tri[0] as usize].position);
            let v1 = Vec3::from_array(mesh.vertices[tri[1] as usize].position);
            let v2 = Vec3::from_array(mesh.vertices[tri[2] as usize].position);
            if let Some((t, _, _)) = ray_triangle(origin, dir, v0, v1, v2, best_t) {
                best_t = t;
                hit = true;
            }
        }
        if hit { Some(best_t) } else { None }
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / ((1u64 << 24) as f32)
    }

    #[test]
    fn blas_matches_brute_force_on_meshes() {
        let meshes = [
            create_cube(2.0),
            create_uv_sphere(1.5, 24, 16),
            create_archway(4.0, 5.0, 1.0, 0.6),
        ];

        let mut rng = 0x123456789abcdef0_u64;
        for mesh in &meshes {
            let blas = build_blas(mesh);
            for _ in 0..400 {
                let origin = Vec3::new(
                    (lcg(&mut rng) - 0.5) * 10.0,
                    (lcg(&mut rng) - 0.5) * 10.0,
                    (lcg(&mut rng) - 0.5) * 10.0,
                );
                let target = Vec3::new(
                    (lcg(&mut rng) - 0.5) * 3.0,
                    lcg(&mut rng) * 3.0,
                    (lcg(&mut rng) - 0.5) * 3.0,
                );
                let dir = (target - origin).normalize();
                let bf = brute_force_mesh(mesh, origin, dir, 1e6);
                let bvh = trace_blas(&blas, mesh, origin, dir, 1e6).map(|h| h.t);
                match (bf, bvh) {
                    (Some(t1), Some(t2)) => assert!(
                        (t1 - t2).abs() < 1e-4,
                        "hit distance mismatch on {}: bf={t1} bvh={t2}",
                        mesh.name
                    ),
                    (None, None) => {}
                    _ => panic!("hit mismatch on {}: bf={bf:?} bvh={bvh:?}", mesh.name),
                }
            }
        }
    }

    #[test]
    fn refit_blas_after_vertex_deformation() {
        let mut mesh = create_uv_sphere(1.0, 16, 12);
        let mut blas = build_blas(&mesh);

        // Stretch and translate vertices dynamically.
        for v in &mut mesh.vertices {
            v.position[0] = v.position[0] * 2.5 + 4.0;
            v.position[1] = v.position[1] * 0.5 - 2.0;
            v.position[2] += 1.5;
        }
        refit_blas(&mut blas, &mesh);

        let mut rng = 0xdeadbeefcafe0001_u64;
        for _ in 0..300 {
            let origin = Vec3::new(
                4.0 + (lcg(&mut rng) - 0.5) * 10.0,
                -2.0 + (lcg(&mut rng) - 0.5) * 6.0,
                1.5 + (lcg(&mut rng) - 0.5) * 10.0,
            );
            let target = Vec3::new(
                4.0 + (lcg(&mut rng) - 0.5) * 3.0,
                -2.0 + (lcg(&mut rng) - 0.5) * 1.0,
                1.5 + (lcg(&mut rng) - 0.5) * 2.0,
            );
            let dir = (target - origin).normalize();
            let bf = brute_force_mesh(&mesh, origin, dir, 1e6);
            let bvh = trace_blas(&blas, &mesh, origin, dir, 1e6).map(|h| h.t);
            match (bf, bvh) {
                (Some(t1), Some(t2)) => assert!((t1 - t2).abs() < 1e-4),
                (None, None) => {}
                _ => panic!("refit mismatch: bf={bf:?} bvh={bvh:?}"),
            }
        }
    }

    #[test]
    fn tlas_matches_transformed_brute_force() {
        let meshes = vec![create_cube(1.0), create_uv_sphere(0.8, 16, 12)];
        let blases: Vec<BlasData> = meshes.iter().map(build_blas).collect();

        let transforms = [
            Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 1.0, 1.5),
                Quat::from_rotation_y(0.7),
                Vec3::new(-3.0, 0.0, 1.0),
            ),
            Mat4::from_scale_rotation_translation(
                Vec3::splat(1.2),
                Quat::from_rotation_x(0.4),
                Vec3::new(2.5, 1.0, -1.5),
            ),
            Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
        ];

        let mut instances = Vec::new();
        let mut aabbs = Vec::new();
        let mut orig_mesh_ids = Vec::new();
        for (i, &m) in transforms.iter().enumerate() {
            let mesh_id = i % 2;
            let inv = m.inverse();
            instances.push(GpuInstance {
                local_to_world: m.to_cols_array_2d(),
                world_to_local: inv.to_cols_array_2d(),
                normal_matrix: inv.transpose().to_cols_array_2d(),
                prev_local_to_world: m.to_cols_array_2d(),
                meta: [0, 0, 0, i as u32],
                meta2: [0, 1, 0, mesh_id as u32],
            });
            aabbs.push(blases[mesh_id].aabb.transform(m));
            orig_mesh_ids.push(mesh_id);
        }

        let tlas = build_tlas(&mut instances, &aabbs);
        let mesh_ids_reordered: Vec<usize> = instances.iter().map(|i| i.meta2[3] as usize).collect();

        let mut rng = 0xfeedface99887766_u64;
        for _ in 0..300 {
            let origin = Vec3::new(
                (lcg(&mut rng) - 0.5) * 14.0,
                (lcg(&mut rng) - 0.5) * 8.0,
                (lcg(&mut rng) - 0.5) * 14.0,
            );
            let target = Vec3::new(
                (lcg(&mut rng) - 0.5) * 6.0,
                (lcg(&mut rng) - 0.5) * 3.0,
                (lcg(&mut rng) - 0.5) * 4.0,
            );
            let dir = (target - origin).normalize();

            // Brute force over all instances
            let mut bf_t = 1e6_f32;
            let mut bf_hit = false;
            for (idx, inst) in instances.iter().enumerate() {
                let w2l = Mat4::from_cols_array_2d(&inst.world_to_local);
                let lo = w2l.transform_point3(origin);
                let ld = w2l.transform_vector3(dir);
                if let Some(t) = brute_force_mesh(&meshes[mesh_ids_reordered[idx]], lo, ld, bf_t) {
                    bf_t = t;
                    bf_hit = true;
                }
            }

            let tlas_hit = trace_tlas(
                &tlas,
                &instances,
                &mesh_ids_reordered,
                &blases,
                &meshes,
                origin,
                dir,
                1e6,
            );
            match (bf_hit, tlas_hit) {
                (true, Some(h)) => assert!((bf_t - h.t).abs() < 1e-4, "tlas t mismatch: {bf_t} vs {}", h.t),
                (false, None) => {}
                _ => panic!("tlas hit mismatch: bf={bf_hit} tlas={tlas_hit:?}"),
            }
        }
    }
}
