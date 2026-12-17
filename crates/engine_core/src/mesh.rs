//! Geometry vertex, skinning, mesh, and texture data structures.

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::math::Aabb;

/// Interleaved GPU-friendly vertex format for static and skinned meshes.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Tangent vector `(x, y, z)` and bitangent handedness sign `w` (`+1.0` or `-1.0`).
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
}

/// Per-vertex skeletal skinning influences (up to 4 joints).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct SkinWeights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

/// CPU-side triangle mesh geometry and optional skinning attributes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshData {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub skin: Option<Vec<SkinWeights>>,
    pub aabb: Aabb,
}

impl MeshData {
    /// Recomputes `self.aabb` from all vertex positions.
    pub fn recompute_aabb(&mut self) {
        let mut aabb = Aabb::empty();
        for v in &self.vertices {
            aabb.expand_point(Vec3::from_array(v.position));
        }
        self.aabb = aabb;
    }

    /// Computes orthogonal per-vertex tangent vectors and bitangent handedness (`tangent[3]`)
    /// from triangle positions, normals, and UV coordinates.
    pub fn compute_tangents(&mut self) {
        let vert_count = self.vertices.len();
        if vert_count == 0 {
            return;
        }

        let mut tan1 = vec![Vec3::ZERO; vert_count];
        let mut tan2 = vec![Vec3::ZERO; vert_count];

        let (triangles, _) = self.indices.as_chunks::<3>();
        for &tri in triangles {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
                continue;
            }

            let p0 = Vec3::from_array(self.vertices[i0].position);
            let p1 = Vec3::from_array(self.vertices[i1].position);
            let p2 = Vec3::from_array(self.vertices[i2].position);

            let uv0 = Vec2::from_array(self.vertices[i0].uv);
            let uv1 = Vec2::from_array(self.vertices[i1].uv);
            let uv2 = Vec2::from_array(self.vertices[i2].uv);

            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let duv1 = uv1 - uv0;
            let duv2 = uv2 - uv0;

            let denom = duv1.x * duv2.y - duv2.x * duv1.y;
            if denom.abs() <= 1e-12 {
                continue;
            }
            let r = 1.0 / denom;
            let sdir = (e1 * duv2.y - e2 * duv1.y) * r;
            let tdir = (e2 * duv1.x - e1 * duv2.x) * r;

            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;

            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }

        for (i, v) in self.vertices.iter_mut().enumerate() {
            let n = Vec3::from_array(v.normal).normalize_or(Vec3::Y);
            let t = tan1[i];

            // Gram-Schmidt orthogonalization against the vertex normal.
            let mut tangent = (t - n * n.dot(t)).normalize_or_zero();
            if tangent.length_squared() < 1e-8 {
                let helper = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
                tangent = n.cross(helper).normalize();
            }

            let w = if n.cross(t).dot(tan2[i]) < 0.0 {
                -1.0
            } else {
                1.0
            };

            v.tangent = [tangent.x, tangent.y, tangent.z, w];
        }
    }
}

/// CPU-side 8-bit RGBA image data for textures.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextureData {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub srgb: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_quad_mesh() -> MeshData {
        let vertices = vec![
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0; 4],
                uv: [0.0, 0.0],
            },
            Vertex {
                position: [2.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0; 4],
                uv: [1.0, 0.0],
            },
            Vertex {
                position: [2.0, 2.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0; 4],
                uv: [1.0, 1.0],
            },
            Vertex {
                position: [0.0, 2.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0; 4],
                uv: [0.0, 1.0],
            },
        ];
        MeshData {
            name: "Quad".to_string(),
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            skin: None,
            aabb: Aabb::empty(),
        }
    }

    #[test]
    fn mesh_recompute_aabb() {
        let mut mesh = make_quad_mesh();
        assert!(!mesh.aabb.is_valid());
        mesh.recompute_aabb();
        assert!(mesh.aabb.is_valid());
        assert_eq!(mesh.aabb.min, Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(mesh.aabb.max, Vec3::new(2.0, 2.0, 0.0));
    }

    #[test]
    fn mesh_compute_tangents_orthogonal_and_handedness() {
        let mut mesh = make_quad_mesh();
        mesh.compute_tangents();

        for v in &mesh.vertices {
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!((t.length() - 1.0).abs() < 1e-5, "tangent not unit: {t:?}");
            assert!(n.dot(t).abs() < 1e-5, "tangent not orthogonal to normal");
            // +U aligns with +X, +V aligns with +Y, normal is +Z => right-handed (+1.0)
            assert!((t - Vec3::X).length() < 1e-5, "expected +X tangent, got {t:?}");
            assert_eq!(v.tangent[3], 1.0);
        }
    }

    #[test]
    fn mesh_compute_tangents_handles_degenerate_uvs() {
        let mut mesh = make_quad_mesh();
        for v in &mut mesh.vertices {
            v.uv = [0.5, 0.5];
        }
        mesh.compute_tangents();
        for v in &mesh.vertices {
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!(t.is_finite());
            assert!((t.length() - 1.0).abs() < 1e-5);
            assert!(n.dot(t).abs() < 1e-5);
        }
    }
}
