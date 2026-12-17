//! Sculptural procedural skinned mesh builder for humanoid armor, cloth, and accessories.

use std::f32::consts::{PI, TAU};

use engine_core::{Aabb, MeshData, SkinWeights, Vertex};
use glam::{Mat3, Quat, Vec2, Vec3};

/// Creates a normalized [`SkinWeights`] entry whose non-negative weights sum to `1.0`.
pub fn make_skin_weights(joints: [u16; 4], weights: [f32; 4]) -> SkinWeights {
    let mut clean_w = [0.0_f32; 4];
    let mut sum = 0.0_f32;
    for i in 0..4 {
        let w = if weights[i].is_finite() && weights[i] > 0.0 {
            weights[i]
        } else {
            0.0
        };
        clean_w[i] = w;
        sum += w;
    }

    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for w in &mut clean_w {
            *w *= inv;
        }
        SkinWeights {
            joints,
            weights: clean_w,
        }
    } else {
        SkinWeights {
            joints: [joints[0], 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Returns a single-bone [`SkinWeights`] binding 100% to `joint`.
#[inline]
pub fn rigid_weight(joint: usize) -> SkinWeights {
    SkinWeights {
        joints: [joint as u16, 0, 0, 0],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

/// Returns a two-bone [`SkinWeights`] blending between `j0` (weight `1 - t`) and `j1` (weight `t`).
#[inline]
pub fn blend2_weight(j0: usize, j1: usize, t: f32) -> SkinWeights {
    let t = t.clamp(0.0, 1.0);
    if j0 == j1 || t <= 1e-5 {
        rigid_weight(j0)
    } else if t >= 1.0 - 1e-5 {
        rigid_weight(j1)
    } else {
        make_skin_weights([j0 as u16, j1 as u16, 0, 0], [1.0 - t, t, 0.0, 0.0])
    }
}

/// Accumulates sculpted sub-primitives into a single skinned [`MeshData`].
pub struct SkinnedMeshBuilder {
    name: String,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    skin: Vec<SkinWeights>,
}

impl SkinnedMeshBuilder {
    /// Creates an empty builder for a named skinned mesh part.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            vertices: Vec::new(),
            indices: Vec::new(),
            skin: Vec::new(),
        }
    }

    /// Pushes a single vertex and its skinning weights, returning its index.
    #[inline]
    pub fn push_vertex(&mut self, pos: Vec3, normal: Vec3, uv: Vec2, sw: SkinWeights) -> u32 {
        let idx = self.vertices.len() as u32;
        self.vertices.push(Vertex {
            position: pos.to_array(),
            normal: normal.normalize_or(Vec3::Y).to_array(),
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: uv.to_array(),
        });
        self.skin.push(sw);
        idx
    }

    /// Pushes a flat-shaded triangle with computed outward normal (`(p1 - p0) x (p2 - p0)`).
    pub fn push_flat_tri(&mut self, p0: Vec3, p1: Vec3, p2: Vec3, uvs: [Vec2; 3], sw: SkinWeights) {
        let normal = (p1 - p0).cross(p2 - p0);
        if normal.length_squared() <= 1e-12 {
            return;
        }
        let n = normal.normalize();
        let i0 = self.push_vertex(p0, n, uvs[0], sw);
        let i1 = self.push_vertex(p1, n, uvs[1], sw);
        let i2 = self.push_vertex(p2, n, uvs[2], sw);
        self.indices.extend_from_slice(&[i0, i1, i2]);
    }

    /// Pushes a flat-shaded quad `(p0, p1, p2, p3)` in CCW order.
    pub fn push_flat_quad(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        uvs: [Vec2; 4],
        sw: SkinWeights,
    ) {
        self.push_flat_tri(p0, p1, p2, [uvs[0], uvs[1], uvs[2]], sw);
        self.push_flat_tri(p0, p2, p3, [uvs[0], uvs[2], uvs[3]], sw);
    }

    /// Appends a smooth ellipsoid centered at `center`, oriented by `rot`, with radii `radii`.
    pub fn append_ellipsoid(
        &mut self,
        center: Vec3,
        radii: Vec3,
        rot: Quat,
        segments: u32,
        rings: u32,
        sw: SkinWeights,
    ) {
        let segs = segments.max(6);
        let ring_count = rings.max(4);
        let rx = radii.x.abs().max(1e-4);
        let ry = radii.y.abs().max(1e-4);
        let rz = radii.z.abs().max(1e-4);
        let inv_r2 = Vec3::new(1.0 / (rx * rx), 1.0 / (ry * ry), 1.0 / (rz * rz));

        let stride = segs + 1;
        let base = self.vertices.len() as u32;

        for r in 0..=ring_count {
            let v = r as f32 / ring_count as f32;
            let phi = v * PI;
            let (sin_p, cos_p) = phi.sin_cos();

            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let theta = u * TAU;
                let (sin_t, cos_t) = theta.sin_cos();

                let local_pos = Vec3::new(rx * sin_p * cos_t, ry * cos_p, -rz * sin_p * sin_t);
                let local_norm = (local_pos * inv_r2).normalize_or(Vec3::Y);
                let world_pos = center + rot * local_pos;
                let world_norm = (rot * local_norm).normalize_or(Vec3::Y);
                self.push_vertex(world_pos, world_norm, Vec2::new(u, 1.0 - v), sw);
            }
        }

        for r in 0..ring_count {
            for s in 0..segs {
                let i0 = base + r * stride + s;
                let i1 = i0 + stride;
                let i2 = i1 + 1;
                let i3 = i0 + 1;
                if r != ring_count - 1 {
                    self.indices.extend_from_slice(&[i0, i1, i2]);
                }
                if r != 0 {
                    self.indices.extend_from_slice(&[i0, i2, i3]);
                }
            }
        }
    }

    /// Appends a tapered, elliptical limb segment from `p0` to `p1` with rounded caps and
    /// smooth skin-weight interpolation between `j0` and `j1`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_tapered_limb(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        r0: Vec2,
        r1: Vec2,
        segments: u32,
        body_rings: u32,
        j0: usize,
        j1: usize,
    ) {
        let axis = p1 - p0;
        let len = axis.length();
        if len < 1e-4 {
            return;
        }
        let dir = axis / len;
        // Build right-handed basis (u, v, dir) with u x v = dir.
        let helper = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u_axis = dir.cross(helper).normalize();
        let v_axis = dir.cross(u_axis).normalize();

        let segs = segments.max(6);
        let cap_rings = 3u32;
        let body = body_rings.max(2);

        let rx0 = r0.x.abs().max(1e-4);
        let rz0 = r0.y.abs().max(1e-4);
        let rx1 = r1.x.abs().max(1e-4);
        let rz1 = r1.y.abs().max(1e-4);
        let cap_len0 = 0.5 * (rx0 + rz0) * 0.75;
        let cap_len1 = 0.5 * (rx1 + rz1) * 0.75;

        struct LimbRing {
            center: Vec3,
            rx: f32,
            rz: f32,
            axial_n: f32,
            radial_n: f32,
            t_blend: f32,
            v_uv: f32,
        }

        let mut rings = Vec::new();
        // Start hemisphere cap (pointing -dir)
        for i in 0..=cap_rings {
            let f = i as f32 / cap_rings as f32;
            let phi = f * (PI * 0.5); // 0 = pole, PI/2 = equator
            let (sin_p, cos_p) = phi.sin_cos();
            rings.push(LimbRing {
                center: p0 - dir * (cap_len0 * cos_p),
                rx: rx0 * sin_p,
                rz: rz0 * sin_p,
                axial_n: -cos_p,
                radial_n: sin_p,
                t_blend: 0.0,
                v_uv: 0.1 * f,
            });
        }

        // Body rings between p0 and p1
        let slope_r = (0.5 * (rx0 + rz0) - 0.5 * (rx1 + rz1)) / len;
        for i in 1..body {
            let t = i as f32 / body as f32;
            rings.push(LimbRing {
                center: p0.lerp(p1, t),
                rx: rx0 + (rx1 - rx0) * t,
                rz: rz0 + (rz1 - rz0) * t,
                axial_n: slope_r,
                radial_n: 1.0,
                t_blend: t,
                v_uv: 0.1 + 0.8 * t,
            });
        }

        // End hemisphere cap (pointing +dir)
        for i in 0..=cap_rings {
            let f = i as f32 / cap_rings as f32;
            let phi = (PI * 0.5) + f * (PI * 0.5); // PI/2 = equator, PI = pole
            let (sin_p, cos_p) = phi.sin_cos();
            rings.push(LimbRing {
                center: p1 - dir * (cap_len1 * cos_p),
                rx: rx1 * sin_p,
                rz: rz1 * sin_p,
                axial_n: -cos_p,
                radial_n: sin_p,
                t_blend: 1.0,
                v_uv: 0.9 + 0.1 * f,
            });
        }

        let stride = segs + 1;
        let base = self.vertices.len() as u32;

        for ring in &rings {
            let sw = blend2_weight(j0, j1, ring.t_blend);
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let theta = u * TAU;
                let (sin_t, cos_t) = theta.sin_cos();
                let radial_vec = u_axis * (ring.rx * cos_t) + v_axis * (ring.rz * sin_t);
                let pos = ring.center + radial_vec;

                let n_rad = (u_axis * (cos_t / ring.rx.max(1e-4))
                    + v_axis * (sin_t / ring.rz.max(1e-4)))
                .normalize_or(u_axis);
                let normal = (n_rad * ring.radial_n + dir * ring.axial_n).normalize_or(dir);
                self.push_vertex(pos, normal, Vec2::new(u, ring.v_uv), sw);
            }
        }

        let last_strip = rings.len() - 2;
        for r in 0..=last_strip {
            for s in 0..segs {
                let i0 = base + (r as u32) * stride + s;
                let i1 = i0 + stride;
                let i2 = i1 + 1;
                let i3 = i0 + 1;

                if r != 0 {
                    self.indices.extend_from_slice(&[i0, i3, i2]);
                }
                if r != last_strip {
                    self.indices.extend_from_slice(&[i0, i2, i1]);
                }
            }
        }
    }

    /// Appends a chamfered/beveled armor plate oriented by `rot` around `center`.
    pub fn append_beveled_plate(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        bevel: f32,
        rot: Quat,
        sw: SkinWeights,
    ) {
        let hx = half_extents.x.abs().max(0.005);
        let hy = half_extents.y.abs().max(0.005);
        let hz = half_extents.z.abs().max(0.005);
        let b = bevel
            .abs()
            .clamp(0.001, hx.min(hy).min(hz) * 0.42);

        let ix = (hx - b).max(0.001);
        let iy = (hy - b).max(0.001);
        let iz = (hz - b).max(0.001);

        // Front (z = +hz) & Back (z = -hz) octagonal inner faces, plus outer (x/y) chamfer ring at ±iz
        let ring_pts = |x_ext: f32, y_ext: f32, z: f32, cham: f32| -> [Vec3; 8] {
            let cx = (x_ext - cham).max(0.001);
            let cy = (y_ext - cham).max(0.001);
            [
                Vec3::new(cx, -y_ext, z),
                Vec3::new(x_ext, -cy, z),
                Vec3::new(x_ext, cy, z),
                Vec3::new(cx, y_ext, z),
                Vec3::new(-cx, y_ext, z),
                Vec3::new(-x_ext, cy, z),
                Vec3::new(-x_ext, -cy, z),
                Vec3::new(-cx, -y_ext, z),
            ]
        };

        let xf = |p: Vec3| center + rot * p;
        let front_cap: Vec<Vec3> = ring_pts(ix, iy, hz, b * 0.6).into_iter().map(xf).collect();
        let front_mid: Vec<Vec3> = ring_pts(hx, hy, iz, b).into_iter().map(xf).collect();
        let back_mid: Vec<Vec3> = ring_pts(hx, hy, -iz, b).into_iter().map(xf).collect();
        let back_cap: Vec<Vec3> = ring_pts(ix, iy, -hz, b * 0.6).into_iter().map(xf).collect();

        let quv = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];

        // Front (+Z) & Back (-Z) flat octagonal caps via triangle fan around centroid
        let f_center = xf(Vec3::new(0.0, 0.0, hz));
        let b_center = xf(Vec3::new(0.0, 0.0, -hz));
        for i in 0..8 {
            let next = (i + 1) % 8;
            self.push_flat_tri(
                f_center,
                front_cap[i],
                front_cap[next],
                [Vec2::splat(0.5), Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0)],
                sw,
            );
            self.push_flat_tri(
                b_center,
                back_cap[next],
                back_cap[i],
                [Vec2::splat(0.5), Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0)],
                sw,
            );

            // Chamfer strip front_cap -> front_mid
            self.push_flat_quad(
                front_cap[i],
                front_mid[i],
                front_mid[next],
                front_cap[next],
                quv,
                sw,
            );
            // Side wall front_mid -> back_mid
            self.push_flat_quad(
                front_mid[i],
                back_mid[i],
                back_mid[next],
                front_mid[next],
                quv,
                sw,
            );
            // Chamfer strip back_mid -> back_cap
            self.push_flat_quad(
                back_mid[i],
                back_cap[i],
                back_cap[next],
                back_mid[next],
                quv,
                sw,
            );
        }
    }

    /// Appends a volumetric tapered cloak/fin panel spanning `rows` from top to bottom with real thickness.
    #[allow(clippy::too_many_arguments)]
    pub fn append_volumetric_cloak(
        &mut self,
        rows: &[(Vec3, f32, f32, SkinWeights)], // (center, half_width, half_thickness, weights)
        cols: u32,
        arch_z: f32,
    ) {
        if rows.len() < 2 {
            return;
        }
        let cols = cols.max(2) as usize;
        let quv = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];

        // Compute front (+Z) and back (-Z) grids for each row & column
        let mut front_grid = vec![vec![Vec3::ZERO; cols + 1]; rows.len()];
        let mut back_grid = vec![vec![Vec3::ZERO; cols + 1]; rows.len()];

        for (r, &(center, hw, ht, _)) in rows.iter().enumerate() {
            for c in 0..=cols {
                let u = c as f32 / cols as f32;
                let s = (u - 0.5) * 2.0; // [-1, 1]
                let x = center.x + s * hw;
                let z_curve = arch_z * (1.0 - s * s);
                let z_mid = center.z + z_curve;
                front_grid[r][c] = Vec3::new(x, center.y, z_mid + ht);
                back_grid[r][c] = Vec3::new(x, center.y, z_mid - ht);
            }
        }

        for r in 0..(rows.len() - 1) {
            let sw = make_skin_weights(
                [
                    rows[r].3.joints[0],
                    rows[r + 1].3.joints[0],
                    rows[r].3.joints[1],
                    rows[r + 1].3.joints[1],
                ],
                [
                    0.5 * rows[r].3.weights[0],
                    0.5 * rows[r + 1].3.weights[0],
                    0.5 * rows[r].3.weights[1],
                    0.5 * rows[r + 1].3.weights[1],
                ],
            );

            for c in 0..cols {
                // Outer (+Z) face: normal toward +Z
                self.push_flat_quad(
                    front_grid[r][c],
                    front_grid[r + 1][c],
                    front_grid[r + 1][c + 1],
                    front_grid[r][c + 1],
                    quv,
                    sw,
                );
                // Inner (-Z) face: normal toward -Z
                self.push_flat_quad(
                    back_grid[r][c + 1],
                    back_grid[r + 1][c + 1],
                    back_grid[r + 1][c],
                    back_grid[r][c],
                    quv,
                    sw,
                );
            }

            // Left edge (-X)
            self.push_flat_quad(
                back_grid[r][0],
                back_grid[r + 1][0],
                front_grid[r + 1][0],
                front_grid[r][0],
                quv,
                sw,
            );
            // Right edge (+X)
            self.push_flat_quad(
                front_grid[r][cols],
                front_grid[r + 1][cols],
                back_grid[r + 1][cols],
                back_grid[r][cols],
                quv,
                sw,
            );
        }

        // Top and bottom edge caps
        for c in 0..cols {
            let sw_top = rows[0].3;
            self.push_flat_quad(
                back_grid[0][c],
                front_grid[0][c],
                front_grid[0][c + 1],
                back_grid[0][c + 1],
                quv,
                sw_top,
            );
            let last = rows.len() - 1;
            let sw_bot = rows[last].3;
            self.push_flat_quad(
                front_grid[last][c],
                back_grid[last][c],
                back_grid[last][c + 1],
                front_grid[last][c + 1],
                quv,
                sw_bot,
            );
        }
    }

    /// Appends a faceted octahedron crystal centered at `center`.
    pub fn append_octahedron(&mut self, center: Vec3, radii: Vec3, sw: SkinWeights) {
        let top = center + Vec3::new(0.0, radii.y, 0.0);
        let bot = center - Vec3::new(0.0, radii.y, 0.0);
        let eq = [
            center + Vec3::new(radii.x, 0.0, 0.0),
            center + Vec3::new(0.0, 0.0, -radii.z),
            center + Vec3::new(-radii.x, 0.0, 0.0),
            center + Vec3::new(0.0, 0.0, radii.z),
        ];
        let uvs = [
            Vec2::new(0.5, 1.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
        ];
        for i in 0..4 {
            let next = (i + 1) % 4;
            self.push_flat_tri(top, eq[i], eq[next], uvs, sw);
            self.push_flat_tri(bot, eq[next], eq[i], uvs, sw);
        }
    }

    /// Appends a capped cylinder from `p0` to `p1` with radius `r`.
    pub fn append_cylinder(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        r0: f32,
        r1: f32,
        segments: u32,
        sw: SkinWeights,
    ) {
        let axis = p1 - p0;
        let len = axis.length();
        if len < 1e-4 {
            return;
        }
        let dir = axis / len;
        let helper = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u_axis = dir.cross(helper).normalize();
        let v_axis = dir.cross(u_axis).normalize();

        let segs = segments.max(6);
        let quv = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];

        for s in 0..segs {
            let a0 = (s as f32 / segs as f32) * TAU;
            let a1 = ((s + 1) as f32 / segs as f32) * TAU;
            let d0 = u_axis * a0.cos() + v_axis * a0.sin();
            let d1 = u_axis * a1.cos() + v_axis * a1.sin();

            let b0 = p0 + d0 * r0;
            let b1 = p0 + d1 * r0;
            let t1 = p1 + d1 * r1;
            let t0 = p1 + d0 * r1;

            self.push_flat_quad(b0, t0, t1, b1, quv, sw);
            self.push_flat_tri(p0, b0, b1, [Vec2::splat(0.5), Vec2::ZERO, Vec2::X], sw);
            self.push_flat_tri(p1, t1, t0, [Vec2::splat(0.5), Vec2::ZERO, Vec2::X], sw);
        }
    }

    /// Finalizes the skinned [`MeshData`] with orthogonal tangents and tight AABB.
    pub fn build(self) -> MeshData {
        let mut mesh = MeshData {
            name: self.name,
            vertices: self.vertices,
            indices: self.indices,
            skin: Some(self.skin),
            aabb: Aabb::empty(),
        };
        mesh.compute_tangents();
        mesh.recompute_aabb();
        mesh
    }
}

/// Computes an orientation quaternion rotating `+Y` onto `dir` (useful for angled plates).
pub fn rotation_from_up(dir: Vec3) -> Quat {
    let d = dir.normalize_or(Vec3::Y);
    Quat::from_rotation_arc(Vec3::Y, d)
}

/// Helper to build a rotation from Euler angles `(rx, ry, rz)` in radians.
#[inline]
pub fn euler_xyz(rx: f32, ry: f32, rz: f32) -> Quat {
    Quat::from_euler(glam::EulerRot::YXZ, ry, rx, rz)
}

#[allow(dead_code)]
fn _assert_mat3_import_used(_: Mat3) {}
