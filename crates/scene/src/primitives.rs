//! Procedural mesh generators with outward normals, UVs, tangents, and AABBs.

use std::f32::consts::{PI, TAU};

use engine_core::{Aabb, MeshData, Vertex};
use glam::{Vec2, Vec3};

fn make_vertex(position: Vec3, normal: Vec3, uv: Vec2) -> Vertex {
    Vertex {
        position: position.to_array(),
        normal: normal.normalize_or(Vec3::Y).to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: uv.to_array(),
    }
}

fn finalize_mesh(name: impl Into<String>, vertices: Vec<Vertex>, indices: Vec<u32>) -> MeshData {
    let mut mesh = MeshData {
        name: name.into(),
        vertices,
        indices,
        skin: None,
        aabb: Aabb::empty(),
    };
    mesh.compute_tangents();
    mesh.recompute_aabb();
    mesh
}

fn append_box(vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, center: Vec3, half_extents: Vec3) {
    let hx = half_extents.x.abs().max(1e-5);
    let hy = half_extents.y.abs().max(1e-5);
    let hz = half_extents.z.abs().max(1e-5);
    let he = Vec3::new(hx, hy, hz);

    let faces: [([Vec3; 4], Vec3); 6] = [
        // +Z
        (
            [
                Vec3::new(-1.0, -1.0, 1.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(-1.0, 1.0, 1.0),
            ],
            Vec3::Z,
        ),
        // -Z
        (
            [
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(-1.0, 1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
            ],
            Vec3::NEG_Z,
        ),
        // +X
        (
            [
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(1.0, 1.0, 1.0),
            ],
            Vec3::X,
        ),
        // -X
        (
            [
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(-1.0, -1.0, 1.0),
                Vec3::new(-1.0, 1.0, 1.0),
                Vec3::new(-1.0, 1.0, -1.0),
            ],
            Vec3::NEG_X,
        ),
        // +Y
        (
            [
                Vec3::new(-1.0, 1.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(1.0, 1.0, -1.0),
                Vec3::new(-1.0, 1.0, -1.0),
            ],
            Vec3::Y,
        ),
        // -Y
        (
            [
                Vec3::new(-1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, -1.0),
                Vec3::new(1.0, -1.0, 1.0),
                Vec3::new(-1.0, -1.0, 1.0),
            ],
            Vec3::NEG_Y,
        ),
    ];

    let uvs = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];

    for (corners, normal) in faces {
        let base = vertices.len() as u32;
        for (corner, uv) in corners.into_iter().zip(uvs) {
            vertices.push(make_vertex(center + corner * he, normal, uv));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

struct RingSpec {
    y: f32,
    radius: f32,
    radial_normal: f32,
    y_normal: f32,
    v: f32,
}

fn append_lat_lon_rings(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    rings: &[RingSpec],
    segments: u32,
    skip_top_degenerate: bool,
    skip_bottom_degenerate: bool,
) {
    if rings.len() < 2 {
        return;
    }
    let segs = segments.max(3);
    let stride = segs + 1;
    let base = vertices.len() as u32;

    for ring in rings {
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let pos = Vec3::new(ring.radius * cos_t, ring.y, -ring.radius * sin_t);
            let normal = Vec3::new(
                ring.radial_normal * cos_t,
                ring.y_normal,
                -ring.radial_normal * sin_t,
            )
            .normalize_or(Vec3::Y);
            vertices.push(make_vertex(pos, normal, Vec2::new(u, ring.v)));
        }
    }

    let last_strip = rings.len() - 2;
    for r in 0..=last_strip {
        for s in 0..segs {
            let i0 = base + (r as u32) * stride + s;
            let i1 = i0 + stride;
            let i2 = i1 + 1;
            let i3 = i0 + 1;

            if !(skip_bottom_degenerate && r == last_strip) {
                indices.extend_from_slice(&[i0, i1, i2]);
            }
            if !(skip_top_degenerate && r == 0) {
                indices.extend_from_slice(&[i0, i2, i3]);
            }
        }
    }
}

fn append_frustum_band(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    y_top: f32,
    r_top: f32,
    y_bot: f32,
    r_bot: f32,
    segments: u32,
) {
    let dy = y_top - y_bot;
    let dr = r_bot - r_top;
    let slope_len = (dy * dy + dr * dr).sqrt().max(1e-6);
    let radial_normal = dy / slope_len;
    let y_normal = dr / slope_len;

    let band = [
        RingSpec {
            y: y_top,
            radius: r_top,
            radial_normal,
            y_normal,
            v: 1.0,
        },
        RingSpec {
            y: y_bot,
            radius: r_bot,
            radial_normal,
            y_normal,
            v: 0.0,
        },
    ];
    append_lat_lon_rings(vertices, indices, &band, segments, false, false);
}

fn append_disc(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    y: f32,
    radius: f32,
    segments: u32,
    face_up: bool,
) {
    let segs = segments.max(3);
    let normal = if face_up { Vec3::Y } else { Vec3::NEG_Y };
    let center_idx = vertices.len() as u32;
    vertices.push(make_vertex(
        Vec3::new(0.0, y, 0.0),
        normal,
        Vec2::new(0.5, 0.5),
    ));

    let rim_base = vertices.len() as u32;
    for s in 0..segs {
        let theta = (s as f32 / segs as f32) * TAU;
        let (sin_t, cos_t) = theta.sin_cos();
        let pos = Vec3::new(radius * cos_t, y, -radius * sin_t);
        let uv = Vec2::new(0.5 + 0.5 * cos_t, 0.5 - 0.5 * sin_t);
        vertices.push(make_vertex(pos, normal, uv));
    }

    for s in 0..segs {
        let i1 = rim_base + s;
        let i2 = rim_base + (s + 1) % segs;
        if face_up {
            indices.extend_from_slice(&[center_idx, i1, i2]);
        } else {
            indices.extend_from_slice(&[center_idx, i2, i1]);
        }
    }
}

/// Creates a centered axis-aligned box with the given `half_extents`.
pub fn create_box(half_extents: Vec3) -> MeshData {
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    append_box(&mut vertices, &mut indices, Vec3::ZERO, half_extents);
    finalize_mesh("Box", vertices, indices)
}

/// Creates a centered cube with full side length `size`.
pub fn create_cube(size: f32) -> MeshData {
    let half = (size.abs() * 0.5).max(1e-5);
    let mut mesh = create_box(Vec3::splat(half));
    mesh.name = "Cube".to_string();
    mesh
}

/// Creates a centered UV sphere with outward normals and smooth UVs.
pub fn create_uv_sphere(radius: f32, segments: u32, rings: u32) -> MeshData {
    let r = radius.abs().max(1e-4);
    let segs = segments.max(3);
    let ring_count = rings.max(2);

    let mut ring_specs = Vec::with_capacity((ring_count + 1) as usize);
    for i in 0..=ring_count {
        let v = i as f32 / ring_count as f32;
        let phi = v * PI;
        let (sin_p, cos_p) = phi.sin_cos();
        ring_specs.push(RingSpec {
            y: r * cos_p,
            radius: r * sin_p,
            radial_normal: sin_p,
            y_normal: cos_p,
            v: 1.0 - v,
        });
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    append_lat_lon_rings(&mut vertices, &mut indices, &ring_specs, segs, true, true);
    finalize_mesh("UVSphere", vertices, indices)
}

/// Creates a Y-aligned capsule centered at the origin with hemisphere caps of `radius`
/// and cylinder half-height `half_height` (total height = `2 * (half_height + radius)`).
pub fn create_capsule(radius: f32, half_height: f32, segments: u32, rings: u32) -> MeshData {
    let r = radius.abs().max(1e-4);
    let hh = half_height.max(0.0);
    let segs = segments.max(3);
    let hemi_rings = rings.max(2);

    let total_height = 2.0 * (hh + r);
    let mut ring_specs = Vec::with_capacity((hemi_rings as usize + 1) * 2);

    // Top hemisphere: phi from 0 to PI/2, centered at +hh
    for i in 0..=hemi_rings {
        let t = i as f32 / hemi_rings as f32;
        let phi = t * (PI * 0.5);
        let (sin_p, cos_p) = phi.sin_cos();
        let y = hh + r * cos_p;
        let v = 0.5 + (y / total_height);
        ring_specs.push(RingSpec {
            y,
            radius: r * sin_p,
            radial_normal: sin_p,
            y_normal: cos_p,
            v,
        });
    }

    // Bottom hemisphere: phi from PI/2 to PI, centered at -hh
    for i in 0..=hemi_rings {
        let t = i as f32 / hemi_rings as f32;
        let phi = (PI * 0.5) + t * (PI * 0.5);
        let (sin_p, cos_p) = phi.sin_cos();
        let y = -hh + r * cos_p;
        let v = 0.5 + (y / total_height);
        ring_specs.push(RingSpec {
            y,
            radius: r * sin_p,
            radial_normal: sin_p,
            y_normal: cos_p,
            v,
        });
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    append_lat_lon_rings(&mut vertices, &mut indices, &ring_specs, segs, true, true);
    finalize_mesh("Capsule", vertices, indices)
}

/// Creates a centered Y-aligned capped cylinder with given `radius`, `height`, and `segments`.
pub fn create_cylinder(radius: f32, height: f32, segments: u32) -> MeshData {
    let r = radius.abs().max(1e-4);
    let h = height.abs().max(1e-4);
    let segs = segments.max(3);
    let hh = h * 0.5;

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    append_frustum_band(&mut vertices, &mut indices, hh, r, -hh, r, segs);
    append_disc(&mut vertices, &mut indices, hh, r, segs, true);
    append_disc(&mut vertices, &mut indices, -hh, r, segs, false);

    finalize_mesh("Cylinder", vertices, indices)
}

/// Creates an XZ ground plane at `y = 0` facing `+Y` with `subdivisions` grid cells per axis.
pub fn create_plane(width: f32, depth: f32, subdivisions: u32) -> MeshData {
    let w = width.abs().max(1e-4);
    let d = depth.abs().max(1e-4);
    let subs = subdivisions.max(1);
    let stride = subs + 1;

    let mut vertices = Vec::with_capacity((stride * stride) as usize);
    let mut indices = Vec::with_capacity((subs * subs * 6) as usize);

    for iz in 0..=subs {
        let vz = iz as f32 / subs as f32;
        let z = (vz - 0.5) * d;
        for ix in 0..=subs {
            let ux = ix as f32 / subs as f32;
            let x = (ux - 0.5) * w;
            vertices.push(make_vertex(
                Vec3::new(x, 0.0, z),
                Vec3::Y,
                Vec2::new(ux, 1.0 - vz),
            ));
        }
    }

    for iz in 0..subs {
        for ix in 0..subs {
            let i0 = iz * stride + ix;
            let i1 = i0 + stride;
            let i2 = i1 + 1;
            let i3 = i0 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
        }
    }

    finalize_mesh("Plane", vertices, indices)
}

/// Creates a stone archway resting on `y = 0` spanning `[-width/2, width/2]` with height `height`.
pub fn create_archway(width: f32, height: f32, depth: f32, thickness: f32) -> MeshData {
    let w = width.abs().max(0.2);
    let h = height.abs().max(0.2);
    let d = depth.abs().max(0.05);
    let t = thickness.abs().clamp(0.02, (w * 0.45).min(h * 0.45));

    let r_out_x = w * 0.5;
    let r_in_x = (r_out_x - t).max(0.01);
    let (spring_y, r_out_y, r_in_y) = if h > r_out_x + 0.02 {
        (h - r_out_x, r_out_x, r_in_x)
    } else {
        let sy = h * 0.35;
        let roy = (h - sy).max(0.05);
        let riy = (roy - t).max(0.01);
        (sy, roy, riy)
    };

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Left and right supporting pillars up to `spring_y`.
    let pillar_half_w = t * 0.5;
    let pillar_half_h = spring_y * 0.5;
    let pillar_half_d = d * 0.5;
    let pillar_x = r_out_x - pillar_half_w;
    append_box(
        &mut vertices,
        &mut indices,
        Vec3::new(-pillar_x, pillar_half_h, 0.0),
        Vec3::new(pillar_half_w, pillar_half_h, pillar_half_d),
    );
    append_box(
        &mut vertices,
        &mut indices,
        Vec3::new(pillar_x, pillar_half_h, 0.0),
        Vec3::new(pillar_half_w, pillar_half_h, pillar_half_d),
    );

    // Curved arch spanning from angle 0 (+X) to PI (-X).
    let arch_segments = 16u32;
    let hz = d * 0.5;
    for i in 0..arch_segments {
        let u0 = i as f32 / arch_segments as f32;
        let u1 = (i + 1) as f32 / arch_segments as f32;
        let a0 = u0 * PI;
        let a1 = u1 * PI;

        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();

        let in0 = Vec3::new(r_in_x * c0, spring_y + r_in_y * s0, 0.0);
        let in1 = Vec3::new(r_in_x * c1, spring_y + r_in_y * s1, 0.0);
        let out0 = Vec3::new(r_out_x * c0, spring_y + r_out_y * s0, 0.0);
        let out1 = Vec3::new(r_out_x * c1, spring_y + r_out_y * s1, 0.0);

        let n_out0 = Vec3::new(r_out_y * c0, r_out_x * s0, 0.0).normalize_or(Vec3::Y);
        let n_out1 = Vec3::new(r_out_y * c1, r_out_x * s1, 0.0).normalize_or(Vec3::Y);
        let n_in0 = -Vec3::new(r_in_y * c0, r_in_x * s0, 0.0).normalize_or(Vec3::Y);
        let n_in1 = -Vec3::new(r_in_y * c1, r_in_x * s1, 0.0).normalize_or(Vec3::Y);

        // Front (+Z) face
        let fb = vertices.len() as u32;
        vertices.push(make_vertex(in0 + Vec3::Z * hz, Vec3::Z, Vec2::new(u0, 0.0)));
        vertices.push(make_vertex(out0 + Vec3::Z * hz, Vec3::Z, Vec2::new(u0, 1.0)));
        vertices.push(make_vertex(out1 + Vec3::Z * hz, Vec3::Z, Vec2::new(u1, 1.0)));
        vertices.push(make_vertex(in1 + Vec3::Z * hz, Vec3::Z, Vec2::new(u1, 0.0)));
        indices.extend_from_slice(&[fb, fb + 1, fb + 2, fb, fb + 2, fb + 3]);

        // Back (-Z) face
        let bb = vertices.len() as u32;
        vertices.push(make_vertex(in0 - Vec3::Z * hz, Vec3::NEG_Z, Vec2::new(u0, 0.0)));
        vertices.push(make_vertex(out0 - Vec3::Z * hz, Vec3::NEG_Z, Vec2::new(u0, 1.0)));
        vertices.push(make_vertex(out1 - Vec3::Z * hz, Vec3::NEG_Z, Vec2::new(u1, 1.0)));
        vertices.push(make_vertex(in1 - Vec3::Z * hz, Vec3::NEG_Z, Vec2::new(u1, 0.0)));
        indices.extend_from_slice(&[bb, bb + 2, bb + 1, bb, bb + 3, bb + 2]);

        // Outer arch extrados
        let ob = vertices.len() as u32;
        vertices.push(make_vertex(out0 + Vec3::Z * hz, n_out0, Vec2::new(u0, 0.0)));
        vertices.push(make_vertex(out0 - Vec3::Z * hz, n_out0, Vec2::new(u0, 1.0)));
        vertices.push(make_vertex(out1 - Vec3::Z * hz, n_out1, Vec2::new(u1, 1.0)));
        vertices.push(make_vertex(out1 + Vec3::Z * hz, n_out1, Vec2::new(u1, 0.0)));
        indices.extend_from_slice(&[ob, ob + 1, ob + 2, ob, ob + 2, ob + 3]);

        // Inner arch intrados
        let ib = vertices.len() as u32;
        vertices.push(make_vertex(in0 + Vec3::Z * hz, n_in0, Vec2::new(u0, 0.0)));
        vertices.push(make_vertex(in1 + Vec3::Z * hz, n_in1, Vec2::new(u1, 0.0)));
        vertices.push(make_vertex(in1 - Vec3::Z * hz, n_in1, Vec2::new(u1, 1.0)));
        vertices.push(make_vertex(in0 - Vec3::Z * hz, n_in0, Vec2::new(u0, 1.0)));
        indices.extend_from_slice(&[ib, ib + 1, ib + 2, ib, ib + 2, ib + 3]);
    }

    finalize_mesh("Archway", vertices, indices)
}

/// Creates a stepped cylindrical pedestal resting on `y = 0` with outer `radius` and total `height`.
pub fn create_pedestal(radius: f32, height: f32) -> MeshData {
    let r = radius.abs().max(1e-4);
    let h = height.abs().max(1e-4);
    let segments = 24u32;

    // Profile bands from bottom (y = 0) to top (y = h): [y_frac_bot, r_frac_bot, y_frac_top, r_frac_top]
    let sections: [(f32, f32, f32, f32); 5] = [
        (0.00, 1.00, 0.18, 1.00), // Base plinth
        (0.18, 1.00, 0.26, 0.72), // Lower bevel
        (0.26, 0.72, 0.78, 0.72), // Shaft
        (0.78, 0.72, 0.86, 0.95), // Upper flare
        (0.86, 0.95, 1.00, 0.95), // Top capital
    ];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for (yb, rb, yt, rt) in sections {
        append_frustum_band(
            &mut vertices,
            &mut indices,
            yt * h,
            rt * r,
            yb * h,
            rb * r,
            segments,
        );
    }

    append_disc(&mut vertices, &mut indices, h, 0.95 * r, segments, true);
    append_disc(&mut vertices, &mut indices, 0.0, r, segments, false);

    finalize_mesh("Pedestal", vertices, indices)
}
