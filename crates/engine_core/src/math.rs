//! Core 3D math primitives: [`Transform`], [`Aabb`], and [`Ray`].

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// 3D rigid/affine transform represented as translation, rotation, and non-uniform scale.
///
/// Uses right-handed Y-up coordinates where local forward is `-Z`, right is `+X`, and up is `+Y`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Transform {
    /// Identity transform (zero translation, identity rotation, unit scale).
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Creates a transform with the given position and identity rotation/scale.
    #[inline]
    pub fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::IDENTITY
        }
    }

    /// Creates a transform from explicit translation, rotation, and scale components.
    #[inline]
    pub fn from_trs(position: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            position,
            rotation,
            scale,
        }
    }

    /// Converts this transform into a 4x4 column-major affine matrix (`T * R * S`).
    #[inline]
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    /// Decomposes a 4x4 affine TRS matrix into a [`Transform`].
    #[inline]
    pub fn from_matrix(m: Mat4) -> Self {
        let (scale, rotation, position) = m.to_scale_rotation_translation();
        Self {
            position,
            rotation,
            scale,
        }
    }

    /// Returns the local forward direction (`-Z` rotated by `self.rotation`).
    #[inline]
    pub fn forward(&self) -> Vec3 {
        (self.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z)
    }

    /// Returns the local right direction (`+X` rotated by `self.rotation`).
    #[inline]
    pub fn right(&self) -> Vec3 {
        (self.rotation * Vec3::X).normalize_or(Vec3::X)
    }

    /// Returns the local up direction (`+Y` rotated by `self.rotation`).
    #[inline]
    pub fn up(&self) -> Vec3 {
        (self.rotation * Vec3::Y).normalize_or(Vec3::Y)
    }
}

impl Default for Transform {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Axis-aligned bounding box defined by minimum and maximum corner coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    /// Returns an inverted empty AABB ready to be expanded with points or other AABBs.
    #[inline]
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    /// Computes the tight AABB enclosing all provided points.
    /// Returns [`Aabb::empty()`] if `points` is empty.
    pub fn from_points(points: &[Vec3]) -> Self {
        let mut aabb = Self::empty();
        for &p in points {
            aabb.expand_point(p);
        }
        aabb
    }

    /// Expands this AABB in-place to include `p`.
    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    /// Expands this AABB in-place to enclose `other`.
    #[inline]
    pub fn expand_aabb(&mut self, other: Self) {
        if other.is_valid() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    /// Returns the surface area of the bounding box, or `0.0` if invalid/empty.
    #[inline]
    pub fn surface_area(&self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let d = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Returns the center point of the AABB.
    #[inline]
    pub fn center(&self) -> Vec3 {
        0.5 * (self.min + self.max)
    }

    /// Returns the half-extents `(max - min) * 0.5` of the AABB.
    #[inline]
    pub fn extents(&self) -> Vec3 {
        0.5 * (self.max - self.min)
    }

    /// Computes a new world-space AABB enclosing all 8 corners transformed by `m`.
    pub fn transform(&self, m: Mat4) -> Self {
        if !self.is_valid() {
            return Self::empty();
        }
        let mut out = Self::empty();
        for ix in [self.min.x, self.max.x] {
            for iy in [self.min.y, self.max.y] {
                for iz in [self.min.z, self.max.z] {
                    out.expand_point(m.transform_point3(Vec3::new(ix, iy, iz)));
                }
            }
        }
        out
    }

    /// Returns `true` if `min <= max` on all axes and all components are finite.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
            && self.min.is_finite()
            && self.max.is_finite()
    }
}

impl Default for Aabb {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

/// 3D ray defined by an origin and a direction vector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    /// Creates a new [`Ray`] with the given origin and direction.
    #[inline]
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        Self { origin, dir }
    }

    /// Evaluates the point along the ray at parameter `t`: `origin + dir * t`.
    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn assert_vec3_near(a: Vec3, b: Vec3, eps: f32) {
        assert!(
            (a - b).length() < eps,
            "expected {b:?}, got {a:?} (diff={})",
            (a - b).length()
        );
    }

    #[test]
    fn transform_identity_and_basis() {
        let t = Transform::default();
        assert_eq!(t.to_matrix(), Mat4::IDENTITY);
        assert_vec3_near(t.forward(), Vec3::NEG_Z, 1e-6);
        assert_vec3_near(t.right(), Vec3::X, 1e-6);
        assert_vec3_near(t.up(), Vec3::Y, 1e-6);
    }

    #[test]
    fn transform_trs_roundtrip() {
        let pos = Vec3::new(3.0, -2.5, 7.25);
        let rot = Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.3, 0.2);
        let scale = Vec3::new(1.5, 2.0, 0.75);
        let t = Transform::from_trs(pos, rot, scale);

        let m = t.to_matrix();
        let back = Transform::from_matrix(m);

        assert_vec3_near(back.position, pos, 1e-5);
        assert_vec3_near(back.scale, scale, 1e-5);
        assert!(
            back.rotation.dot(rot).abs() > 0.99999,
            "rotation mismatch: {back:?} vs {rot:?}"
        );
    }

    #[test]
    fn transform_rotation_basis() {
        // +90 deg around +Y rotates -Z to -X, +X to -Z
        let t = Transform::from_trs(
            Vec3::ZERO,
            Quat::from_rotation_y(FRAC_PI_2),
            Vec3::ONE,
        );
        assert_vec3_near(t.forward(), Vec3::NEG_X, 1e-6);
        assert_vec3_near(t.right(), Vec3::NEG_Z, 1e-6);
        assert_vec3_near(t.up(), Vec3::Y, 1e-6);
    }

    #[test]
    fn aabb_empty_and_points() {
        let empty = Aabb::empty();
        assert!(!empty.is_valid());
        assert_eq!(empty.surface_area(), 0.0);

        let aabb = Aabb::from_points(&[
            Vec3::new(-1.0, 0.0, 2.0),
            Vec3::new(3.0, 4.0, 6.0),
            Vec3::new(0.0, 2.0, 3.0),
        ]);
        assert!(aabb.is_valid());
        assert_eq!(aabb.min, Vec3::new(-1.0, 0.0, 2.0));
        assert_eq!(aabb.max, Vec3::new(3.0, 4.0, 6.0));
        assert_eq!(aabb.center(), Vec3::new(1.0, 2.0, 4.0));
        assert_eq!(aabb.extents(), Vec3::new(2.0, 2.0, 2.0));
        // 4 x 4 x 4 cube => surface area = 6 * 16 = 96
        assert!((aabb.surface_area() - 96.0).abs() < 1e-5);
    }

    #[test]
    fn aabb_expand_and_transform() {
        let mut a = Aabb::from_points(&[Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)]);
        a.expand_aabb(Aabb::empty());
        assert_eq!(a.max, Vec3::ONE);

        a.expand_point(Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(a.max, Vec3::new(2.0, 1.0, 1.0));

        // Rotate unit cube [-1, 1]^3 by 45 deg around Y and translate by (10, 0, 0)
        let unit = Aabb::from_points(&[Vec3::splat(-1.0), Vec3::splat(1.0)]);
        let m = Transform::from_trs(
            Vec3::new(10.0, 0.0, 0.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
            Vec3::ONE,
        )
        .to_matrix();
        let transformed = unit.transform(m);
        let sqrt2 = std::f32::consts::SQRT_2;
        assert_vec3_near(transformed.center(), Vec3::new(10.0, 0.0, 0.0), 1e-5);
        assert_vec3_near(transformed.extents(), Vec3::new(sqrt2, 1.0, sqrt2), 1e-5);
    }

    #[test]
    fn ray_at() {
        let r = Ray::new(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(r.at(4.5), Vec3::new(1.0, 6.5, 3.0));
    }
}
