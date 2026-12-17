//! Perspective camera state, projection matrices, and screen-space ray generation.

use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::math::Ray;

/// Perspective camera parameters in right-handed Y-up world space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_rad: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 2.0, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 45.0_f32.to_radians(),
            aspect: 16.0 / 9.0,
            near: 0.05,
            far: 500.0,
        }
    }
}

impl CameraState {
    /// Normalized world-space forward vector pointing from `position` toward `target`.
    #[inline]
    pub fn forward(&self) -> Vec3 {
        (self.target - self.position).normalize_or(Vec3::NEG_Z)
    }

    /// Normalized world-space right vector perpendicular to `forward` and `up`.
    #[inline]
    pub fn right(&self) -> Vec3 {
        let fwd = self.forward();
        let r = fwd.cross(self.up);
        if r.length_squared() > 1e-8 {
            r.normalize()
        } else {
            let fallback = if fwd.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
            fwd.cross(fallback).normalize()
        }
    }

    /// Orthonormalized world-space camera up vector.
    #[inline]
    pub fn up_vec(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or(Vec3::Y)
    }

    /// Right-handed world-to-view matrix.
    #[inline]
    pub fn view_matrix(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.position, self.target, self.up_vec())
    }

    /// Right-handed perspective projection matrix using `[0, 1]` NDC depth and `+Y` up (wgpu).
    #[inline]
    pub fn proj_matrix(&self) -> Mat4 {
        let near = self.near.max(1e-5);
        let far = self.far.max(near + 1e-3);
        let aspect = self.aspect.max(1e-4);
        glam::camera::rh::proj::directx::perspective(self.fov_y_rad, aspect, near, far)
    }

    /// Combined `proj * view` matrix.
    #[inline]
    pub fn view_proj_matrix(&self) -> Mat4 {
        self.proj_matrix() * self.view_matrix()
    }

    /// Inverse of the combined `proj * view` matrix.
    #[inline]
    pub fn inv_view_proj_matrix(&self) -> Mat4 {
        self.view_proj_matrix().inverse()
    }

    /// Generates a world-space [`Ray`] originating at `self.position` through
    /// normalized device coordinates `(ndc_x, ndc_y)` in `[-1, 1]` (`+Y` up, `+X` right).
    pub fn screen_ray(&self, ndc_x: f32, ndc_y: f32) -> Ray {
        let inv_vp = self.inv_view_proj_matrix();
        let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);

        let near_world = near_clip.truncate() / near_clip.w;
        let far_world = far_clip.truncate() / far_clip.w;
        let dir = (far_world - near_world).normalize_or(self.forward());

        Ray::new(self.position, dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_vec3_near(a: Vec3, b: Vec3, eps: f32) {
        assert!(
            (a - b).length() < eps,
            "expected {b:?}, got {a:?} (diff={})",
            (a - b).length()
        );
    }

    #[test]
    fn camera_basis_and_center_ray() {
        let cam = CameraState {
            position: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_rad: 60.0_f32.to_radians(),
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: 100.0,
        };

        assert_vec3_near(cam.forward(), Vec3::NEG_Z, 1e-6);
        assert_vec3_near(cam.right(), Vec3::X, 1e-6);
        assert_vec3_near(cam.up_vec(), Vec3::Y, 1e-6);

        let center_ray = cam.screen_ray(0.0, 0.0);
        assert_eq!(center_ray.origin, cam.position);
        assert_vec3_near(center_ray.dir, Vec3::NEG_Z, 1e-5);
    }

    #[test]
    fn camera_screen_ray_corners_match_fov_and_aspect() {
        let fov = 90.0_f32.to_radians();
        let aspect = 2.0;
        let cam = CameraState {
            position: Vec3::ZERO,
            target: Vec3::NEG_Z,
            up: Vec3::Y,
            fov_y_rad: fov,
            aspect,
            near: 0.1,
            far: 100.0,
        };

        // Top edge (ndc_y = +1) at z = -1 has y = tan(45 deg) = 1.0
        let top_ray = cam.screen_ray(0.0, 1.0);
        let at_z_neg1 = top_ray.at(1.0 / (-top_ray.dir.z));
        assert_vec3_near(at_z_neg1, Vec3::new(0.0, 1.0, -1.0), 1e-4);

        // Right edge (ndc_x = +1) at z = -1 has x = aspect * tan(45 deg) = 2.0
        let right_ray = cam.screen_ray(1.0, 0.0);
        let right_at_z_neg1 = right_ray.at(1.0 / (-right_ray.dir.z));
        assert_vec3_near(right_at_z_neg1, Vec3::new(2.0, 0.0, -1.0), 1e-4);
    }

    #[test]
    fn view_proj_inverse_consistency() {
        let cam = CameraState::default();
        let prod = cam.view_proj_matrix() * cam.inv_view_proj_matrix();
        for col in 0..4 {
            for row in 0..4 {
                let expected = if col == row { 1.0 } else { 0.0 };
                assert!(
                    (prod.col(col)[row] - expected).abs() < 1e-4,
                    "VP * inv(VP) mismatch at ({row}, {col})"
                );
            }
        }
    }
}
