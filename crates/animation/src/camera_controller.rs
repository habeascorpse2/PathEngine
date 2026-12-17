//! Mouse-and-keyboard third-person gameplay camera and free-fly/orbit editor camera controllers.

use engine_core::{CameraState, InputState, KeyCode, MouseButton};
use glam::Vec3;
use serde::{Deserialize, Serialize};

const MIN_PITCH_RAD: f32 = -65.0_f32 * std::f32::consts::PI / 180.0;
const MAX_PITCH_RAD: f32 = 75.0_f32 * std::f32::consts::PI / 180.0;
const MIN_DISTANCE: f32 = 2.2;
const MAX_DISTANCE: f32 = 12.0;

#[inline]
fn look_direction(yaw: f32, pitch: f32) -> Vec3 {
    let (sin_y, cos_y) = yaw.sin_cos();
    let (sin_p, cos_p) = pitch.sin_cos();
    Vec3::new(-sin_y * cos_p, sin_p, -cos_y * cos_p).normalize_or(Vec3::NEG_Z)
}

#[inline]
fn horizontal_basis_from_yaw(yaw: f32) -> (Vec3, Vec3) {
    let (sin_y, cos_y) = yaw.sin_cos();
    let forward_xz = Vec3::new(-sin_y, 0.0, -cos_y).normalize_or(Vec3::NEG_Z);
    let right_xz = forward_xz.cross(Vec3::Y).normalize_or(Vec3::X);
    (forward_xz, right_xz)
}

#[inline]
fn exp_smooth_factor(rate: f32, dt: f32) -> f32 {
    if dt <= 0.0 || !dt.is_finite() {
        0.0
    } else {
        1.0 - (-rate * dt).exp()
    }
}

/// Over-the-shoulder third-person camera with spring-arm collision support and RMB shoulder aim.
///
/// Strictly Mouse & Keyboard controlled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThirdPersonCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub shoulder_offset: Vec3,
    pub aim_fov_deg: f32,
    pub normal_fov_deg: f32,
    pub current_pos: Vec3,
    pub current_target: Vec3,
    pub aim_distance: f32,
    pub sensitivity: f32,
    pub zoom_speed: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
    pub aim_blend: f32,
    pub current_fov_deg: f32,
    pub current_distance: f32,
    initialized: bool,
}

impl Default for ThirdPersonCamera {
    fn default() -> Self {
        let normal_fov = 58.0;
        let distance = 4.6;
        Self {
            yaw: 0.0,
            pitch: (-14.0_f32).to_radians(),
            distance,
            shoulder_offset: Vec3::new(0.45, 1.55, 0.0),
            aim_fov_deg: 40.0,
            normal_fov_deg: normal_fov,
            current_pos: Vec3::new(0.45, 2.7, 4.46),
            current_target: Vec3::new(0.45, 1.55, 0.0),
            aim_distance: 2.35,
            sensitivity: 0.0028,
            zoom_speed: 0.65,
            aspect: 16.0 / 9.0,
            near: 0.05,
            far: 500.0,
            aim_blend: 0.0,
            current_fov_deg: normal_fov,
            current_distance: distance,
            initialized: false,
        }
    }
}

impl ThirdPersonCamera {
    /// Creates a new [`ThirdPersonCamera`] with default over-the-shoulder framing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns horizontal `(forward_xz, right_xz)` vectors aligned with the camera yaw
    /// for WASD character movement.
    #[inline]
    pub fn movement_basis(&self) -> (Vec3, Vec3) {
        horizontal_basis_from_yaw(self.yaw)
    }

    /// Updates orbit angles, scroll zoom, RMB shoulder-aim smoothing, and spring-arm placement.
    pub fn update(
        &mut self,
        pivot_pos: Vec3,
        input: &InputState,
        dt: f32,
        spring_arm_resolver: impl FnOnce(Vec3, Vec3) -> Vec3,
    ) -> CameraState {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };

        // Rotate camera via mouse delta when cursor is locked or RMB is held.
        if input.is_cursor_locked() || input.is_mouse_down(MouseButton::Right) {
            let delta = input.mouse_delta();
            self.yaw -= delta.x * self.sensitivity;
            self.pitch =
                (self.pitch - delta.y * self.sensitivity).clamp(MIN_PITCH_RAD, MAX_PITCH_RAD);
        } else {
            self.pitch = self.pitch.clamp(MIN_PITCH_RAD, MAX_PITCH_RAD);
        }

        // Scroll wheel adjusts trailing boom distance within [2.2, 12.0].
        let scroll = input.scroll_delta();
        if scroll.abs() > 0.0 && scroll.is_finite() {
            self.distance = (self.distance - scroll * self.zoom_speed).clamp(MIN_DISTANCE, MAX_DISTANCE);
        } else {
            self.distance = self.distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
        }

        // RMB smoothly narrows FOV and tightens distance for shoulder aim.
        let aiming = input.is_mouse_down(MouseButton::Right);
        let aim_target = if aiming { 1.0 } else { 0.0 };
        let aim_t = if !self.initialized || dt == 0.0 {
            1.0
        } else {
            exp_smooth_factor(12.0, dt)
        };
        self.aim_blend += (aim_target - self.aim_blend) * aim_t;

        let target_fov =
            self.normal_fov_deg + (self.aim_fov_deg - self.normal_fov_deg) * self.aim_blend;
        let aim_dist = self.distance.min(self.aim_distance.clamp(MIN_DISTANCE, MAX_DISTANCE));
        let target_dist = self.distance + (aim_dist - self.distance) * self.aim_blend;

        self.current_fov_deg = target_fov;
        self.current_distance = target_dist;

        let (forward_xz, right_xz) = self.movement_basis();
        let target_pos = pivot_pos
            + right_xz * self.shoulder_offset.x
            + Vec3::Y * self.shoulder_offset.y
            + forward_xz * self.shoulder_offset.z;

        let look_dir = look_direction(self.yaw, self.pitch);
        let desired_pos = target_pos - look_dir * target_dist;
        let resolved_pos = spring_arm_resolver(target_pos, desired_pos);

        if !self.initialized {
            self.current_target = target_pos;
            self.current_pos = resolved_pos;
            self.initialized = true;
        } else if dt > 0.0 {
            let follow_t = exp_smooth_factor(18.0, dt);
            self.current_target = self.current_target.lerp(target_pos, follow_t);

            let resolved_dist_sq = (resolved_pos - target_pos).length_squared();
            let desired_dist_sq = (desired_pos - target_pos).length_squared();
            // Pull inward immediately on spring-arm occlusion; smooth back out when clear.
            if resolved_dist_sq + 1e-4 < desired_dist_sq {
                self.current_pos = resolved_pos;
            } else {
                let pos_t = exp_smooth_factor(16.0, dt);
                self.current_pos = self.current_pos.lerp(resolved_pos, pos_t);
            }
        }

        CameraState {
            position: self.current_pos,
            target: self.current_target,
            up: Vec3::Y,
            fov_y_rad: self.current_fov_deg.to_radians(),
            aspect: self.aspect.max(1e-4),
            near: self.near.max(1e-5),
            far: self.far.max(self.near + 1.0),
        }
    }
}

/// Free-fly and orbit editor camera controlled exclusively with Mouse & Keyboard.
///
/// - **RMB + mouse delta**: look around
/// - **WASD + Q/E + Shift**: fly / vertical move / sprint
/// - **Alt + LMB** or **Middle Mouse drag**: orbit around focal point
/// - **Scroll wheel**: adjust fly speed while RMB is held, or dolly along forward axis
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EditorCamera {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
    pub move_speed: f32,
    pub orbit_distance: f32,
    pub sensitivity: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for EditorCamera {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 2.5, 6.5),
            yaw: 0.0,
            pitch: (-12.0_f32).to_radians(),
            fov_y_rad: 50.0_f32.to_radians(),
            move_speed: 6.0,
            orbit_distance: 6.5,
            sensitivity: 0.003,
            near: 0.05,
            far: 500.0,
        }
    }
}

impl EditorCamera {
    /// Creates a new [`EditorCamera`] with default viewport framing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the camera's normalized world-space forward direction.
    #[inline]
    pub fn forward(&self) -> Vec3 {
        look_direction(self.yaw, self.pitch)
    }

    /// Returns the camera's normalized world-space right direction.
    #[inline]
    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or(Vec3::X)
    }

    /// Updates camera orientation, orbit, dolly, and WASD+QE fly movement from mouse & keyboard input.
    pub fn update(&mut self, input: &InputState, dt: f32) {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let max_pitch = 89.0_f32.to_radians();

        let alt_down = input.is_key_down(KeyCode::LAlt) || input.is_key_down(KeyCode::RAlt);
        let lmb_down = input.is_mouse_down(MouseButton::Left);
        let rmb_down = input.is_mouse_down(MouseButton::Right);
        let mmb_down = input.is_mouse_down(MouseButton::Middle);

        let orbiting = (alt_down && lmb_down) || mmb_down;
        let delta = input.mouse_delta();

        if orbiting {
            let pivot = self.position + self.forward() * self.orbit_distance;
            self.yaw -= delta.x * self.sensitivity;
            self.pitch = (self.pitch - delta.y * self.sensitivity).clamp(-max_pitch, max_pitch);
            self.position = pivot - self.forward() * self.orbit_distance;
        } else if rmb_down {
            self.yaw -= delta.x * self.sensitivity;
            self.pitch = (self.pitch - delta.y * self.sensitivity).clamp(-max_pitch, max_pitch);
        } else {
            self.pitch = self.pitch.clamp(-max_pitch, max_pitch);
        }

        let scroll = input.scroll_delta();
        if scroll.abs() > 0.0 && scroll.is_finite() {
            if rmb_down {
                self.move_speed = (self.move_speed * (1.0 + scroll * 0.12)).clamp(0.5, 100.0);
            } else {
                let dolly = scroll * self.move_speed * 0.2;
                self.position += self.forward() * dolly;
                self.orbit_distance = (self.orbit_distance - dolly).clamp(0.8, 250.0);
            }
        }

        if !orbiting && dt > 0.0 {
            let fwd = self.forward();
            let right = self.right();
            let mut move_dir = Vec3::ZERO;

            if input.is_key_down(KeyCode::W) {
                move_dir += fwd;
            }
            if input.is_key_down(KeyCode::S) {
                move_dir -= fwd;
            }
            if input.is_key_down(KeyCode::D) {
                move_dir += right;
            }
            if input.is_key_down(KeyCode::A) {
                move_dir -= right;
            }
            if input.is_key_down(KeyCode::E) {
                move_dir += Vec3::Y;
            }
            if input.is_key_down(KeyCode::Q) {
                move_dir -= Vec3::Y;
            }

            if move_dir.length_squared() > 1e-6 {
                let speed_mul = if input.is_shift_down() { 2.5 } else { 1.0 };
                self.position += move_dir.normalize() * (self.move_speed * speed_mul * dt);
            }
        }
    }

    /// Converts this editor camera into a [`CameraState`] for rendering with `aspect`.
    pub fn to_camera_state(&self, aspect: f32) -> CameraState {
        let fwd = self.forward();
        CameraState {
            position: self.position,
            target: self.position + fwd * self.orbit_distance.max(1.0),
            up: Vec3::Y,
            fov_y_rad: self.fov_y_rad,
            aspect: aspect.max(1e-4),
            near: self.near.max(1e-5),
            far: self.far.max(self.near + 1.0),
        }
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
    fn third_person_camera_mouse_look_zoom_aim_and_basis() {
        let mut cam = ThirdPersonCamera::new();
        let mut input = InputState::new();
        input.begin_frame();

        // Initial basis at yaw = 0: forward = -Z, right = +X
        let (fwd, right) = cam.movement_basis();
        assert_vec3_near(fwd, Vec3::NEG_Z, 1e-5);
        assert_vec3_near(right, Vec3::X, 1e-5);

        // Unlocked cursor without RMB ignores mouse delta
        input.on_mouse_delta(200.0, 100.0);
        let initial_yaw = cam.yaw;
        cam.update(Vec3::ZERO, &input, 0.016, |_, desired| desired);
        assert!((cam.yaw - initial_yaw).abs() < 1e-6);

        // Locked cursor rotates yaw/pitch and clamps pitch to [-65, +75] deg
        input.begin_frame();
        input.set_cursor_locked(true);
        input.on_mouse_delta(100.0, -50000.0);
        input.on_scroll(2.0);
        let prev_dist = cam.distance;
        cam.update(Vec3::ZERO, &input, 0.016, |_, desired| desired);
        assert!(cam.yaw < initial_yaw);
        assert!((cam.pitch - 75.0_f32.to_radians()).abs() < 1e-5);
        assert!(cam.distance < prev_dist);
        assert!(cam.distance >= 2.2);

        // Scroll out clamps at 12.0
        input.begin_frame();
        input.on_scroll(-100.0);
        cam.update(Vec3::ZERO, &input, 0.016, |_, desired| desired);
        assert!((cam.distance - 12.0).abs() < 1e-5);

        // RMB narrows FOV toward aim_fov_deg and tightens distance
        input.begin_frame();
        input.on_mouse_button(MouseButton::Right, true);
        let mut state = CameraState::default();
        for _ in 0..30 {
            state = cam.update(Vec3::ZERO, &input, 0.05, |_, desired| desired);
        }
        assert!(
            state.fov_y_rad < cam.normal_fov_deg.to_radians() - 0.1,
            "expected narrowed aim FOV, got {}",
            state.fov_y_rad.to_degrees()
        );
        assert!(cam.current_distance < cam.distance);

        // Spring-arm collision pulls current_pos inward immediately
        let occluded = cam.update(Vec3::ZERO, &input, 0.016, |target, _| {
            target + Vec3::new(0.0, 0.0, 1.0)
        });
        assert_vec3_near(occluded.position, cam.current_target + Vec3::Z, 1.0);
    }

    #[test]
    fn editor_camera_fly_look_orbit_and_scroll() {
        let mut cam = EditorCamera::new();
        cam.yaw = 0.0;
        cam.pitch = 0.0;
        let start_pos = cam.position;

        // WASD + Shift sprint fly forward (-Z)
        let mut input = InputState::new();
        input.begin_frame();
        input.on_key(KeyCode::W, true);
        input.on_key(KeyCode::LShift, true);
        cam.update(&input, 0.5);
        let expected_dz = -(cam.move_speed * 2.5 * 0.5);
        assert_vec3_near(cam.position, start_pos + Vec3::new(0.0, 0.0, expected_dz), 1e-4);

        // Q/E vertical fly
        let before_qe = cam.position;
        input.begin_frame();
        input.on_key(KeyCode::W, false);
        input.on_key(KeyCode::LShift, false);
        input.on_key(KeyCode::E, true);
        cam.update(&input, 0.5);
        assert_vec3_near(
            cam.position,
            before_qe + Vec3::new(0.0, cam.move_speed * 0.5, 0.0),
            1e-4,
        );

        // RMB + mouse delta looks & scroll changes move_speed
        let speed_before = cam.move_speed;
        input.begin_frame();
        input.on_key(KeyCode::E, false);
        input.on_mouse_button(MouseButton::Right, true);
        input.on_mouse_delta(50.0, 25.0);
        input.on_scroll(2.0);
        cam.update(&input, 0.016);
        assert!(cam.yaw < 0.0);
        assert!(cam.pitch < 0.0);
        assert!(cam.move_speed > speed_before);

        // Alt + LMB orbits around focal pivot without changing distance to pivot
        let pivot = cam.position + cam.forward() * cam.orbit_distance;
        input.begin_frame();
        input.on_mouse_button(MouseButton::Right, false);
        input.on_key(KeyCode::LAlt, true);
        input.on_mouse_button(MouseButton::Left, true);
        input.on_mouse_delta(120.0, 0.0);
        cam.update(&input, 0.016);
        let dist_after = (cam.position - pivot).length();
        assert!((dist_after - cam.orbit_distance).abs() < 1e-4);

        // Middle mouse drag also orbits around pivot
        let pivot2 = cam.position + cam.forward() * cam.orbit_distance;
        input.begin_frame();
        input.on_key(KeyCode::LAlt, false);
        input.on_mouse_button(MouseButton::Left, false);
        input.on_mouse_button(MouseButton::Middle, true);
        input.on_mouse_delta(-80.0, 30.0);
        cam.update(&input, 0.016);
        assert!(((cam.position - pivot2).length() - cam.orbit_distance).abs() < 1e-4);

        let state = cam.to_camera_state(16.0 / 9.0);
        assert_vec3_near(state.position, cam.position, 1e-5);
        assert_vec3_near(state.forward(), cam.forward(), 1e-5);
    }
}
