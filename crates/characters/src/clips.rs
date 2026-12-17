//! Procedural skeletal animation clip generators (`Idle`, `Walk`, `Run`, `Jump`, `Fall`)
//! tailored to each character's weight and personality.

use std::f32::consts::TAU;

use engine_core::{AnimationClip, Interpolation, JointChannel, KeyframeTrack, Skeleton};
use glam::{Quat, Vec3};

use crate::skeleton::bone;

/// Per-character animation personality tuning parameters.
#[derive(Debug, Clone, Copy)]
pub struct AnimStyle {
    pub idle_duration: f32,
    pub walk_duration: f32,
    pub run_duration: f32,
    pub idle_bob: f32,
    pub walk_stride_hip: f32,
    pub walk_knee_bend: f32,
    pub walk_arm_swing: f32,
    pub walk_bob: f32,
    pub walk_twist: f32,
    pub run_stride_hip: f32,
    pub run_knee_bend: f32,
    pub run_arm_swing: f32,
    pub run_lean: f32,
    pub run_bob: f32,
    pub run_twist: f32,
    pub arm_splay: f32,
    pub cape_billow: f32,
}

impl AnimStyle {
    /// Heavy, grounded, disciplined cybernetic vanguard cadence.
    pub fn aegis() -> Self {
        Self {
            idle_duration: 2.6,
            walk_duration: 1.05,
            run_duration: 0.68,
            idle_bob: 0.014,
            walk_stride_hip: 0.42,
            walk_knee_bend: 0.62,
            walk_arm_swing: 0.34,
            walk_bob: 0.025,
            walk_twist: 0.08,
            run_stride_hip: 0.72,
            run_knee_bend: 1.05,
            run_arm_swing: 0.78,
            run_lean: 0.18,
            run_bob: 0.055,
            run_twist: 0.14,
            arm_splay: 0.08,
            cape_billow: 0.28,
        }
    }

    /// Light, agile, springy arcane scout cadence.
    pub fn lyra() -> Self {
        Self {
            idle_duration: 2.2,
            walk_duration: 0.90,
            run_duration: 0.56,
            idle_bob: 0.020,
            walk_stride_hip: 0.48,
            walk_knee_bend: 0.72,
            walk_arm_swing: 0.44,
            walk_bob: 0.032,
            walk_twist: 0.12,
            run_stride_hip: 0.85,
            run_knee_bend: 1.22,
            run_arm_swing: 0.92,
            run_lean: 0.24,
            run_bob: 0.070,
            run_twist: 0.19,
            arm_splay: 0.05,
            cape_billow: 0.48,
        }
    }

    /// Energetic, bouncy 3D platformer hero cadence for **Marco**.
    pub fn marco() -> Self {
        Self {
            idle_duration: 1.9,
            walk_duration: 0.78,
            run_duration: 0.46,
            idle_bob: 0.024,
            walk_stride_hip: 0.52,
            walk_knee_bend: 0.80,
            walk_arm_swing: 0.55,
            walk_bob: 0.038,
            walk_twist: 0.14,
            run_stride_hip: 0.92,
            run_knee_bend: 1.30,
            run_arm_swing: 1.05,
            run_lean: 0.28,
            run_bob: 0.075,
            run_twist: 0.20,
            arm_splay: 0.18,
            cape_billow: 0.38,
        }
    }
}

fn rot_channel(joint_index: usize, times: Vec<f32>, values: Vec<Quat>) -> JointChannel {
    JointChannel {
        joint_index,
        translation: None,
        rotation: Some(KeyframeTrack {
            times,
            values,
            interpolation: Interpolation::Linear,
        }),
        scale: None,
    }
}

fn tr_rot_channel(
    joint_index: usize,
    times: Vec<f32>,
    translations: Vec<Vec3>,
    rotations: Vec<Quat>,
) -> JointChannel {
    JointChannel {
        joint_index,
        translation: Some(KeyframeTrack {
            times: times.clone(),
            values: translations,
            interpolation: Interpolation::Linear,
        }),
        rotation: Some(KeyframeTrack {
            times,
            values: rotations,
            interpolation: Interpolation::Linear,
        }),
        scale: None,
    }
}

#[inline]
fn rx(angle: f32) -> Quat {
    Quat::from_rotation_x(angle)
}

#[inline]
fn ry(angle: f32) -> Quat {
    Quat::from_rotation_y(angle)
}

#[inline]
fn rz(angle: f32) -> Quat {
    Quat::from_rotation_z(angle)
}

/// Builds the 5 locomotion clips (`Idle`, `Walk`, `Run`, `Jump`, `Fall`) for a character.
pub fn build_locomotion_clips(
    prefix: &str,
    skeleton: &Skeleton,
    style: AnimStyle,
) -> [AnimationClip; 5] {
    let pelvis_base = skeleton.joints[bone::PELVIS].rest_local.position;
    [
        build_idle_clip(prefix, pelvis_base, style),
        build_stride_clip(&format!("{prefix}_Walk"), pelvis_base, style, false),
        build_stride_clip(&format!("{prefix}_Run"), pelvis_base, style, true),
        build_jump_clip(prefix, pelvis_base, style),
        build_fall_clip(prefix, pelvis_base, style),
    ]
}

fn build_idle_clip(prefix: &str, pelvis_base: Vec3, s: AnimStyle) -> AnimationClip {
    let dur = s.idle_duration;
    let steps = 8usize;
    let mut times = Vec::with_capacity(steps + 1);
    let mut pelvis_pos = Vec::with_capacity(steps + 1);
    let mut pelvis_rot = Vec::with_capacity(steps + 1);
    let mut chest_rot = Vec::with_capacity(steps + 1);
    let mut head_rot = Vec::with_capacity(steps + 1);
    let mut l_arm_rot = Vec::with_capacity(steps + 1);
    let mut r_arm_rot = Vec::with_capacity(steps + 1);
    let mut l_fore_rot = Vec::with_capacity(steps + 1);
    let mut r_fore_rot = Vec::with_capacity(steps + 1);
    let mut acc_rot = Vec::with_capacity(steps + 1);

    for i in 0..=steps {
        let u = (i % steps) as f32 / steps as f32;
        let t = i as f32 / steps as f32 * dur;
        let breath = (u * TAU).sin();
        let sway = (u * TAU * 0.5).sin();

        times.push(t);
        pelvis_pos.push(pelvis_base + Vec3::new(0.0, breath * s.idle_bob, 0.0));
        pelvis_rot.push(ry(sway * 0.03));
        chest_rot.push(rx(-0.02 + breath * 0.035));
        head_rot.push(rx(0.02 - breath * 0.02) * ry(-sway * 0.03));
        l_arm_rot.push(rz(-s.arm_splay) * rx(0.04 + breath * 0.03));
        r_arm_rot.push(rz(s.arm_splay) * rx(0.04 + breath * 0.03));
        l_fore_rot.push(rx(0.18 + breath * 0.03));
        r_fore_rot.push(rx(0.18 + breath * 0.03));
        acc_rot.push(rx(-0.08 - breath.abs() * 0.05));
    }

    AnimationClip {
        name: format!("{prefix}_Idle"),
        duration: dur,
        looping: true,
        channels: vec![
            tr_rot_channel(bone::PELVIS, times.clone(), pelvis_pos, pelvis_rot),
            rot_channel(bone::CHEST, times.clone(), chest_rot),
            rot_channel(bone::HEAD, times.clone(), head_rot),
            rot_channel(bone::L_UPPER_ARM, times.clone(), l_arm_rot),
            rot_channel(bone::R_UPPER_ARM, times.clone(), r_arm_rot),
            rot_channel(bone::L_FOREARM, times.clone(), l_fore_rot),
            rot_channel(bone::R_FOREARM, times.clone(), r_fore_rot),
            rot_channel(bone::ACCESSORY, times, acc_rot),
        ],
    }
}

fn build_stride_clip(
    clip_name: &str,
    pelvis_base: Vec3,
    s: AnimStyle,
    is_run: bool,
) -> AnimationClip {
    let dur = if is_run { s.run_duration } else { s.walk_duration };
    let hip_amp = if is_run { s.run_stride_hip } else { s.walk_stride_hip };
    let knee_amp = if is_run { s.run_knee_bend } else { s.walk_knee_bend };
    let arm_amp = if is_run { s.run_arm_swing } else { s.walk_arm_swing };
    let bob_amp = if is_run { s.run_bob } else { s.walk_bob };
    let twist_amp = if is_run { s.run_twist } else { s.walk_twist };
    let lean = if is_run { s.run_lean } else { 0.05 };
    let elbow_base = if is_run { 1.15 } else { 0.36 };
    let cape_base = if is_run { s.cape_billow } else { s.cape_billow * 0.45 };

    // 16 samples per cycle ensures smooth arcs; phase 0.0 & 0.5 correspond to foot strikes.
    let steps = 16usize;
    let mut times = Vec::with_capacity(steps + 1);
    let mut pelvis_pos = Vec::with_capacity(steps + 1);
    let mut pelvis_rot = Vec::with_capacity(steps + 1);
    let mut spine_rot = Vec::with_capacity(steps + 1);
    let mut chest_rot = Vec::with_capacity(steps + 1);
    let mut head_rot = Vec::with_capacity(steps + 1);
    let mut l_thigh = Vec::with_capacity(steps + 1);
    let mut l_shin = Vec::with_capacity(steps + 1);
    let mut l_foot = Vec::with_capacity(steps + 1);
    let mut r_thigh = Vec::with_capacity(steps + 1);
    let mut r_shin = Vec::with_capacity(steps + 1);
    let mut r_foot = Vec::with_capacity(steps + 1);
    let mut l_arm = Vec::with_capacity(steps + 1);
    let mut l_fore = Vec::with_capacity(steps + 1);
    let mut r_arm = Vec::with_capacity(steps + 1);
    let mut r_fore = Vec::with_capacity(steps + 1);
    let mut acc_rot = Vec::with_capacity(steps + 1);

    for i in 0..=steps {
        let phase = (i % steps) as f32 / steps as f32;
        let t = i as f32 / steps as f32 * dur;
        let theta = phase * TAU;

        // At phase 0.0: cos = +1 => Left thigh forward (+hip_amp), Right thigh back (-hip_amp).
        // At phase 0.5: cos = -1 => Right thigh forward (+hip_amp), Left thigh back (-hip_amp).
        let stride_cos = theta.cos();
        let stride_sin = theta.sin();

        // Double-frequency vertical bob: lowest on contact (phase 0.0 & 0.5), highest on passing (0.25 & 0.75).
        let bob = -(theta * 2.0).cos() * bob_amp;
        let pelvis_drop = if is_run { -0.04 } else { -0.015 };

        times.push(t);
        pelvis_pos.push(pelvis_base + Vec3::new(0.0, pelvis_drop + bob, 0.0));
        pelvis_rot.push(ry(-stride_cos * twist_amp * 0.5) * rz(stride_sin * 0.03));
        spine_rot.push(rx(-lean * 0.45));
        chest_rot.push(rx(-lean * 0.55) * ry(stride_cos * twist_amp));
        head_rot.push(rx(lean * 0.75) * ry(-stride_cos * twist_amp * 0.5));

        // Left leg: swings forward as cos > 0, bends knee during swing recovery (sin < 0 -> phase 0.5..1.0)
        let l_hip_ang = stride_cos * hip_amp;
        let l_swing = (-stride_sin).max(0.0);
        let l_knee_ang = -0.10 - l_swing * knee_amp;
        let l_ankle_ang = stride_cos * 0.18 + l_swing * 0.25;

        // Right leg: opposite half-cycle
        let r_hip_ang = -stride_cos * hip_amp;
        let r_swing = stride_sin.max(0.0);
        let r_knee_ang = -0.10 - r_swing * knee_amp;
        let r_ankle_ang = -stride_cos * 0.18 + r_swing * 0.25;

        l_thigh.push(rx(l_hip_ang));
        l_shin.push(rx(l_knee_ang));
        l_foot.push(rx(l_ankle_ang));

        r_thigh.push(rx(r_hip_ang));
        r_shin.push(rx(r_knee_ang));
        r_foot.push(rx(r_ankle_ang));

        // Counter-swing arms: Right arm forward when Left leg forward
        l_arm.push(rz(-s.arm_splay) * rx(-stride_cos * arm_amp));
        r_arm.push(rz(s.arm_splay) * rx(stride_cos * arm_amp));
        l_fore.push(rx(elbow_base + (-stride_cos).max(0.0) * 0.25));
        r_fore.push(rx(elbow_base + stride_cos.max(0.0) * 0.25));

        acc_rot.push(rx(-cape_base - (theta * 2.0).sin().abs() * 0.12));
    }

    AnimationClip {
        name: clip_name.to_string(),
        duration: dur,
        looping: true,
        channels: vec![
            tr_rot_channel(bone::PELVIS, times.clone(), pelvis_pos, pelvis_rot),
            rot_channel(bone::SPINE, times.clone(), spine_rot),
            rot_channel(bone::CHEST, times.clone(), chest_rot),
            rot_channel(bone::HEAD, times.clone(), head_rot),
            rot_channel(bone::L_THIGH, times.clone(), l_thigh),
            rot_channel(bone::L_SHIN, times.clone(), l_shin),
            rot_channel(bone::L_FOOT, times.clone(), l_foot),
            rot_channel(bone::R_THIGH, times.clone(), r_thigh),
            rot_channel(bone::R_SHIN, times.clone(), r_shin),
            rot_channel(bone::R_FOOT, times.clone(), r_foot),
            rot_channel(bone::L_UPPER_ARM, times.clone(), l_arm),
            rot_channel(bone::L_FOREARM, times.clone(), l_fore),
            rot_channel(bone::R_UPPER_ARM, times.clone(), r_arm),
            rot_channel(bone::R_FOREARM, times.clone(), r_fore),
            rot_channel(bone::ACCESSORY, times, acc_rot),
        ],
    }
}

fn build_jump_clip(prefix: &str, pelvis_base: Vec3, s: AnimStyle) -> AnimationClip {
    let dur = 0.45;
    let times = vec![0.0, 0.18, dur];

    AnimationClip {
        name: format!("{prefix}_Jump"),
        duration: dur,
        looping: false,
        channels: vec![
            tr_rot_channel(
                bone::PELVIS,
                times.clone(),
                vec![
                    pelvis_base + Vec3::new(0.0, -0.05, 0.0),
                    pelvis_base + Vec3::new(0.0, 0.04, 0.0),
                    pelvis_base + Vec3::new(0.0, 0.06, 0.0),
                ],
                vec![rx(-0.08), rx(0.04), rx(0.06)],
            ),
            rot_channel(
                bone::CHEST,
                times.clone(),
                vec![rx(-0.18), rx(0.05), rx(0.08)],
            ),
            rot_channel(
                bone::L_THIGH,
                times.clone(),
                vec![rx(0.35), rx(0.65), rx(0.55)],
            ),
            rot_channel(
                bone::L_SHIN,
                times.clone(),
                vec![rx(-0.55), rx(-1.05), rx(-0.85)],
            ),
            rot_channel(
                bone::R_THIGH,
                times.clone(),
                vec![rx(-0.20), rx(0.18), rx(0.25)],
            ),
            rot_channel(
                bone::R_SHIN,
                times.clone(),
                vec![rx(-0.25), rx(-0.55), rx(-0.60)],
            ),
            rot_channel(
                bone::L_UPPER_ARM,
                times.clone(),
                vec![
                    rz(-s.arm_splay) * rx(-0.35),
                    rz(-s.arm_splay - 0.35) * rx(0.75),
                    rz(-s.arm_splay - 0.25) * rx(0.55),
                ],
            ),
            rot_channel(
                bone::R_UPPER_ARM,
                times.clone(),
                vec![
                    rz(s.arm_splay) * rx(-0.35),
                    rz(s.arm_splay + 0.35) * rx(0.75),
                    rz(s.arm_splay + 0.25) * rx(0.55),
                ],
            ),
            rot_channel(
                bone::L_FOREARM,
                times.clone(),
                vec![rx(0.45), rx(0.65), rx(0.55)],
            ),
            rot_channel(
                bone::R_FOREARM,
                times.clone(),
                vec![rx(0.45), rx(0.65), rx(0.55)],
            ),
            rot_channel(
                bone::ACCESSORY,
                times,
                vec![rx(-0.15), rx(-0.08), rx(-0.25)],
            ),
        ],
    }
}

fn build_fall_clip(prefix: &str, pelvis_base: Vec3, s: AnimStyle) -> AnimationClip {
    let dur = 0.6;
    let times = vec![0.0, 0.3, dur];

    AnimationClip {
        name: format!("{prefix}_Fall"),
        duration: dur,
        looping: true,
        channels: vec![
            tr_rot_channel(
                bone::PELVIS,
                times.clone(),
                vec![pelvis_base; 3],
                vec![rx(0.05); 3],
            ),
            rot_channel(bone::CHEST, times.clone(), vec![rx(-0.12), rx(-0.16), rx(-0.12)]),
            rot_channel(bone::L_THIGH, times.clone(), vec![rx(0.42), rx(0.48), rx(0.42)]),
            rot_channel(bone::L_SHIN, times.clone(), vec![rx(-0.70), rx(-0.78), rx(-0.70)]),
            rot_channel(bone::R_THIGH, times.clone(), vec![rx(0.18), rx(0.24), rx(0.18)]),
            rot_channel(bone::R_SHIN, times.clone(), vec![rx(-0.45), rx(-0.52), rx(-0.45)]),
            rot_channel(
                bone::L_UPPER_ARM,
                times.clone(),
                vec![
                    rz(-s.arm_splay - 0.55) * rx(0.35),
                    rz(-s.arm_splay - 0.65) * rx(0.45),
                    rz(-s.arm_splay - 0.55) * rx(0.35),
                ],
            ),
            rot_channel(
                bone::R_UPPER_ARM,
                times.clone(),
                vec![
                    rz(s.arm_splay + 0.55) * rx(0.35),
                    rz(s.arm_splay + 0.65) * rx(0.45),
                    rz(s.arm_splay + 0.55) * rx(0.35),
                ],
            ),
            rot_channel(bone::L_FOREARM, times.clone(), vec![rx(0.55), rx(0.65), rx(0.55)]),
            rot_channel(bone::R_FOREARM, times.clone(), vec![rx(0.55), rx(0.65), rx(0.55)]),
            rot_channel(
                bone::ACCESSORY,
                times,
                vec![
                    rx(-s.cape_billow - 0.35),
                    rx(-s.cape_billow - 0.52),
                    rx(-s.cape_billow - 0.35),
                ],
            ),
        ],
    }
}
