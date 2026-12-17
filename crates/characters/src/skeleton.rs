//! 18-bone humanoid skeleton builder and rest-pose joint proportions for playable characters.

use engine_core::{Joint, Skeleton, Transform};
use glam::{Mat4, Vec3};

/// Canonical joint indices for PathGame's 18-bone humanoid rig.
pub mod bone {
    pub const PELVIS: usize = 0;
    pub const SPINE: usize = 1;
    pub const CHEST: usize = 2;
    pub const NECK: usize = 3;
    pub const HEAD: usize = 4;
    pub const L_UPPER_ARM: usize = 5;
    pub const L_FOREARM: usize = 6;
    pub const L_HAND: usize = 7;
    pub const R_UPPER_ARM: usize = 8;
    pub const R_FOREARM: usize = 9;
    pub const R_HAND: usize = 10;
    pub const L_THIGH: usize = 11;
    pub const L_SHIN: usize = 12;
    pub const L_FOOT: usize = 13;
    pub const R_THIGH: usize = 14;
    pub const R_SHIN: usize = 15;
    pub const R_FOOT: usize = 16;
    pub const ACCESSORY: usize = 17;
    pub const BONE_COUNT: usize = 18;
}

const JOINT_PARENTS: [Option<usize>; bone::BONE_COUNT] = [
    None,                    // 0: Pelvis
    Some(bone::PELVIS),      // 1: Spine
    Some(bone::SPINE),       // 2: Chest
    Some(bone::CHEST),       // 3: Neck
    Some(bone::NECK),        // 4: Head
    Some(bone::CHEST),       // 5: L_UpperArm
    Some(bone::L_UPPER_ARM), // 6: L_Forearm
    Some(bone::L_FOREARM),   // 7: L_Hand
    Some(bone::CHEST),       // 8: R_UpperArm
    Some(bone::R_UPPER_ARM), // 9: R_Forearm
    Some(bone::R_FOREARM),   // 10: R_Hand
    Some(bone::PELVIS),      // 11: L_Thigh
    Some(bone::L_THIGH),     // 12: L_Shin
    Some(bone::L_SHIN),      // 13: L_Foot
    Some(bone::PELVIS),      // 14: R_Thigh
    Some(bone::R_THIGH),     // 15: R_Shin
    Some(bone::R_SHIN),      // 16: R_Foot
    Some(bone::CHEST),       // 17: Accessory (CapeFin / Mantle)
];

/// World-space bind-pose joint positions for a humanoid character resting with feet on `y = 0`.
#[derive(Debug, Clone, Copy)]
pub struct RigProportions {
    pub positions: [Vec3; bone::BONE_COUNT],
}

impl RigProportions {
    /// Returns the tall, broad-shouldered proportions for **Aegis**.
    pub fn aegis() -> Self {
        Self {
            positions: [
                Vec3::new(0.0, 0.94, 0.0),    // 0: Pelvis
                Vec3::new(0.0, 1.12, 0.0),    // 1: Spine
                Vec3::new(0.0, 1.34, 0.0),    // 2: Chest
                Vec3::new(0.0, 1.50, 0.0),    // 3: Neck
                Vec3::new(0.0, 1.62, 0.0),    // 4: Head
                Vec3::new(-0.23, 1.43, 0.0),  // 5: L_UpperArm
                Vec3::new(-0.32, 1.16, 0.01), // 6: L_Forearm
                Vec3::new(-0.36, 0.91, -0.02),// 7: L_Hand
                Vec3::new(0.23, 1.43, 0.0),   // 8: R_UpperArm
                Vec3::new(0.32, 1.16, 0.01),  // 9: R_Forearm
                Vec3::new(0.36, 0.91, -0.02), // 10: R_Hand
                Vec3::new(-0.11, 0.90, 0.0),  // 11: L_Thigh
                Vec3::new(-0.11, 0.48, 0.0),  // 12: L_Shin
                Vec3::new(-0.11, 0.07, -0.02),// 13: L_Foot
                Vec3::new(0.11, 0.90, 0.0),   // 14: R_Thigh
                Vec3::new(0.11, 0.48, 0.0),   // 15: R_Shin
                Vec3::new(0.11, 0.07, -0.02), // 16: R_Foot
                Vec3::new(0.0, 1.38, 0.14),   // 17: CapeFin
            ],
        }
    }

    /// Returns the slender, agile proportions for **Lyra**.
    pub fn lyra() -> Self {
        Self {
            positions: [
                Vec3::new(0.0, 0.88, 0.0),    // 0: Pelvis
                Vec3::new(0.0, 1.04, 0.0),    // 1: Spine
                Vec3::new(0.0, 1.24, 0.0),    // 2: Chest
                Vec3::new(0.0, 1.39, 0.0),    // 3: Neck
                Vec3::new(0.0, 1.50, 0.0),    // 4: Head
                Vec3::new(-0.18, 1.33, 0.0),  // 5: L_UpperArm
                Vec3::new(-0.25, 1.08, 0.01), // 6: L_Forearm
                Vec3::new(-0.29, 0.85, -0.02),// 7: L_Hand
                Vec3::new(0.18, 1.33, 0.0),   // 8: R_UpperArm
                Vec3::new(0.25, 1.08, 0.01),  // 9: R_Forearm
                Vec3::new(0.29, 0.85, -0.02), // 10: R_Hand
                Vec3::new(-0.09, 0.85, 0.0),  // 11: L_Thigh
                Vec3::new(-0.09, 0.45, 0.0),  // 12: L_Shin
                Vec3::new(-0.09, 0.06, -0.02),// 13: L_Foot
                Vec3::new(0.09, 0.85, 0.0),   // 14: R_Thigh
                Vec3::new(0.09, 0.45, 0.0),   // 15: R_Shin
                Vec3::new(0.09, 0.06, -0.02), // 16: R_Foot
                Vec3::new(0.0, 1.32, 0.10),   // 17: Mantle
            ],
        }
    }

    /// Returns the compact, chunky, expressive toy-box platformer proportions for **Marco**.
    pub fn marco() -> Self {
        Self {
            positions: [
                Vec3::new(0.0, 0.62, 0.0),    // 0: Pelvis
                Vec3::new(0.0, 0.78, 0.0),    // 1: Spine
                Vec3::new(0.0, 0.96, 0.0),    // 2: Chest
                Vec3::new(0.0, 1.11, 0.0),    // 3: Neck
                Vec3::new(0.0, 1.24, 0.0),    // 4: Head
                Vec3::new(-0.22, 1.02, 0.0),  // 5: L_UpperArm
                Vec3::new(-0.31, 0.80, -0.02),// 6: L_Forearm
                Vec3::new(-0.36, 0.62, -0.04),// 7: L_Hand
                Vec3::new(0.22, 1.02, 0.0),   // 8: R_UpperArm
                Vec3::new(0.31, 0.80, -0.02), // 9: R_Forearm
                Vec3::new(0.36, 0.62, -0.04), // 10: R_Hand
                Vec3::new(-0.11, 0.58, 0.0),  // 11: L_Thigh
                Vec3::new(-0.11, 0.32, 0.0),  // 12: L_Shin
                Vec3::new(-0.11, 0.07, -0.02),// 13: L_Foot
                Vec3::new(0.11, 0.58, 0.0),   // 14: R_Thigh
                Vec3::new(0.11, 0.32, 0.0),   // 15: R_Shin
                Vec3::new(0.11, 0.07, -0.02), // 16: R_Foot
                Vec3::new(0.0, 1.02, 0.14),   // 17: BellCollar / CapeTag
            ],
        }
    }
}

/// Builds an 18-bone [`Skeleton`] with exact local rest transforms and inverse bind matrices.
pub fn build_humanoid_skeleton(
    rig_name: &str,
    accessory_bone_name: &str,
    props: &RigProportions,
) -> Skeleton {
    let names = [
        "Pelvis",
        "Spine",
        "Chest",
        "Neck",
        "Head",
        "L_UpperArm",
        "L_Forearm",
        "L_Hand",
        "R_UpperArm",
        "R_Forearm",
        "R_Hand",
        "L_Thigh",
        "L_Shin",
        "L_Foot",
        "R_Thigh",
        "R_Shin",
        "R_Foot",
        accessory_bone_name,
    ];

    let mut world_mats = [Mat4::IDENTITY; bone::BONE_COUNT];
    let mut joints = Vec::with_capacity(bone::BONE_COUNT);

    for i in 0..bone::BONE_COUNT {
        let parent = JOINT_PARENTS[i];
        let local_pos = match parent {
            Some(p) => props.positions[i] - props.positions[p],
            None => props.positions[i],
        };
        let rest_local = Transform::from_position(local_pos);
        let world_mat = match parent {
            Some(p) => world_mats[p] * rest_local.to_matrix(),
            None => rest_local.to_matrix(),
        };
        world_mats[i] = world_mat;

        joints.push(Joint {
            name: names[i].to_string(),
            parent,
            inverse_bind_matrix: world_mat.inverse(),
            rest_local,
        });
    }

    Skeleton {
        name: rig_name.to_string(),
        joints,
    }
}
