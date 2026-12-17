//! **Aegis — Guardião Cibernético**: heavily armored cybernetic vanguard character builder.

use engine_core::{DisneyMaterial, EntityId};
use glam::{Quat, Vec2, Vec3};
use scene::{BodyKind, CharacterComp, ColliderShape, PhysicsComp, SceneGraph};

use crate::clips::{build_locomotion_clips, AnimStyle};
use crate::mesh_builder::{
    blend2_weight, euler_xyz, rigid_weight, SkinnedMeshBuilder,
};
use crate::skeleton::{bone, build_humanoid_skeleton, RigProportions};
use crate::spawn_utils::{spawn_character_from_spec, CharacterSpawnSpec};

/// Spawns **Aegis (Vanguarda)** at `position` with full 18-bone rig, multi-material PBR
/// geometry, physics collider, and 5 locomotion clips.
pub fn spawn_aegis(scene: &mut SceneGraph, position: Vec3, active: bool) -> EntityId {
    let props = RigProportions::aegis();
    let skeleton = build_humanoid_skeleton("Aegis_Rig", "CapeFin", &props);
    let clips = build_locomotion_clips("Aegis", &skeleton, AnimStyle::aegis());
    let p = &props.positions;

    // -------------------------------------------------------------------------
    // 1. Matte Tactical Undersuit
    // -------------------------------------------------------------------------
    let mut undersuit = SkinnedMeshBuilder::new("Aegis_Undersuit");
    // Core abdomen & ribcage inner suit
    undersuit.append_tapered_limb(
        p[bone::PELVIS] - Vec3::new(0.0, 0.03, 0.0),
        p[bone::SPINE],
        Vec2::new(0.135, 0.095),
        Vec2::new(0.125, 0.090),
        14,
        3,
        bone::PELVIS,
        bone::SPINE,
    );
    undersuit.append_tapered_limb(
        p[bone::SPINE],
        p[bone::CHEST] + Vec3::new(0.0, 0.05, 0.0),
        Vec2::new(0.128, 0.092),
        Vec2::new(0.175, 0.115),
        16,
        4,
        bone::SPINE,
        bone::CHEST,
    );
    // Neck column
    undersuit.append_tapered_limb(
        p[bone::NECK] - Vec3::new(0.0, 0.04, 0.0),
        p[bone::HEAD] - Vec3::new(0.0, 0.02, 0.0),
        Vec2::new(0.068, 0.068),
        Vec2::new(0.056, 0.058),
        12,
        2,
        bone::NECK,
        bone::HEAD,
    );

    // Arms & Legs undersuit sleeves
    for (u_arm, f_arm, hand, thigh, shin, foot) in [
        (
            bone::L_UPPER_ARM,
            bone::L_FOREARM,
            bone::L_HAND,
            bone::L_THIGH,
            bone::L_SHIN,
            bone::L_FOOT,
        ),
        (
            bone::R_UPPER_ARM,
            bone::R_FOREARM,
            bone::R_HAND,
            bone::R_THIGH,
            bone::R_SHIN,
            bone::R_FOOT,
        ),
    ] {
        undersuit.append_ellipsoid(
            p[u_arm],
            Vec3::splat(0.068),
            Quat::IDENTITY,
            12,
            8,
            rigid_weight(u_arm),
        );
        undersuit.append_tapered_limb(
            p[u_arm],
            p[f_arm],
            Vec2::new(0.064, 0.064),
            Vec2::new(0.052, 0.052),
            12,
            3,
            u_arm,
            f_arm,
        );
        undersuit.append_tapered_limb(
            p[f_arm],
            p[hand],
            Vec2::new(0.050, 0.050),
            Vec2::new(0.040, 0.042),
            12,
            3,
            f_arm,
            hand,
        );
        undersuit.append_ellipsoid(
            p[hand] - Vec3::new(0.0, 0.03, 0.0),
            Vec3::new(0.036, 0.052, 0.042),
            Quat::IDENTITY,
            10,
            6,
            rigid_weight(hand),
        );

        undersuit.append_tapered_limb(
            p[thigh],
            p[shin],
            Vec2::new(0.092, 0.094),
            Vec2::new(0.068, 0.072),
            14,
            4,
            thigh,
            shin,
        );
        undersuit.append_tapered_limb(
            p[shin],
            p[foot],
            Vec2::new(0.066, 0.070),
            Vec2::new(0.048, 0.052),
            14,
            4,
            shin,
            foot,
        );
    }

    // -------------------------------------------------------------------------
    // 2. Brushed Titanium Armor (Beveled plates, helmet, pauldrons, greaves, fins)
    // -------------------------------------------------------------------------
    let mut armor = SkinnedMeshBuilder::new("Aegis_TitaniumArmor");

    // Front chestplate & upper collar gorget
    armor.append_beveled_plate(
        p[bone::CHEST] + Vec3::new(0.0, 0.01, -0.095),
        Vec3::new(0.175, 0.140, 0.048),
        0.022,
        euler_xyz(0.10, 0.0, 0.0),
        rigid_weight(bone::CHEST),
    );
    armor.append_beveled_plate(
        p[bone::CHEST] + Vec3::new(0.0, 0.115, -0.045),
        Vec3::new(0.115, 0.038, 0.075),
        0.014,
        euler_xyz(-0.18, 0.0, 0.0),
        blend2_weight(bone::CHEST, bone::NECK, 0.25),
    );
    // Back thoracic reactor housing
    armor.append_beveled_plate(
        p[bone::CHEST] + Vec3::new(0.0, 0.01, 0.115),
        Vec3::new(0.135, 0.135, 0.052),
        0.020,
        euler_xyz(-0.08, 0.0, 0.0),
        rigid_weight(bone::CHEST),
    );
    // Abdominal segmented belt plates
    armor.append_beveled_plate(
        p[bone::SPINE] + Vec3::new(0.0, -0.01, -0.075),
        Vec3::new(0.125, 0.068, 0.036),
        0.014,
        Quat::IDENTITY,
        rigid_weight(bone::SPINE),
    );
    // Pelvis utility belt & codpiece
    armor.append_beveled_plate(
        p[bone::PELVIS] + Vec3::new(0.0, 0.02, 0.0),
        Vec3::new(0.158, 0.052, 0.112),
        0.016,
        Quat::IDENTITY,
        rigid_weight(bone::PELVIS),
    );

    // Helmet shell + brow ridge + jaw guard
    armor.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, 0.035, 0.012),
        Vec3::new(0.114, 0.130, 0.128),
        Quat::IDENTITY,
        18,
        12,
        rigid_weight(bone::HEAD),
    );
    armor.append_beveled_plate(
        p[bone::HEAD] + Vec3::new(0.0, 0.085, -0.062),
        Vec3::new(0.082, 0.030, 0.055),
        0.010,
        euler_xyz(0.18, 0.0, 0.0),
        rigid_weight(bone::HEAD),
    );
    armor.append_beveled_plate(
        p[bone::HEAD] + Vec3::new(0.0, -0.042, -0.068),
        Vec3::new(0.076, 0.034, 0.050),
        0.012,
        euler_xyz(-0.15, 0.0, 0.0),
        rigid_weight(bone::HEAD),
    );

    // Twin aerodynamic back cape fins attached to Accessory (CapeFin) + Chest
    for sign in [-1.0_f32, 1.0_f32] {
        let rows = [
            (
                p[bone::ACCESSORY] + Vec3::new(sign * 0.10, 0.04, 0.04),
                0.065,
                0.016,
                blend2_weight(bone::CHEST, bone::ACCESSORY, 0.35),
            ),
            (
                p[bone::ACCESSORY] + Vec3::new(sign * 0.16, -0.26, 0.10),
                0.095,
                0.013,
                blend2_weight(bone::CHEST, bone::ACCESSORY, 0.75),
            ),
            (
                p[bone::ACCESSORY] + Vec3::new(sign * 0.21, -0.62, 0.16),
                0.048,
                0.008,
                rigid_weight(bone::ACCESSORY),
            ),
        ];
        armor.append_volumetric_cloak(&rows, 3, 0.015);
    }

    // Symmetrical limb armor (pauldrons, gauntlets, tassets, knee guards, shin greaves, boots)
    for (sign, u_arm, f_arm, thigh, shin, foot) in [
        (
            -1.0_f32,
            bone::L_UPPER_ARM,
            bone::L_FOREARM,
            bone::L_THIGH,
            bone::L_SHIN,
            bone::L_FOOT,
        ),
        (
            1.0_f32,
            bone::R_UPPER_ARM,
            bone::R_FOREARM,
            bone::R_THIGH,
            bone::R_SHIN,
            bone::R_FOOT,
        ),
    ] {
        // Layered shoulder pauldron
        armor.append_beveled_plate(
            p[u_arm] + Vec3::new(sign * 0.045, 0.035, 0.0),
            Vec3::new(0.092, 0.082, 0.092),
            0.022,
            euler_xyz(0.0, 0.0, -sign * 0.35),
            blend2_weight(bone::CHEST, u_arm, 0.75),
        );
        armor.append_beveled_plate(
            p[u_arm] + Vec3::new(sign * 0.062, -0.055, 0.0),
            Vec3::new(0.068, 0.056, 0.072),
            0.015,
            euler_xyz(0.0, 0.0, -sign * 0.20),
            rigid_weight(u_arm),
        );

        // Forearm gauntlet
        let fore_mid = p[f_arm].lerp(p[f_arm + 1], 0.45);
        armor.append_beveled_plate(
            fore_mid + Vec3::new(sign * 0.028, 0.0, -0.022),
            Vec3::new(0.050, 0.105, 0.052),
            0.014,
            euler_xyz(0.0, sign * 0.25, 0.0),
            rigid_weight(f_arm),
        );

        // Hip tasset + thigh plate
        let thigh_mid = p[thigh].lerp(p[shin], 0.45);
        armor.append_beveled_plate(
            p[thigh] + Vec3::new(sign * 0.088, -0.02, 0.0),
            Vec3::new(0.028, 0.095, 0.075),
            0.010,
            euler_xyz(0.0, 0.0, -sign * 0.16),
            blend2_weight(bone::PELVIS, thigh, 0.65),
        );
        armor.append_beveled_plate(
            thigh_mid + Vec3::new(0.0, 0.0, -0.055),
            Vec3::new(0.076, 0.125, 0.048),
            0.016,
            Quat::IDENTITY,
            rigid_weight(thigh),
        );

        // Knee guard
        armor.append_beveled_plate(
            p[shin] + Vec3::new(0.0, 0.02, -0.075),
            Vec3::new(0.058, 0.058, 0.036),
            0.014,
            euler_xyz(0.12, 0.0, 0.0),
            blend2_weight(thigh, shin, 0.70),
        );

        // Shin greave
        let shin_mid = p[shin].lerp(p[foot], 0.48);
        armor.append_beveled_plate(
            shin_mid + Vec3::new(0.0, 0.0, -0.032),
            Vec3::new(0.068, 0.145, 0.064),
            0.018,
            Quat::IDENTITY,
            rigid_weight(shin),
        );

        // Armored boot resting cleanly on y = 0.0
        armor.append_beveled_plate(
            Vec3::new(p[foot].x, 0.046, p[foot].z - 0.045),
            Vec3::new(0.064, 0.046, 0.122),
            0.014,
            Quat::IDENTITY,
            rigid_weight(foot),
        );
    }

    // -------------------------------------------------------------------------
    // 3. Clearcoat Sapphire Visor
    // -------------------------------------------------------------------------
    let mut visor = SkinnedMeshBuilder::new("Aegis_SapphireVisor");
    visor.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, 0.025, -0.062),
        Vec3::new(0.098, 0.042, 0.078),
        euler_xyz(-0.08, 0.0, 0.0),
        18,
        10,
        rigid_weight(bone::HEAD),
    );

    // -------------------------------------------------------------------------
    // 4. Emissive Cyan Core & Accents
    // -------------------------------------------------------------------------
    let mut core = SkinnedMeshBuilder::new("Aegis_EmissiveCore");
    // Chest arc-reactor core
    core.append_cylinder(
        p[bone::CHEST] + Vec3::new(0.0, 0.025, -0.130),
        p[bone::CHEST] + Vec3::new(0.0, 0.025, -0.156),
        0.046,
        0.036,
        16,
        rigid_weight(bone::CHEST),
    );
    // Back reactor turbine orb
    core.append_ellipsoid(
        p[bone::CHEST] + Vec3::new(0.0, 0.015, 0.172),
        Vec3::new(0.052, 0.065, 0.028),
        Quat::IDENTITY,
        14,
        10,
        rigid_weight(bone::CHEST),
    );
    // Helmet temple emitter strips & gauntlet emitters
    for sign in [-1.0_f32, 1.0_f32] {
        core.append_beveled_plate(
            p[bone::HEAD] + Vec3::new(sign * 0.112, 0.028, -0.005),
            Vec3::new(0.012, 0.022, 0.034),
            0.004,
            Quat::IDENTITY,
            rigid_weight(bone::HEAD),
        );
        let fore_mid = p[if sign < 0.0 { bone::L_FOREARM } else { bone::R_FOREARM }]
            .lerp(p[if sign < 0.0 { bone::L_HAND } else { bone::R_HAND }], 0.45);
        let f_bone = if sign < 0.0 {
            bone::L_FOREARM
        } else {
            bone::R_FOREARM
        };
        core.append_beveled_plate(
            fore_mid + Vec3::new(sign * 0.072, 0.0, -0.024),
            Vec3::new(0.010, 0.055, 0.014),
            0.003,
            Quat::IDENTITY,
            rigid_weight(f_bone),
        );
    }

    // Materials
    let mat_undersuit = DisneyMaterial {
        name: "Aegis Tactical Undersuit".to_string(),
        base_color: [0.10, 0.12, 0.16],
        metallic: 0.05,
        roughness: 0.72,
        specular: 0.35,
        ..Default::default()
    };

    let mat_titanium = DisneyMaterial {
        name: "Aegis Brushed Titanium".to_string(),
        base_color: [0.70, 0.75, 0.82],
        metallic: 0.94,
        roughness: 0.24,
        anisotropic: 0.65,
        ..Default::default()
    };

    let mat_visor = DisneyMaterial {
        name: "Aegis Sapphire Visor".to_string(),
        base_color: [0.04, 0.16, 0.48],
        metallic: 0.25,
        roughness: 0.08,
        clearcoat: 1.0,
        clearcoat_roughness: 0.02,
        ..Default::default()
    };

    let mat_cyan_core = DisneyMaterial {
        name: "Aegis Cyan Core".to_string(),
        base_color: [0.10, 0.90, 1.00],
        roughness: 0.20,
        emission: [0.10, 0.88, 1.00],
        emission_strength: 8.5,
        ..Default::default()
    };

    spawn_character_from_spec(
        scene,
        CharacterSpawnSpec {
            root_name: "Aegis",
            position,
            skeleton,
            clips,
            character: CharacterComp {
                character_id: "aegis".to_string(),
                display_name: "Aegis (Vanguarda)".to_string(),
                move_speed: 4.8,
                sprint_speed: 7.8,
                jump_speed: 8.2,
                active,
            },
            physics: PhysicsComp {
                body_kind: BodyKind::Character,
                shape: ColliderShape::Capsule {
                    half_height: 0.55,
                    radius: 0.35,
                },
                mass: 75.0,
                friction: 0.5,
                restitution: 0.0,
            },
            parts: vec![
                ("Aegis_Undersuit", undersuit.build(), mat_undersuit),
                ("Aegis_Armor", armor.build(), mat_titanium),
                ("Aegis_Visor", visor.build(), mat_visor),
                ("Aegis_Core", core.build(), mat_cyan_core),
            ],
        },
    )
}
