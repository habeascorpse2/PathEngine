//! **Lyra — Batedora Arcana**: agile hooded alchemist-scout with velvet cloak and arcane glass lantern.

use engine_core::{DisneyMaterial, EntityId, LightData, LightKind, Transform};
use glam::{Quat, Vec2, Vec3};
use scene::{BodyKind, CharacterComp, ColliderShape, PhysicsComp, SceneGraph};

use crate::clips::{build_locomotion_clips, AnimStyle};
use crate::mesh_builder::{blend2_weight, euler_xyz, rigid_weight, SkinnedMeshBuilder};
use crate::skeleton::{bone, build_humanoid_skeleton, RigProportions};
use crate::spawn_utils::{spawn_character_from_spec, CharacterSpawnSpec};

/// Spawns **Lyra (Alquimista)** at `position` with full 18-bone rig, velvet mantle, leather
/// boots/bracers, gilded brass trim, refractive arcane glass lantern, glowing amber crystal,
/// and an attached `Point` light source.
pub fn spawn_lyra(scene: &mut SceneGraph, position: Vec3, active: bool) -> EntityId {
    let props = RigProportions::lyra();
    let skeleton = build_humanoid_skeleton("Lyra_Rig", "Mantle", &props);
    let clips = build_locomotion_clips("Lyra", &skeleton, AnimStyle::lyra());
    let p = &props.positions;

    // -------------------------------------------------------------------------
    // 1. Agile Slate Tunic & Leggings
    // -------------------------------------------------------------------------
    let mut tunic = SkinnedMeshBuilder::new("Lyra_AgileTunic");
    tunic.append_tapered_limb(
        p[bone::PELVIS] - Vec3::new(0.0, 0.02, 0.0),
        p[bone::SPINE],
        Vec2::new(0.115, 0.082),
        Vec2::new(0.100, 0.075),
        14,
        3,
        bone::PELVIS,
        bone::SPINE,
    );
    tunic.append_tapered_limb(
        p[bone::SPINE],
        p[bone::CHEST] + Vec3::new(0.0, 0.05, 0.0),
        Vec2::new(0.102, 0.076),
        Vec2::new(0.142, 0.095),
        16,
        4,
        bone::SPINE,
        bone::CHEST,
    );
    for (u_arm, f_arm, thigh) in [
        (bone::L_UPPER_ARM, bone::L_FOREARM, bone::L_THIGH),
        (bone::R_UPPER_ARM, bone::R_FOREARM, bone::R_THIGH),
    ] {
        tunic.append_tapered_limb(
            p[u_arm],
            p[f_arm],
            Vec2::new(0.048, 0.048),
            Vec2::new(0.038, 0.038),
            12,
            3,
            u_arm,
            f_arm,
        );
        tunic.append_tapered_limb(
            p[thigh],
            p[thigh + 1],
            Vec2::new(0.072, 0.076),
            Vec2::new(0.052, 0.055),
            14,
            4,
            thigh,
            thigh + 1,
        );
    }

    // -------------------------------------------------------------------------
    // 2. Warm Face & Neck
    // -------------------------------------------------------------------------
    let mut skin_mesh = SkinnedMeshBuilder::new("Lyra_FaceSkin");
    skin_mesh.append_tapered_limb(
        p[bone::NECK] - Vec3::new(0.0, 0.03, 0.0),
        p[bone::HEAD] - Vec3::new(0.0, 0.01, 0.0),
        Vec2::new(0.050, 0.050),
        Vec2::new(0.045, 0.046),
        12,
        2,
        bone::NECK,
        bone::HEAD,
    );
    skin_mesh.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, 0.02, -0.018),
        Vec3::new(0.078, 0.098, 0.088),
        Quat::IDENTITY,
        16,
        10,
        rigid_weight(bone::HEAD),
    );

    // -------------------------------------------------------------------------
    // 3. Hooded Velvet Mantle & Flowing Cloak
    // -------------------------------------------------------------------------
    let mut velvet = SkinnedMeshBuilder::new("Lyra_VelvetMantle");

    // Hood dome (slightly offset back so face remains open in front)
    velvet.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, 0.045, 0.028),
        Vec3::new(0.104, 0.122, 0.118),
        euler_xyz(-0.12, 0.0, 0.0),
        16,
        12,
        rigid_weight(bone::HEAD),
    );
    // Pointed hood peak at back
    velvet.append_beveled_plate(
        p[bone::HEAD] + Vec3::new(0.0, 0.055, 0.118),
        Vec3::new(0.056, 0.068, 0.055),
        0.018,
        euler_xyz(-0.42, 0.0, 0.0),
        rigid_weight(bone::HEAD),
    );

    // Draped shoulder cowl / mantle
    velvet.append_tapered_limb(
        p[bone::CHEST] + Vec3::new(-0.21, 0.06, 0.01),
        p[bone::CHEST] + Vec3::new(0.21, 0.06, 0.01),
        Vec2::new(0.085, 0.115),
        Vec2::new(0.085, 0.115),
        14,
        4,
        bone::CHEST,
        bone::CHEST,
    );
    // Sculpted flowing split cloak (Chest -> Mantle accessory)
    for sign in [-1.0_f32, 1.0_f32] {
        let rows = [
            (
                p[bone::ACCESSORY] + Vec3::new(sign * 0.08, 0.03, 0.01),
                0.095,
                0.012,
                blend2_weight(bone::CHEST, bone::ACCESSORY, 0.25),
            ),
            (
                p[bone::ACCESSORY] + Vec3::new(sign * 0.11, -0.26, 0.06),
                0.135,
                0.011,
                blend2_weight(bone::CHEST, bone::ACCESSORY, 0.65),
            ),
            (
                p[bone::ACCESSORY] + Vec3::new(sign * 0.14, -0.62, 0.11),
                0.165,
                0.010,
                blend2_weight(bone::CHEST, bone::ACCESSORY, 0.90),
            ),
            (
                p[bone::ACCESSORY] + Vec3::new(sign * 0.17, -0.96, 0.15),
                0.190,
                0.009,
                rigid_weight(bone::ACCESSORY),
            ),
        ];
        velvet.append_volumetric_cloak(&rows, 4, 0.025);
    }

    // Tailored tunic skirt panels around pelvis/hips
    let front_skirt = [
        (
            p[bone::PELVIS] + Vec3::new(0.0, 0.0, -0.09),
            0.115,
            0.010,
            rigid_weight(bone::PELVIS),
        ),
        (
            p[bone::PELVIS] + Vec3::new(0.0, -0.18, -0.115),
            0.145,
            0.009,
            blend2_weight(bone::PELVIS, bone::L_THIGH, 0.25),
        ),
        (
            p[bone::PELVIS] + Vec3::new(0.0, -0.34, -0.135),
            0.170,
            0.008,
            blend2_weight(bone::PELVIS, bone::R_THIGH, 0.35),
        ),
    ];
    velvet.append_volumetric_cloak(&front_skirt, 4, -0.022);

    // -------------------------------------------------------------------------
    // 4. Leather Boots, Bracers & Belts
    // -------------------------------------------------------------------------
    let mut leather = SkinnedMeshBuilder::new("Lyra_LeatherGear");

    // Waist belt & diagonal chest bandolier
    leather.append_beveled_plate(
        p[bone::PELVIS] + Vec3::new(0.0, 0.02, 0.0),
        Vec3::new(0.128, 0.042, 0.095),
        0.012,
        Quat::IDENTITY,
        rigid_weight(bone::PELVIS),
    );
    leather.append_beveled_plate(
        p[bone::CHEST] + Vec3::new(0.0, -0.04, 0.0),
        Vec3::new(0.034, 0.175, 0.108),
        0.008,
        euler_xyz(0.0, 0.0, 0.58),
        blend2_weight(bone::SPINE, bone::CHEST, 0.70),
    );

    for (_sign, f_arm, hand, shin, foot) in [
        (-1.0_f32, bone::L_FOREARM, bone::L_HAND, bone::L_SHIN, bone::L_FOOT),
        (1.0_f32, bone::R_FOREARM, bone::R_HAND, bone::R_SHIN, bone::R_FOOT),
    ] {
        // Leather forearm bracer & gloved hand
        leather.append_tapered_limb(
            p[f_arm],
            p[hand],
            Vec2::new(0.043, 0.043),
            Vec2::new(0.034, 0.034),
            12,
            3,
            f_arm,
            hand,
        );
        leather.append_ellipsoid(
            p[hand] - Vec3::new(0.0, 0.026, 0.0),
            Vec3::new(0.028, 0.044, 0.034),
            Quat::IDENTITY,
            10,
            6,
            rigid_weight(hand),
        );

        // Tall fitted leather boot + sole resting on y = 0.0
        leather.append_tapered_limb(
            p[shin] + Vec3::new(0.0, 0.02, 0.0),
            p[foot],
            Vec2::new(0.056, 0.058),
            Vec2::new(0.042, 0.046),
            14,
            4,
            shin,
            foot,
        );
        leather.append_beveled_plate(
            Vec3::new(p[foot].x, 0.038, p[foot].z - 0.038),
            Vec3::new(0.048, 0.038, 0.105),
            0.012,
            Quat::IDENTITY,
            rigid_weight(foot),
        );
    }

    // -------------------------------------------------------------------------
    // 5. Gilded Brass Trim & Hip Lantern Cage
    // -------------------------------------------------------------------------
    let mut brass = SkinnedMeshBuilder::new("Lyra_GildedBrass");

    // Belt buckle & shoulder mantle clasps
    brass.append_beveled_plate(
        p[bone::PELVIS] + Vec3::new(0.0, 0.02, -0.098),
        Vec3::new(0.036, 0.032, 0.014),
        0.005,
        Quat::IDENTITY,
        rigid_weight(bone::PELVIS),
    );
    for sign in [-1.0_f32, 1.0_f32] {
        brass.append_ellipsoid(
            p[bone::CHEST] + Vec3::new(sign * 0.125, 0.085, -0.078),
            Vec3::new(0.028, 0.028, 0.016),
            Quat::IDENTITY,
            10,
            6,
            rigid_weight(bone::CHEST),
        );
    }

    // Arcane Lantern center on right hip (Pelvis bone)
    let lantern_center = p[bone::PELVIS] + Vec3::new(0.21, -0.04, -0.04);
    let sw_pelvis = rigid_weight(bone::PELVIS);

    // Hanger strut from belt to lantern top
    brass.append_cylinder(
        p[bone::PELVIS] + Vec3::new(0.12, 0.02, -0.03),
        lantern_center + Vec3::new(0.0, 0.084, 0.0),
        0.007,
        0.007,
        8,
        sw_pelvis,
    );
    // Lantern cap & base
    brass.append_cylinder(
        lantern_center + Vec3::new(0.0, 0.052, 0.0),
        lantern_center + Vec3::new(0.0, 0.086, 0.0),
        0.056,
        0.016,
        12,
        sw_pelvis,
    );
    brass.append_cylinder(
        lantern_center + Vec3::new(0.0, -0.068, 0.0),
        lantern_center + Vec3::new(0.0, -0.050, 0.0),
        0.042,
        0.054,
        12,
        sw_pelvis,
    );
    // 4 vertical brass lantern struts
    for i in 0..4 {
        let ang = (i as f32 + 0.5) * std::f32::consts::FRAC_PI_2;
        let offset = Vec3::new(ang.cos() * 0.050, 0.0, ang.sin() * 0.050);
        brass.append_cylinder(
            lantern_center + offset + Vec3::new(0.0, -0.052, 0.0),
            lantern_center + offset + Vec3::new(0.0, 0.054, 0.0),
            0.005,
            0.005,
            6,
            sw_pelvis,
        );
    }

    // -------------------------------------------------------------------------
    // 6. Arcane Glass Lantern Housing (Refractive Transmission)
    // -------------------------------------------------------------------------
    let mut glass = SkinnedMeshBuilder::new("Lyra_ArcaneGlass");
    glass.append_cylinder(
        lantern_center + Vec3::new(0.0, -0.048, 0.0),
        lantern_center + Vec3::new(0.0, 0.050, 0.0),
        0.044,
        0.046,
        12,
        sw_pelvis,
    );

    // -------------------------------------------------------------------------
    // 7. Glowing Golden-Amber Arcane Crystal
    // -------------------------------------------------------------------------
    let mut crystal = SkinnedMeshBuilder::new("Lyra_AmberCrystal");
    crystal.append_octahedron(
        lantern_center,
        Vec3::new(0.025, 0.040, 0.025),
        sw_pelvis,
    );

    // Materials
    let mat_tunic = DisneyMaterial {
        name: "Lyra Agile Tunic".to_string(),
        base_color: [0.14, 0.16, 0.21],
        roughness: 0.65,
        sheen: 0.25,
        ..Default::default()
    };

    let mat_skin = DisneyMaterial {
        name: "Lyra Skin".to_string(),
        base_color: [0.84, 0.66, 0.56],
        roughness: 0.46,
        subsurface: 0.35,
        ..Default::default()
    };

    let mut mat_velvet = DisneyMaterial::velvet_cloth([0.16, 0.08, 0.34]);
    mat_velvet.name = "Lyra Velvet Mantle".to_string();

    let mat_leather = DisneyMaterial {
        name: "Lyra Umber Leather".to_string(),
        base_color: [0.28, 0.15, 0.09],
        roughness: 0.50,
        specular: 0.48,
        ..Default::default()
    };

    let mat_brass = DisneyMaterial {
        name: "Lyra Gilded Brass".to_string(),
        base_color: [0.92, 0.72, 0.28],
        metallic: 0.95,
        roughness: 0.20,
        ..Default::default()
    };

    let mat_glass = DisneyMaterial {
        name: "Lyra Arcane Glass".to_string(),
        base_color: [0.96, 0.99, 1.0],
        metallic: 0.0,
        roughness: 0.04,
        ior: 1.52,
        transmission: 0.92,
        ..Default::default()
    };

    let mat_crystal = DisneyMaterial {
        name: "Lyra Amber Crystal".to_string(),
        base_color: [1.0, 0.65, 0.15],
        roughness: 0.14,
        emission: [1.0, 0.65, 0.15],
        emission_strength: 10.0,
        ..Default::default()
    };

    let root = spawn_character_from_spec(
        scene,
        CharacterSpawnSpec {
            root_name: "Lyra",
            position,
            skeleton,
            clips,
            character: CharacterComp {
                character_id: "lyra".to_string(),
                display_name: "Lyra (Alquimista)".to_string(),
                move_speed: 5.5,
                sprint_speed: 9.2,
                jump_speed: 8.8,
                active,
            },
            physics: PhysicsComp {
                body_kind: BodyKind::Character,
                shape: ColliderShape::Capsule {
                    half_height: 0.52,
                    radius: 0.30,
                },
                mass: 60.0,
                friction: 0.5,
                restitution: 0.0,
            },
            parts: vec![
                ("Lyra_Tunic", tunic.build(), mat_tunic),
                ("Lyra_Face", skin_mesh.build(), mat_skin),
                ("Lyra_Mantle", velvet.build(), mat_velvet),
                ("Lyra_Leather", leather.build(), mat_leather),
                ("Lyra_Brass", brass.build(), mat_brass),
                ("Lyra_ArcaneGlass", glass.build(), mat_glass),
                ("Lyra_AmberCrystal", crystal.build(), mat_crystal),
            ],
        },
    );

    // Do not block point-light shadow rays with the refractive glass shell node.
    if let Some(glass_id) = scene
        .descendants(root)
        .into_iter()
        .find(|&id| scene.get(id).is_some_and(|n| n.name == "Lyra_ArcaneGlass"))
    {
        if let Some(mr) = scene
            .get_mut(glass_id)
            .and_then(|n| n.mesh_renderer.as_mut())
        {
            mr.cast_shadows = false;
        }
    }

    // Attach real Point Light at the lantern's location so Lyra illuminates nearby surfaces.
    let light_node = scene.create_node("Lyra_LanternLight", Some(root));
    if let Some(node) = scene.get_mut(light_node) {
        node.local_transform = Transform::from_position(lantern_center);
        node.light = Some(LightData {
            kind: LightKind::Point,
            color: [1.0, 0.68, 0.22],
            intensity: 8.0,
            range: 10.0,
            inner_cone: 0.3,
            outer_cone: 0.6,
        });
    }

    scene.propagate_transforms();
    scene.sync_prev_transforms();
    root
}
