//! **Marco — Herói 3D**: Mario 3D World-inspired chunky platformer hero with multi-material
//! Disney PBR outfit and live power-up visual transformations (`Normal`, `Super`, `Fire`, `BellCat`).

use engine_core::{DisneyMaterial, EntityId};
use glam::{Quat, Vec2, Vec3};
use scene::{BodyKind, CharacterComp, ColliderShape, PhysicsComp, SceneGraph};

use crate::clips::{build_locomotion_clips, AnimStyle};
use crate::mesh_builder::{euler_xyz, rigid_weight, SkinnedMeshBuilder};
use crate::skeleton::{bone, build_humanoid_skeleton, RigProportions};
use crate::spawn_utils::{spawn_character_from_spec, CharacterSpawnSpec};

/// Visual power-up form for **Marco**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerUpVisualForm {
    #[default]
    Normal,
    Super,
    Fire,
    BellCat,
}

/// Spawns **Marco (Herói 3D)** at `position` with full 18-bone rig, multi-material Disney PBR
/// outfit, physics collider, and 5 lively platformer locomotion clips.
pub fn spawn_marco(scene: &mut SceneGraph, position: Vec3, active: bool) -> EntityId {
    let props = RigProportions::marco();
    let skeleton = build_humanoid_skeleton("Marco_Rig", "BellCollar", &props);
    let clips = build_locomotion_clips("Marco", &skeleton, AnimStyle::marco());
    let p = &props.positions;

    // -------------------------------------------------------------------------
    // 1. Cap (Glossy red clearcoat dome + visor brim + front emblem)
    // -------------------------------------------------------------------------
    let mut cap = SkinnedMeshBuilder::new("Marco_Cap");
    // Cap crown sitting snugly on upper head
    cap.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, 0.11, 0.01),
        Vec3::new(0.195, 0.135, 0.215),
        euler_xyz(0.10, 0.0, 0.0),
        18,
        10,
        rigid_weight(bone::HEAD),
    );
    // Front visor brim facing -Z
    cap.append_beveled_plate(
        p[bone::HEAD] + Vec3::new(0.0, 0.055, -0.175),
        Vec3::new(0.145, 0.020, 0.085),
        0.012,
        euler_xyz(0.18, 0.0, 0.0),
        rigid_weight(bone::HEAD),
    );

    // -------------------------------------------------------------------------
    // 2. Skin (Head, plump nose, ears)
    // -------------------------------------------------------------------------
    let mut skin = SkinnedMeshBuilder::new("Marco_Skin");
    skin.append_ellipsoid(
        p[bone::HEAD],
        Vec3::new(0.175, 0.175, 0.178),
        Quat::IDENTITY,
        18,
        12,
        rigid_weight(bone::HEAD),
    );
    // Plump round nose facing -Z
    skin.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, -0.02, -0.178),
        Vec3::new(0.055, 0.044, 0.050),
        Quat::IDENTITY,
        12,
        8,
        rigid_weight(bone::HEAD),
    );
    // Ears
    for side in [-1.0_f32, 1.0_f32] {
        skin.append_ellipsoid(
            p[bone::HEAD] + Vec3::new(side * 0.175, -0.01, 0.01),
            Vec3::new(0.028, 0.046, 0.036),
            Quat::IDENTITY,
            10,
            6,
            rigid_weight(bone::HEAD),
        );
    }

    // -------------------------------------------------------------------------
    // 3. Hair, Mustache & Eyes
    // -------------------------------------------------------------------------
    let mut hair = SkinnedMeshBuilder::new("Marco_HairMustache");
    // Bushy mustache below nose
    for (ox, rz) in [(-0.042_f32, 0.22_f32), (0.042_f32, -0.22_f32)] {
        hair.append_ellipsoid(
            p[bone::HEAD] + Vec3::new(ox, -0.068, -0.162),
            Vec3::new(0.052, 0.026, 0.028),
            euler_xyz(0.0, 0.0, rz),
            10,
            6,
            rigid_weight(bone::HEAD),
        );
    }
    // Eyes & eyebrows facing -Z
    for side in [-1.0_f32, 1.0_f32] {
        hair.append_ellipsoid(
            p[bone::HEAD] + Vec3::new(side * 0.062, 0.032, -0.155),
            Vec3::new(0.024, 0.036, 0.020),
            Quat::IDENTITY,
            10,
            6,
            rigid_weight(bone::HEAD),
        );
        hair.append_beveled_plate(
            p[bone::HEAD] + Vec3::new(side * 0.064, 0.072, -0.156),
            Vec3::new(0.034, 0.012, 0.016),
            0.005,
            euler_xyz(0.0, 0.0, -side * 0.14),
            rigid_weight(bone::HEAD),
        );
    }
    // Back/side hair rim under cap
    hair.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, 0.02, 0.075),
        Vec3::new(0.168, 0.125, 0.115),
        Quat::IDENTITY,
        14,
        8,
        rigid_weight(bone::HEAD),
    );

    // -------------------------------------------------------------------------
    // 4. Shirt (Upper chest & sleeves)
    // -------------------------------------------------------------------------
    let mut shirt = SkinnedMeshBuilder::new("Marco_Shirt");
    shirt.append_tapered_limb(
        p[bone::SPINE],
        p[bone::CHEST] + Vec3::new(0.0, 0.06, 0.0),
        Vec2::new(0.165, 0.135),
        Vec2::new(0.178, 0.142),
        16,
        3,
        bone::SPINE,
        bone::CHEST,
    );
    for (u_arm, f_arm, hand) in [
        (bone::L_UPPER_ARM, bone::L_FOREARM, bone::L_HAND),
        (bone::R_UPPER_ARM, bone::R_FOREARM, bone::R_HAND),
    ] {
        shirt.append_ellipsoid(
            p[u_arm],
            Vec3::splat(0.076),
            Quat::IDENTITY,
            12,
            8,
            rigid_weight(u_arm),
        );
        shirt.append_tapered_limb(
            p[u_arm],
            p[f_arm],
            Vec2::new(0.072, 0.072),
            Vec2::new(0.062, 0.062),
            12,
            3,
            u_arm,
            f_arm,
        );
        shirt.append_tapered_limb(
            p[f_arm],
            p[hand],
            Vec2::new(0.060, 0.060),
            Vec2::new(0.052, 0.052),
            12,
            3,
            f_arm,
            hand,
        );
    }

    // -------------------------------------------------------------------------
    // 5. Overalls (Sturdy belly, straps, legs)
    // -------------------------------------------------------------------------
    let mut overalls = SkinnedMeshBuilder::new("Marco_Overalls");
    overalls.append_ellipsoid(
        p[bone::PELVIS] + Vec3::new(0.0, 0.04, -0.015),
        Vec3::new(0.185, 0.155, 0.165),
        Quat::IDENTITY,
        16,
        10,
        rigid_weight(bone::PELVIS),
    );
    // Front bib & shoulder straps
    overalls.append_beveled_plate(
        p[bone::CHEST] + Vec3::new(0.0, -0.05, -0.118),
        Vec3::new(0.115, 0.105, 0.036),
        0.014,
        Quat::IDENTITY,
        rigid_weight(bone::CHEST),
    );
    for side in [-1.0_f32, 1.0_f32] {
        overalls.append_beveled_plate(
            p[bone::CHEST] + Vec3::new(side * 0.088, 0.055, -0.02),
            Vec3::new(0.034, 0.072, 0.125),
            0.010,
            Quat::IDENTITY,
            rigid_weight(bone::CHEST),
        );
    }
    // Legs
    for (thigh, shin, foot) in [
        (bone::L_THIGH, bone::L_SHIN, bone::L_FOOT),
        (bone::R_THIGH, bone::R_SHIN, bone::R_FOOT),
    ] {
        overalls.append_tapered_limb(
            p[thigh],
            p[shin],
            Vec2::new(0.095, 0.095),
            Vec2::new(0.082, 0.082),
            14,
            3,
            thigh,
            shin,
        );
        overalls.append_tapered_limb(
            p[shin],
            p[foot] + Vec3::new(0.0, 0.03, 0.0),
            Vec2::new(0.080, 0.080),
            Vec2::new(0.072, 0.072),
            14,
            3,
            shin,
            foot,
        );
    }

    // -------------------------------------------------------------------------
    // 6. Golden Buttons & Cap Emblem Disc
    // -------------------------------------------------------------------------
    let mut buttons = SkinnedMeshBuilder::new("Marco_Buttons");
    for side in [-1.0_f32, 1.0_f32] {
        buttons.append_ellipsoid(
            p[bone::CHEST] + Vec3::new(side * 0.086, -0.01, -0.145),
            Vec3::new(0.024, 0.024, 0.014),
            Quat::IDENTITY,
            10,
            6,
            rigid_weight(bone::CHEST),
        );
    }
    buttons.append_ellipsoid(
        p[bone::HEAD] + Vec3::new(0.0, 0.125, -0.185),
        Vec3::new(0.044, 0.044, 0.016),
        Quat::IDENTITY,
        12,
        6,
        rigid_weight(bone::HEAD),
    );

    // -------------------------------------------------------------------------
    // 7. White Gloves
    // -------------------------------------------------------------------------
    let mut gloves = SkinnedMeshBuilder::new("Marco_Gloves");
    for hand in [bone::L_HAND, bone::R_HAND] {
        gloves.append_ellipsoid(
            p[hand] - Vec3::new(0.0, 0.02, 0.01),
            Vec3::new(0.068, 0.072, 0.072),
            Quat::IDENTITY,
            12,
            8,
            rigid_weight(hand),
        );
    }

    // -------------------------------------------------------------------------
    // 8. Sturdy Clearcoat Boots (soles flush at y = 0.0)
    // -------------------------------------------------------------------------
    let mut boots = SkinnedMeshBuilder::new("Marco_Boots");
    for foot in [bone::L_FOOT, bone::R_FOOT] {
        boots.append_beveled_plate(
            Vec3::new(p[foot].x, 0.055, p[foot].z - 0.035),
            Vec3::new(0.078, 0.055, 0.118),
            0.020,
            Quat::IDENTITY,
            rigid_weight(foot),
        );
    }

    let mat_cap = DisneyMaterial::clearcoat_paint([0.64, 0.045, 0.04]);
    let mat_skin = DisneyMaterial {
        name: "Marco_Skin".to_string(),
        base_color: [0.76, 0.48, 0.34],
        roughness: 0.48,
        subsurface: 0.38,
        specular: 0.35,
        ..Default::default()
    };
    let mat_hair = DisneyMaterial {
        name: "Marco_Hair".to_string(),
        base_color: [0.09, 0.045, 0.025],
        roughness: 0.56,
        specular: 0.35,
        ..Default::default()
    };
    let mat_shirt = DisneyMaterial {
        name: "Marco_Shirt".to_string(),
        base_color: [0.62, 0.045, 0.04],
        roughness: 0.74,
        sheen: 0.38,
        sheen_tint: 0.40,
        ..Default::default()
    };
    let mat_overalls = DisneyMaterial {
        name: "Marco_Overalls".to_string(),
        base_color: [0.055, 0.14, 0.48],
        roughness: 0.80,
        sheen: 0.45,
        sheen_tint: 0.30,
        ..Default::default()
    };
    let mat_buttons = DisneyMaterial::gold();
    let mat_gloves = DisneyMaterial {
        name: "Marco_Gloves".to_string(),
        base_color: [0.82, 0.82, 0.84],
        roughness: 0.78,
        sheen: 0.35,
        ..Default::default()
    };
    let mat_boots = DisneyMaterial {
        name: "Marco_Boots".to_string(),
        base_color: [0.22, 0.09, 0.035],
        roughness: 0.30,
        clearcoat: 0.45,
        clearcoat_roughness: 0.16,
        ..Default::default()
    };

    spawn_character_from_spec(
        scene,
        CharacterSpawnSpec {
            root_name: "Marco",
            position,
            skeleton,
            clips,
            character: CharacterComp {
                character_id: "marco".to_string(),
                display_name: "Marco (Herói 3D)".to_string(),
                move_speed: 6.2,
                sprint_speed: 9.8,
                jump_speed: 9.8,
                active,
            },
            physics: PhysicsComp {
                body_kind: BodyKind::Character,
                shape: ColliderShape::Capsule {
                    half_height: 0.45,
                    radius: 0.34,
                },
                mass: 70.0,
                friction: 0.6,
                restitution: 0.0,
            },
            parts: vec![
                ("Marco_Cap", cap.build(), mat_cap),
                ("Marco_Skin", skin.build(), mat_skin),
                ("Marco_HairMustache", hair.build(), mat_hair),
                ("Marco_Shirt", shirt.build(), mat_shirt),
                ("Marco_Overalls", overalls.build(), mat_overalls),
                ("Marco_Buttons", buttons.build(), mat_buttons),
                ("Marco_Gloves", gloves.build(), mat_gloves),
                ("Marco_Boots", boots.build(), mat_boots),
            ],
        },
    )
}

/// Updates Marco's Disney PBR outfit materials and scale live to reflect the active power-up form.
pub fn apply_marco_powerup_visual(
    scene: &mut SceneGraph,
    marco_root: EntityId,
    form: PowerUpVisualForm,
) {
    let target_scale = match form {
        PowerUpVisualForm::Normal => Vec3::ONE,
        PowerUpVisualForm::Super | PowerUpVisualForm::Fire | PowerUpVisualForm::BellCat => {
            Vec3::splat(1.18)
        }
    };
    if let Some(node) = scene.get_mut(marco_root) {
        node.local_transform.scale = target_scale;
    }

    let children = scene.descendants(marco_root);
    for cid in children {
        let Some((name, mat_id)) = scene
            .get(cid)
            .and_then(|n| n.mesh_renderer.map(|mr| (n.name.clone(), mr.material_id)))
        else {
            continue;
        };
        let Some(mat) = scene.get_material_mut(mat_id) else {
            continue;
        };
        match (name.as_str(), form) {
            ("Marco_Cap", PowerUpVisualForm::Normal | PowerUpVisualForm::Super) => {
                mat.base_color = [0.64, 0.045, 0.04];
                mat.emission_strength = 0.0;
                mat.sheen = 0.0;
                mat.clearcoat = 0.85;
            }
            ("Marco_Cap", PowerUpVisualForm::Fire) => {
                mat.base_color = [0.84, 0.84, 0.86];
                mat.emission = [1.0, 0.45, 0.10];
                mat.emission_strength = 0.22;
                mat.clearcoat = 0.9;
            }
            ("Marco_Cap", PowerUpVisualForm::BellCat) => {
                mat.base_color = [0.88, 0.56, 0.06];
                mat.emission = [1.0, 0.70, 0.16];
                mat.emission_strength = 0.18;
                mat.sheen = 0.85;
                mat.clearcoat = 0.2;
            }
            ("Marco_Shirt", PowerUpVisualForm::Normal | PowerUpVisualForm::Super) => {
                mat.base_color = [0.62, 0.045, 0.04];
                mat.emission_strength = 0.0;
            }
            ("Marco_Shirt", PowerUpVisualForm::Fire) => {
                mat.base_color = [0.84, 0.84, 0.86];
                mat.emission = [1.0, 0.42, 0.10];
                mat.emission_strength = 0.18;
            }
            ("Marco_Shirt", PowerUpVisualForm::BellCat) => {
                mat.base_color = [0.88, 0.54, 0.05];
                mat.sheen = 0.85;
                mat.emission_strength = 0.0;
            }
            ("Marco_Overalls", PowerUpVisualForm::Normal | PowerUpVisualForm::Super) => {
                mat.base_color = [0.055, 0.14, 0.48];
                mat.sheen = 0.45;
            }
            ("Marco_Overalls", PowerUpVisualForm::Fire) => {
                mat.base_color = [0.60, 0.05, 0.05];
                mat.sheen = 0.45;
            }
            ("Marco_Overalls", PowerUpVisualForm::BellCat) => {
                mat.base_color = [0.86, 0.68, 0.22];
                mat.sheen = 0.90;
            }
            ("Marco_Gloves", PowerUpVisualForm::Fire) => {
                mat.base_color = [0.88, 0.78, 0.60];
                mat.emission = [1.0, 0.45, 0.10];
                mat.emission_strength = 0.7;
            }
            ("Marco_Gloves", PowerUpVisualForm::BellCat) => {
                mat.base_color = [0.86, 0.78, 0.52];
                mat.emission_strength = 0.0;
                mat.sheen = 0.8;
            }
            ("Marco_Gloves", _) => {
                mat.base_color = [0.82, 0.82, 0.84];
                mat.emission_strength = 0.0;
            }
            _ => {}
        }
    }
    scene.propagate_transforms();
}
