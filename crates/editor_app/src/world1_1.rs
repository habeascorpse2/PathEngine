//! Procedural construction of **"Colina do Sino — Fase 1-1"**, a Super Mario 3D World-inspired
//! 3D platformer diorama with Marco, interactive `?`/brick blocks, power-ups, coins,
//! 3 Green Stars, moving platforms, spring pads, animated enemies, and the Goal Flagpole.

use std::f32::consts::PI;

use engine_core::{
    DisneyMaterial, EntityId, LightData, LightKind, MaterialId, MeshId, TextureData, Transform,
};
use glam::{Quat, Vec3};
use scene::{
    create_box, create_cylinder, create_plane, create_uv_sphere, AudioComp, BodyKind,
    ColliderShape, MeshRendererComp, PhysicsComp, SceneGraph, ScriptComp,
};
use scripting::ConsoleLog;

use crate::showcase::configure_character_ground_alignment;

/// Reward hidden inside a `?` Question Block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionReward {
    Coin,
    SuperMushroom,
    FireFlower,
    SuperBell,
}

/// Interactive block classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    Question(QuestionReward),
    Brick,
    Used,
}

/// Interactive block record tracked by [`crate::platformer::PlatformerState`].
#[derive(Debug, Clone)]
pub struct WorldBlockMeta {
    pub entity_id: EntityId,
    pub kind: BlockKind,
    pub base_pos: Vec3,
    pub half_extents: Vec3,
    pub bump_timer: f32,
    pub broken: bool,
}

/// Oscillating platform record.
#[derive(Debug, Clone)]
pub struct MovingPlatformMeta {
    pub entity_id: EntityId,
    pub base_pos: Vec3,
    pub prev_pos: Vec3,
    pub half_extents: Vec3,
    pub axis: Vec3,
    pub amplitude: f32,
    pub speed: f32,
    pub phase: f32,
}

/// Bouncy spring pad record.
#[derive(Debug, Clone)]
pub struct SpringPadMeta {
    pub entity_id: EntityId,
    pub pos: Vec3,
    pub base_scale_y: f32,
    pub bounce_timer: f32,
}

/// Collectible coin record.
#[derive(Debug, Clone)]
pub struct CoinMeta {
    pub entity_id: EntityId,
    pub base_pos: Vec3,
    pub collected: bool,
}

/// Collectible Green Star (`EstrelaVerde`) record.
#[derive(Debug, Clone)]
pub struct GreenStarMeta {
    pub entity_id: EntityId,
    pub index: usize,
    pub base_pos: Vec3,
    pub collected: bool,
}

/// Enemy species in World 1-1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnemyKind {
    Goombo,
    Koopino,
    PiranhaPipe,
}

/// Enemy metadata & sculpted child references for live procedural animation.
#[derive(Debug, Clone)]
pub struct EnemySpawnMeta {
    pub entity_id: EntityId,
    pub kind: EnemyKind,
    pub spawn_pos: Vec3,
    pub patrol_axis: Vec3,
    pub patrol_range: f32,
    pub left_foot: Option<EntityId>,
    pub right_foot: Option<EntityId>,
    pub body_part: Option<EntityId>,
}

/// Complete scene & gameplay metadata emitted by [`build_world_1_1_scene`].
#[derive(Debug, Clone)]
pub struct World1_1Info {
    pub scene: SceneGraph,
    pub marco_id: EntityId,
    pub aegis_id: EntityId,
    pub lyra_id: EntityId,
    pub start_pos: Vec3,
    pub used_block_mat_id: MaterialId,
    pub coin_mesh_id: MeshId,
    pub coin_mat_id: MaterialId,
    pub blocks: Vec<WorldBlockMeta>,
    pub moving_platforms: Vec<MovingPlatformMeta>,
    pub springs: Vec<SpringPadMeta>,
    pub coins: Vec<CoinMeta>,
    pub green_stars: Vec<GreenStarMeta>,
    pub enemies: Vec<EnemySpawnMeta>,
    pub flagpole_base: Vec3,
    pub flagpole_height: f32,
    pub flag_entity_id: EntityId,
}

/// Builds **"Colina do Sino — Fase 1-1"** with Marco as the active player.
pub fn build_world_1_1_scene(console: &mut ConsoleLog) -> World1_1Info {
    let mut scene = SceneGraph::new();
    let root = scene.create_node("Fase_1_1_Colina_do_Sino", None);

    // -------------------------------------------------------------------------
    // 1. Procedural PBR Texture Triplets (Albedo sRGB + Normal + Metallic/Rough)
    // -------------------------------------------------------------------------
    let (grass_tex, grass_norm, grass_mr) = make_grass_pbr_textures();
    let (grass_tex, grass_norm, grass_mr) = (
        scene.add_texture(grass_tex),
        scene.add_texture(grass_norm),
        scene.add_texture(grass_mr),
    );
    let (path_tex, path_norm, path_mr) = make_sandstone_path_pbr_textures();
    let (path_tex, path_norm, path_mr) = (
        scene.add_texture(path_tex),
        scene.add_texture(path_norm),
        scene.add_texture(path_mr),
    );
    let (cliff_tex, cliff_norm, cliff_mr) = make_cliff_rock_pbr_textures();
    let (cliff_tex, cliff_norm, cliff_mr) = (
        scene.add_texture(cliff_tex),
        scene.add_texture(cliff_norm),
        scene.add_texture(cliff_mr),
    );
    let (question_tex, question_norm, question_mr) = make_question_block_pbr_textures();
    let (question_tex, question_norm, question_mr) = (
        scene.add_texture(question_tex),
        scene.add_texture(question_norm),
        scene.add_texture(question_mr),
    );
    let (brick_tex, brick_norm, brick_mr) = make_brick_pbr_textures();
    let (brick_tex, brick_norm, brick_mr) = (
        scene.add_texture(brick_tex),
        scene.add_texture(brick_norm),
        scene.add_texture(brick_mr),
    );
    let (used_tex, used_norm, used_mr) = make_used_block_pbr_textures();
    let (used_tex, used_norm, used_mr) = (
        scene.add_texture(used_tex),
        scene.add_texture(used_norm),
        scene.add_texture(used_mr),
    );
    let (bark_tex, bark_norm, bark_mr) = make_bark_pbr_textures();
    let (bark_tex, bark_norm, bark_mr) = (
        scene.add_texture(bark_tex),
        scene.add_texture(bark_norm),
        scene.add_texture(bark_mr),
    );

    // -------------------------------------------------------------------------
    // 2. Realistic Disney PBR Materials
    // -------------------------------------------------------------------------
    let grass_mat_id = scene.add_material(DisneyMaterial {
        name: "Grama_3DWorld".to_string(),
        base_color: [1.0, 1.0, 1.0],
        roughness: 1.0,
        specular: 0.42,
        sheen: 0.35,
        sheen_tint: 0.25,
        subsurface: 0.14,
        normal_scale: 0.85,
        base_color_tex: Some(grass_tex),
        normal_tex: Some(grass_norm),
        metallic_roughness_tex: Some(grass_mr),
        ..Default::default()
    });
    let cliff_mat_id = scene.add_material(DisneyMaterial {
        name: "Terra_Penhasco".to_string(),
        base_color: [0.95, 0.92, 0.88],
        roughness: 1.0,
        specular: 0.35,
        normal_scale: 1.10,
        base_color_tex: Some(cliff_tex),
        normal_tex: Some(cliff_norm),
        metallic_roughness_tex: Some(cliff_mr),
        ..Default::default()
    });
    let path_mat_id = scene.add_material(DisneyMaterial {
        name: "Trilha_Arenito".to_string(),
        base_color: [0.96, 0.94, 0.90],
        roughness: 1.0,
        specular: 0.48,
        normal_scale: 0.95,
        base_color_tex: Some(path_tex),
        normal_tex: Some(path_norm),
        metallic_roughness_tex: Some(path_mr),
        ..Default::default()
    });
    let question_mat_id = scene.add_material(DisneyMaterial {
        name: "Bloco_Interrogacao".to_string(),
        base_color: [1.0, 0.98, 0.94],
        metallic: 1.0,
        roughness: 1.0,
        specular: 0.75,
        clearcoat: 0.68,
        clearcoat_roughness: 0.10,
        normal_scale: 1.15,
        emission: [1.0, 0.68, 0.16],
        emission_strength: 0.18,
        base_color_tex: Some(question_tex),
        normal_tex: Some(question_norm),
        metallic_roughness_tex: Some(question_mr),
        ..Default::default()
    });
    let brick_mat_id = scene.add_material(DisneyMaterial {
        name: "Bloco_Tijolo".to_string(),
        base_color: [1.0, 0.98, 0.96],
        metallic: 1.0,
        roughness: 1.0,
        specular: 0.45,
        normal_scale: 1.25,
        base_color_tex: Some(brick_tex),
        normal_tex: Some(brick_norm),
        metallic_roughness_tex: Some(brick_mr),
        ..Default::default()
    });
    let used_block_mat_id = scene.add_material(DisneyMaterial {
        name: "Bloco_Usado".to_string(),
        base_color: [0.96, 0.94, 0.90],
        metallic: 1.0,
        roughness: 1.0,
        specular: 0.55,
        normal_scale: 1.10,
        base_color_tex: Some(used_tex),
        normal_tex: Some(used_norm),
        metallic_roughness_tex: Some(used_mr),
        ..Default::default()
    });
    let green_pipe_mat_id = scene.add_material(DisneyMaterial {
        name: "Cano_Verde_Esmaltado".to_string(),
        base_color: [0.035, 0.34, 0.08],
        metallic: 0.16,
        roughness: 0.22,
        specular: 0.72,
        clearcoat: 0.95,
        clearcoat_roughness: 0.05,
        ..Default::default()
    });
    let clear_pipe_mat_id = scene.add_material(DisneyMaterial {
        name: "Cano_Vidro_Cristal".to_string(),
        base_color: [0.90, 0.97, 1.0],
        roughness: 0.03,
        transmission: 0.94,
        ior: 1.51,
        specular: 0.85,
        ..Default::default()
    });
    let gold_mat_id = scene.add_material(DisneyMaterial::gold());
    let green_star_mat_id = scene.add_material(DisneyMaterial {
        name: "Estrela_Verde_Luminosa".to_string(),
        base_color: [0.08, 0.78, 0.26],
        metallic: 0.25,
        roughness: 0.14,
        clearcoat: 0.92,
        clearcoat_roughness: 0.04,
        emission: [0.18, 1.0, 0.40],
        emission_strength: 6.5,
        ..Default::default()
    });
    let platform_mat_id = scene.add_material(DisneyMaterial::clearcoat_paint([0.74, 0.30, 0.04]));
    let spring_red_mat_id = scene.add_material(DisneyMaterial::clearcoat_paint([0.64, 0.04, 0.05]));
    let steel_mat_id = scene.add_material(DisneyMaterial::brushed_steel());
    let wood_mat_id = scene.add_material(DisneyMaterial {
        name: "Tronco_Arvore".to_string(),
        base_color: [0.94, 0.90, 0.86],
        roughness: 1.0,
        specular: 0.30,
        normal_scale: 1.20,
        base_color_tex: Some(bark_tex),
        normal_tex: Some(bark_norm),
        metallic_roughness_tex: Some(bark_mr),
        ..Default::default()
    });
    let foliage_mat_id = scene.add_material(DisneyMaterial {
        name: "Copa_Arvore".to_string(),
        base_color: [0.05, 0.36, 0.09],
        roughness: 0.64,
        subsurface: 0.32,
        sheen: 0.25,
        ..Default::default()
    });
    let cloud_mat_id = scene.add_material(DisneyMaterial {
        name: "Nuvem_ToyBox".to_string(),
        base_color: [0.88, 0.91, 0.95],
        roughness: 0.78,
        subsurface: 0.72,
        ..Default::default()
    });
    let flag_mat_id = scene.add_material(DisneyMaterial::velvet_cloth([0.66, 0.05, 0.06]));
    let fortress_mat_id = scene.add_material(DisneyMaterial {
        name: "Pedra_Castelo_PBR".to_string(),
        base_color: [0.68, 0.64, 0.58],
        roughness: 0.78,
        specular: 0.42,
        normal_scale: 0.85,
        base_color_tex: Some(path_tex),
        normal_tex: Some(path_norm),
        ..Default::default()
    });

    // -------------------------------------------------------------------------
    // 3. Terrain & Platforms ("Colina do Sino")
    // -------------------------------------------------------------------------
    let terrain_group = scene.create_node("Terreno_Fase_1_1", Some(root));

    // Section A: Main Start & Valley Meadow (z in [-15.5 .. +19.5], top y = 0.0)
    add_terrain_box_tiled(
        &mut scene,
        terrain_group,
        "Prado_Inicial",
        Vec3::new(0.0, -0.5, 2.0),
        Vec3::new(9.5, 0.5, 17.5),
        grass_mat_id,
        [8.0, 14.0],
    );
    // Warm travertine cobblestone path strip along the center (tiled UVs)
    let mut path_geom = create_plane(3.2, 32.0, 4);
    for v in &mut path_geom.vertices {
        v.uv[0] *= 2.0;
        v.uv[1] *= 18.0;
    }
    let path_mesh = scene.add_mesh(path_geom);
    let path_node = scene.create_node("Caminho_Central", Some(terrain_group));
    if let Some(n) = scene.get_mut(path_node) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.015, 2.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: path_mesh,
            material_id: path_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    // Elevated Right Terrace in Valley (reachable via Spring #1)
    add_terrain_box_tiled(
        &mut scene,
        terrain_group,
        "Terraco_Elevado_Direita",
        Vec3::new(5.4, 1.3, -12.2),
        Vec3::new(2.4, 1.3, 2.4),
        grass_mat_id,
        [2.0, 2.0],
    );

    // Section B: Chasm Floor (safe lower floor so falling doesn't soft-lock, y = -3.0)
    add_terrain_box(
        &mut scene,
        terrain_group,
        "Vale_Inferior",
        Vec3::new(0.0, -3.5, -19.5),
        Vec3::new(11.0, 0.5, 5.5),
        cliff_mat_id,
    );

    // Section C: Bell Hill Elevated Plateau (z in [-23.5 .. -46.5], top y = 1.6)
    add_terrain_box_tiled(
        &mut scene,
        terrain_group,
        "Colina_do_Sino_Base",
        Vec3::new(0.0, 0.3, -35.0),
        Vec3::new(9.5, 1.3, 11.5),
        cliff_mat_id,
        [6.0, 2.0],
    );
    add_terrain_box_tiled(
        &mut scene,
        terrain_group,
        "Colina_do_Sino_Grama",
        Vec3::new(0.0, 1.55, -35.0),
        Vec3::new(9.6, 0.05, 11.6),
        grass_mat_id,
        [8.0, 10.0],
    );

    // High Secret Alcove on Left of Bell Hill (top y = 4.2, for Green Star #2)
    add_terrain_box(
        &mut scene,
        terrain_group,
        "Plataforma_Segredo_Estrela2",
        Vec3::new(-5.2, 4.0, -29.0),
        Vec3::new(1.8, 0.25, 1.8),
        platform_mat_id,
    );

    // Stepped Brick Staircase up to Goal Flagpole (z = -31.5 to -35.5)
    let stair_mat_id = brick_mat_id;
    for step in 0..5 {
        let h = 0.55 * (step as f32 + 1.0);
        let z = -31.2 - (step as f32) * 0.95;
        add_terrain_box(
            &mut scene,
            terrain_group,
            &format!("Escada_Tijolo_{}", step + 1),
            Vec3::new(0.0, 1.6 + h * 0.5, z),
            Vec3::new(2.2, h * 0.5, 0.5),
            stair_mat_id,
        );
    }

    // -------------------------------------------------------------------------
    // 4. Green Warp Pipes & Clear Glass Pipe
    // -------------------------------------------------------------------------
    let pipes_group = scene.create_node("Canos_Fase_1_1", Some(root));
    add_warp_pipe(
        &mut scene,
        pipes_group,
        "Cano_Verde_1",
        Vec3::new(4.2, 0.0, -3.5),
        1.5,
        0.78,
        green_pipe_mat_id,
    );
    add_warp_pipe(
        &mut scene,
        pipes_group,
        "Cano_Verde_2",
        Vec3::new(-5.0, 1.6, -26.5),
        1.4,
        0.78,
        green_pipe_mat_id,
    );

    // Clear Glass Pipe bridge on the left side of the valley
    let clear_pipe_mesh = scene.add_mesh(create_cylinder(0.75, 5.2, 24));
    let clear_pipe = scene.create_node("Cano_Transparente", Some(pipes_group));
    if let Some(n) = scene.get_mut(clear_pipe) {
        n.local_transform = Transform::from_trs(
            Vec3::new(-4.5, 1.15, -4.5),
            Quat::from_rotation_x(PI * 0.5),
            Vec3::ONE,
        );
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: clear_pipe_mesh,
            material_id: clear_pipe_mat_id,
            cast_shadows: false,
            dynamic_mesh: None,
        });
        n.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [0.75, 2.6, 0.75],
            },
            mass: 0.0,
            friction: 0.4,
            restitution: 0.0,
        });
    }

    // -------------------------------------------------------------------------
    // 5. Interactive `?` Question Blocks & Breakable Brick Blocks
    // -------------------------------------------------------------------------
    let blocks_group = scene.create_node("Blocos_Interativos", Some(root));
    let block_he = Vec3::splat(0.48);
    let block_mesh_id = scene.add_mesh(create_box(block_he));
    let mut blocks = Vec::new();

    let block_defs = [
        // Row 1 in Start Clearing (y = 2.65, z = 7.5)
        ("Bloco_Tijolo_1", Vec3::new(-1.55, 2.65, 7.5), BlockKind::Brick),
        (
            "Bloco_Interrogacao_Moeda1",
            Vec3::new(-0.52, 2.65, 7.5),
            BlockKind::Question(QuestionReward::Coin),
        ),
        (
            "Bloco_Interrogacao_Cogumelo",
            Vec3::new(0.52, 2.65, 7.5),
            BlockKind::Question(QuestionReward::SuperMushroom),
        ),
        ("Bloco_Tijolo_2", Vec3::new(1.55, 2.65, 7.5), BlockKind::Brick),
        // High bonus `?` block above Row 1
        (
            "Bloco_Interrogacao_Fogo",
            Vec3::new(0.0, 5.10, 7.5),
            BlockKind::Question(QuestionReward::FireFlower),
        ),
        // Valley row (z = -6.5)
        ("Bloco_Tijolo_3", Vec3::new(-1.05, 2.65, -6.5), BlockKind::Brick),
        (
            "Bloco_Interrogacao_Sino",
            Vec3::new(0.0, 2.65, -6.5),
            BlockKind::Question(QuestionReward::SuperBell),
        ),
        ("Bloco_Tijolo_4", Vec3::new(1.05, 2.65, -6.5), BlockKind::Brick),
        // Terrace brick on high right plateau
        ("Bloco_Tijolo_5", Vec3::new(5.4, 5.15, -12.2), BlockKind::Brick),
        // Bell Hill Plateau `?` block (y = 4.25, z = -25.2)
        (
            "Bloco_Interrogacao_Moeda2",
            Vec3::new(0.0, 4.25, -25.2),
            BlockKind::Question(QuestionReward::Coin),
        ),
        (
            "Bloco_Interrogacao_Fogo2",
            Vec3::new(1.10, 4.25, -25.2),
            BlockKind::Question(QuestionReward::FireFlower),
        ),
    ];

    for (name, pos, kind) in block_defs {
        let mat_id = match kind {
            BlockKind::Question(_) => question_mat_id,
            BlockKind::Brick => brick_mat_id,
            BlockKind::Used => used_block_mat_id,
        };
        let bid = scene.create_node(name, Some(blocks_group));
        if let Some(n) = scene.get_mut(bid) {
            n.local_transform = Transform::from_position(pos);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: block_mesh_id,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            n.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: block_he.to_array(),
                },
                mass: 0.0,
                friction: 0.5,
                restitution: 0.0,
            });
            match kind {
                BlockKind::Question(reward) => {
                    let reward_key = match reward {
                        QuestionReward::Coin => "coin",
                        QuestionReward::SuperMushroom => "super",
                        QuestionReward::FireFlower => "fire",
                        QuestionReward::SuperBell => "cat",
                    };
                    let tmpl = include_str!("../../../examples/ColinaDoSino/assets/scripts/question_block.rhai");
                    let src = tmpl.replacen(
                        "let REWARD = \"coin\";",
                        &format!("let REWARD = \"{reward_key}\";"),
                        1,
                    );
                    n.script = Some(ScriptComp {
                        name: "question_block".to_string(),
                        source: src,
                        enabled: true,
                    });
                }
                BlockKind::Brick => {
                    n.script = Some(ScriptComp {
                        name: "brick_block".to_string(),
                        source: include_str!("../../../examples/ColinaDoSino/assets/scripts/brick_block.rhai").to_string(),
                        enabled: true,
                    });
                }
                BlockKind::Used => {}
            }
        }
        blocks.push(WorldBlockMeta {
            entity_id: bid,
            kind,
            base_pos: pos,
            half_extents: block_he,
            bump_timer: 0.0,
            broken: false,
        });
    }

    // -------------------------------------------------------------------------
    // 6. Moving Floating Platforms & Spring Pads
    // -------------------------------------------------------------------------
    let mut moving_platforms = Vec::new();
    let plat_he = Vec3::new(1.65, 0.25, 1.35);
    let plat_mesh = scene.add_mesh(create_box(plat_he));
    for (idx, (pos, axis, amp, speed, phase)) in [
        (Vec3::new(-1.5, 0.45, -17.6), Vec3::X, 2.2, 1.35, 0.0),
        (Vec3::new(1.5, 1.05, -21.2), Vec3::X, 2.2, 1.35, PI),
    ]
    .into_iter()
    .enumerate()
    {
        let pid = scene.create_node(format!("Plataforma_Movel_{}", idx + 1), Some(root));
        if let Some(n) = scene.get_mut(pid) {
            n.local_transform = Transform::from_position(pos);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: plat_mesh,
                material_id: platform_mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            n.physics = Some(PhysicsComp {
                body_kind: BodyKind::Kinematic,
                shape: ColliderShape::Box {
                    half_extents: plat_he.to_array(),
                },
                mass: 0.0,
                friction: 0.8,
                restitution: 0.0,
            });
            let tmpl = include_str!("../../../examples/ColinaDoSino/assets/scripts/moving_platform.rhai");
            let src = tmpl
                .replacen("let AXIS_X = 1.0;", &format!("let AXIS_X = {:.3};", axis.x), 1)
                .replacen("let AXIS_Z = 0.0;", &format!("let AXIS_Z = {:.3};", axis.z), 1)
                .replacen("let AMPLITUDE = 2.2;", &format!("let AMPLITUDE = {:.3};", amp), 1)
                .replacen("let SPEED = 1.35;", &format!("let SPEED = {:.3};", speed), 1)
                .replacen("let PHASE = 0.0;", &format!("let PHASE = {:.4};", phase), 1);
            n.script = Some(ScriptComp {
                name: "moving_platform".to_string(),
                source: src,
                enabled: true,
            });
        }
        moving_platforms.push(MovingPlatformMeta {
            entity_id: pid,
            base_pos: pos,
            prev_pos: pos,
            half_extents: plat_he,
            axis,
            amplitude: amp,
            speed,
            phase,
        });
    }

    let mut springs = Vec::new();
    let spring_pad_mesh = scene.add_mesh(create_cylinder(0.62, 0.26, 20));
    for (idx, pos) in [
        Vec3::new(4.8, 0.13, -8.5),
        Vec3::new(-3.2, 1.73, -29.0),
    ]
    .into_iter()
    .enumerate()
    {
        let sid = scene.create_node(format!("Mola_{}", idx + 1), Some(root));
        if let Some(n) = scene.get_mut(sid) {
            n.local_transform = Transform::from_position(pos);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: spring_pad_mesh,
                material_id: spring_red_mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            n.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: CylinderShim {
                    half_height: 0.13,
                    radius: 0.62,
                }
                .into_collider(),
                mass: 0.0,
                friction: 0.6,
                restitution: 0.0,
            });
            n.script = Some(ScriptComp {
                name: "spring_pad".to_string(),
                source: include_str!("../../../examples/ColinaDoSino/assets/scripts/spring_pad.rhai").to_string(),
                enabled: true,
            });
        }
        springs.push(SpringPadMeta {
            entity_id: sid,
            pos,
            base_scale_y: 1.0,
            bounce_timer: 0.0,
        });
    }

    // -------------------------------------------------------------------------
    // 7. Gold Coins & 3 Glowing Green Stars (`EstrelaVerde`)
    // -------------------------------------------------------------------------
    let collectibles_group = scene.create_node("Coletaveis", Some(root));
    let coin_mesh_id = scene.add_mesh(create_cylinder(0.28, 0.09, 18));
    let coin_positions = [
        Vec3::new(0.0, 0.75, 10.6),
        Vec3::new(0.0, 0.75, 9.4),
        Vec3::new(-4.5, 2.35, -4.5),
        Vec3::new(5.4, 3.35, -13.0),
        Vec3::new(5.4, 3.35, -11.5),
        Vec3::new(-1.5, 1.35, -17.6),
        Vec3::new(1.5, 1.95, -21.2),
        Vec3::new(-0.8, 2.35, -27.5),
        Vec3::new(0.8, 2.35, -27.5),
        Vec3::new(0.0, 5.15, -35.2),
    ];
    let mut coins = Vec::with_capacity(coin_positions.len());
    for (idx, pos) in coin_positions.into_iter().enumerate() {
        let cid = scene.create_node(format!("Moeda_{}", idx + 1), Some(collectibles_group));
        if let Some(n) = scene.get_mut(cid) {
            n.local_transform = Transform::from_trs(
                pos,
                Quat::from_rotation_x(PI * 0.5),
                Vec3::ONE,
            );
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: coin_mesh_id,
                material_id: gold_mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            n.script = Some(ScriptComp {
                name: "coin_pickup".to_string(),
                source: include_str!("../../../examples/ColinaDoSino/assets/scripts/coin_pickup.rhai").to_string(),
                enabled: true,
            });
        }
        coins.push(CoinMeta {
            entity_id: cid,
            base_pos: pos,
            collected: false,
        });
    }

    let star_mesh_id = scene.add_mesh(create_green_star_mesh());
    let star_positions = [
        Vec3::new(-4.5, 2.75, -2.5),  // Star #1 above Clear Glass Pipe
        Vec3::new(-5.2, 5.05, -29.0), // Star #2 on High Secret Alcove
        Vec3::new(0.0, 5.85, -36.0),  // Star #3 above Brick Staircase summit
    ];
    let mut green_stars = Vec::with_capacity(3);
    for (idx, pos) in star_positions.into_iter().enumerate() {
        let sid = scene.create_node(format!("Estrela_Verde_{}", idx + 1), Some(collectibles_group));
        if let Some(n) = scene.get_mut(sid) {
            n.local_transform = Transform::from_position(pos);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: star_mesh_id,
                material_id: green_star_mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            n.light = Some(LightData {
                kind: LightKind::Point,
                color: [0.25, 1.0, 0.45],
                intensity: 3.5,
                range: 6.5,
                ..Default::default()
            });
            n.script = Some(ScriptComp {
                name: "green_star".to_string(),
                source: include_str!("../../../examples/ColinaDoSino/assets/scripts/green_star.rhai").to_string(),
                enabled: true,
            });
        }
        green_stars.push(GreenStarMeta {
            entity_id: sid,
            index: idx,
            base_pos: pos,
            collected: false,
        });
    }

    // -------------------------------------------------------------------------
    // 8. Animated Enemies (Goombos, Koopinos, Plantas no Cano)
    // -------------------------------------------------------------------------
    let enemies_group = scene.create_node("Inimigos", Some(root));
    let mut enemies = Vec::new();
    for (idx, (pos, axis, range)) in [
        (Vec3::new(-1.4, 0.0, 4.8), Vec3::X, 2.6),
        (Vec3::new(2.1, 0.0, 1.8), Vec3::X, 2.8),
        (Vec3::new(-1.2, 0.0, -9.8), Vec3::X, 3.0),
        (Vec3::new(2.6, 1.6, -26.5), Vec3::X, 2.5),
        (Vec3::new(-2.2, 1.6, -29.0), Vec3::Z, 2.2),
    ]
    .into_iter()
    .enumerate()
    {
        enemies.push(spawn_goombo(
            &mut scene,
            enemies_group,
            &format!("Goombo_{}", idx + 1),
            pos,
            axis,
            range,
        ));
    }
    for (idx, (pos, axis, range)) in [
        (Vec3::new(0.4, 0.0, -12.0), Vec3::X, 3.2),
        (Vec3::new(0.0, 1.6, -28.0), Vec3::X, 3.4),
    ]
    .into_iter()
    .enumerate()
    {
        enemies.push(spawn_koopino(
            &mut scene,
            enemies_group,
            &format!("Koopino_{}", idx + 1),
            pos,
            axis,
            range,
        ));
    }
    for (idx, pos) in [
        Vec3::new(4.2, 1.4, -3.5),
        Vec3::new(-5.0, 2.9, -26.5),
    ]
    .into_iter()
    .enumerate()
    {
        enemies.push(spawn_piranha_pipe(
            &mut scene,
            enemies_group,
            &format!("Planta_Cano_{}", idx + 1),
            pos,
        ));
    }

    // -------------------------------------------------------------------------
    // 9. Goal Flagpole (`MastroFinal`) + Goal Fortress (`CasteloFinal`)
    // -------------------------------------------------------------------------
    let flagpole_base = Vec3::new(0.0, 1.6, -39.5);
    let flagpole_height = 6.2;
    let goal_group = scene.create_node("Objetivo_Final", Some(root));

    let base_box_mesh = scene.add_mesh(create_box(Vec3::new(0.55, 0.35, 0.55)));
    let pole_base_id = scene.create_node("Mastro_Base", Some(goal_group));
    if let Some(n) = scene.get_mut(pole_base_id) {
        n.local_transform = Transform::from_position(flagpole_base + Vec3::Y * 0.35);
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: base_box_mesh,
            material_id: fortress_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        n.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [0.55, 0.35, 0.55],
            },
            mass: 0.0,
            friction: 0.5,
            restitution: 0.0,
        });
    }

    let pole_mesh = scene.add_mesh(create_cylinder(0.11, flagpole_height, 16));
    let pole_id = scene.create_node("MastroFinal", Some(goal_group));
    if let Some(n) = scene.get_mut(pole_id) {
        n.local_transform =
            Transform::from_position(flagpole_base + Vec3::Y * (flagpole_height * 0.5));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: pole_mesh,
            material_id: steel_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        n.script = Some(ScriptComp {
            name: "goal_flagpole".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/goal_flagpole.rhai").to_string(),
            enabled: true,
        });
    }

    let finial_mesh = scene.add_mesh(create_uv_sphere(0.32, 18, 12));
    let finial_id = scene.create_node("Esfera_Mastro", Some(goal_group));
    if let Some(n) = scene.get_mut(finial_id) {
        n.local_transform = Transform::from_position(flagpole_base + Vec3::Y * flagpole_height);
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: finial_mesh,
            material_id: gold_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    let flag_mesh = scene.add_mesh(create_box(Vec3::new(0.75, 0.48, 0.06)));
    let flag_entity_id = scene.create_node("BandeiraFinal", Some(goal_group));
    if let Some(n) = scene.get_mut(flag_entity_id) {
        n.local_transform = Transform::from_position(
            flagpole_base + Vec3::new(0.75, flagpole_height - 0.75, 0.0),
        );
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: flag_mesh,
            material_id: flag_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    // Miniature Fortress behind Goal Flagpole
    let fort_body_mesh = scene.add_mesh(create_box(Vec3::new(2.2, 1.8, 1.8)));
    let fort_id = scene.create_node("CasteloFinal", Some(goal_group));
    if let Some(n) = scene.get_mut(fort_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 3.4, -43.5));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: fort_body_mesh,
            material_id: fortress_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        n.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [2.2, 1.8, 1.8],
            },
            mass: 0.0,
            friction: 0.5,
            restitution: 0.0,
        });
    }
    let turret_mesh = scene.add_mesh(create_cylinder(0.65, 3.4, 16));
    for (idx, ox) in [-1.8_f32, 1.8_f32].into_iter().enumerate() {
        let tid = scene.create_node(format!("Torre_Castelo_{}", idx + 1), Some(fort_id));
        if let Some(n) = scene.get_mut(tid) {
            n.local_transform = Transform::from_position(Vec3::new(ox, 0.6, 0.6));
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: turret_mesh,
                material_id: spring_red_mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
    }

    // -------------------------------------------------------------------------
    // 10. Toy-Box Scenery: Trees, Fluffy Clouds & Sunlit Illumination
    // -------------------------------------------------------------------------
    let deco_group = scene.create_node("Cenario_Diorama", Some(root));
    let trunk_mesh = scene.add_mesh(create_cylinder(0.32, 2.0, 12));
    let canopy_mesh = scene.add_mesh(create_uv_sphere(1.25, 16, 12));
    for (idx, pos) in [
        Vec3::new(-7.4, 0.0, 11.5),
        Vec3::new(7.4, 0.0, 9.5),
        Vec3::new(-7.5, 0.0, -7.5),
        Vec3::new(7.5, 1.6, -26.5),
        Vec3::new(-7.5, 1.6, -34.5),
        Vec3::new(7.5, 1.6, -36.5),
    ]
    .into_iter()
    .enumerate()
    {
        let tree = scene.create_node(format!("Arvore_{}", idx + 1), Some(deco_group));
        if let Some(n) = scene.get_mut(tree) {
            n.local_transform = Transform::from_position(pos);
        }
        let trunk = scene.create_node("Tronco", Some(tree));
        if let Some(n) = scene.get_mut(trunk) {
            n.local_transform = Transform::from_position(Vec3::Y * 1.0);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: trunk_mesh,
                material_id: wood_mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
        let canopy = scene.create_node("Copa", Some(tree));
        if let Some(n) = scene.get_mut(canopy) {
            n.local_transform = Transform::from_position(Vec3::Y * 2.7);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: canopy_mesh,
                material_id: foliage_mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
    }

    let cloud_mesh = scene.add_mesh(create_uv_sphere(1.2, 16, 12));
    for (idx, pos) in [
        Vec3::new(-8.5, 9.5, 2.0),
        Vec3::new(9.0, 10.5, -12.0),
        Vec3::new(-7.0, 11.0, -28.0),
        Vec3::new(8.0, 10.0, -38.0),
    ]
    .into_iter()
    .enumerate()
    {
        let cl = scene.create_node(format!("Nuvem_{}", idx + 1), Some(deco_group));
        if let Some(n) = scene.get_mut(cl) {
            n.local_transform = Transform::from_trs(pos, Quat::IDENTITY, Vec3::new(1.8, 0.85, 1.1));
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: cloud_mesh,
                material_id: cloud_mat_id,
                cast_shadows: false,
                dynamic_mesh: None,
            });
        }
    }

    // Accent lights: emerald star glow + warm fortress lantern (letting directional sun cast crisp shadows)
    let fort_lantern = scene.create_node("Luz_Castelo_Quente", Some(goal_group));
    if let Some(n) = scene.get_mut(fort_lantern) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 3.6, -40.8));
        n.light = Some(LightData {
            kind: LightKind::Point,
            color: [1.0, 0.84, 0.56],
            intensity: 14.0,
            range: 20.0,
            ..Default::default()
        });
    }
    let plaza_fill = scene.create_node("Luz_Estrela_Esmeralda", Some(deco_group));
    if let Some(n) = scene.get_mut(plaza_fill) {
        n.local_transform = Transform::from_position(Vec3::new(-4.8, 3.2, -3.5));
        n.light = Some(LightData {
            kind: LightKind::Point,
            color: [0.42, 1.0, 0.58],
            intensity: 7.5,
            range: 14.0,
            ..Default::default()
        });
    }

    // -------------------------------------------------------------------------
    // 11. Playable Hero Marco (Active) + Optional Aegis & Lyra
    // -------------------------------------------------------------------------
    let start_pos = Vec3::new(0.0, 0.0, 13.5);
    let marco_id = characters::spawn_marco(&mut scene, start_pos, true);
    configure_character_ground_alignment(&mut scene, marco_id, start_pos, Quat::IDENTITY, 0.79);
    if let Some(n) = scene.get_mut(marco_id) {
        n.script = Some(ScriptComp {
            name: "marco_platformer".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/marco_platformer.rhai").to_string(),
            enabled: true,
        });
    }

    let aegis_id = characters::spawn_aegis(&mut scene, Vec3::new(-5.2, 0.0, 14.5), false);
    configure_character_ground_alignment(
        &mut scene,
        aegis_id,
        Vec3::new(-5.2, 0.0, 14.5),
        Quat::from_rotation_y(-0.2),
        0.90,
    );
    if let Some(n) = scene.get_mut(aegis_id) {
        n.script = Some(ScriptComp {
            name: "player_third_person".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/player_third_person.rhai").to_string(),
            enabled: true,
        });
    }

    let lyra_id = characters::spawn_lyra(&mut scene, Vec3::new(5.2, 0.0, 14.5), false);
    configure_character_ground_alignment(
        &mut scene,
        lyra_id,
        Vec3::new(5.2, 0.0, 14.5),
        Quat::from_rotation_y(0.2),
        0.82,
    );
    if let Some(n) = scene.get_mut(lyra_id) {
        n.script = Some(ScriptComp {
            name: "player_third_person".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/player_third_person.rhai").to_string(),
            enabled: true,
        });
    }

    // Main Script-Driven Third-Person Camera Object
    let cam_id = scene.create_node("Camera_Principal", None);
    if let Some(n) = scene.get_mut(cam_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.32, 3.0, 18.6));
        n.camera = Some(scene::CameraComp::default());
        n.script = Some(ScriptComp {
            name: "third_person_camera".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/third_person_camera.rhai").to_string(),
            enabled: true,
        });
    }

    // Ambient Audio
    let ambient_id = scene.create_node("Audio_Ambiente_Fase", Some(root));
    if let Some(n) = scene.get_mut(ambient_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 2.0, 0.0));
        n.audio = Some(AudioComp {
            clip_name: "ambient_courtyard".to_string(),
            volume: 0.25,
            pitch: 1.08,
            looping: true,
            spatial_3d: false,
            min_distance: 2.0,
            max_distance: 60.0,
            playing: true,
        });
    }

    scene.propagate_transforms();
    scene.sync_prev_transforms();
    characters::update_all_character_meshes_with_dt(&mut scene, 0.016);

    console.info(
        "Fase 1-1",
        "Cena 'Colina do Sino — Fase 1-1' construída (Marco + Inimigos + Blocos + Power-Ups).",
    );

    World1_1Info {
        scene,
        marco_id,
        aegis_id,
        lyra_id,
        start_pos,
        used_block_mat_id,
        coin_mesh_id,
        coin_mat_id: gold_mat_id,
        blocks,
        moving_platforms,
        springs,
        coins,
        green_stars,
        enemies,
        flagpole_base,
        flagpole_height,
        flag_entity_id,
    }
}

struct CylinderShim {
    half_height: f32,
    radius: f32,
}
impl CylinderShim {
    fn into_collider(self) -> ColliderShape {
        ColliderShape::Capsule {
            half_height: (self.half_height * 0.5).max(0.05),
            radius: self.radius,
        }
    }
}

fn add_terrain_box(
    scene: &mut SceneGraph,
    parent: EntityId,
    name: &str,
    pos: Vec3,
    half_extents: Vec3,
    material_id: MaterialId,
) -> EntityId {
    add_terrain_box_tiled(scene, parent, name, pos, half_extents, material_id, [1.0, 1.0])
}

fn add_terrain_box_tiled(
    scene: &mut SceneGraph,
    parent: EntityId,
    name: &str,
    pos: Vec3,
    half_extents: Vec3,
    material_id: MaterialId,
    uv_scale: [f32; 2],
) -> EntityId {
    let mut mesh = create_box(half_extents);
    if (uv_scale[0] - 1.0).abs() > 1e-3 || (uv_scale[1] - 1.0).abs() > 1e-3 {
        for v in &mut mesh.vertices {
            v.uv[0] *= uv_scale[0];
            v.uv[1] *= uv_scale[1];
        }
    }
    let mesh_id = scene.add_mesh(mesh);
    let id = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(id) {
        n.local_transform = Transform::from_position(pos);
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id,
            material_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        n.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: half_extents.to_array(),
            },
            mass: 0.0,
            friction: 0.7,
            restitution: 0.0,
        });
    }
    id
}

fn add_warp_pipe(
    scene: &mut SceneGraph,
    parent: EntityId,
    name: &str,
    base_pos: Vec3,
    height: f32,
    radius: f32,
    mat_id: MaterialId,
) -> EntityId {
    let pipe = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(pipe) {
        n.local_transform = Transform::from_position(base_pos);
    }

    let body_mesh = scene.add_mesh(create_cylinder(radius * 0.86, height, 20));
    let body = scene.create_node("Corpo", Some(pipe));
    if let Some(n) = scene.get_mut(body) {
        n.local_transform = Transform::from_position(Vec3::Y * (height * 0.5));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: body_mesh,
            material_id: mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        n.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [radius * 0.88, height * 0.5, radius * 0.88],
            },
            mass: 0.0,
            friction: 0.6,
            restitution: 0.0,
        });
    }

    let rim_mesh = scene.add_mesh(create_cylinder(radius, 0.34, 20));
    let rim = scene.create_node("Borda", Some(pipe));
    if let Some(n) = scene.get_mut(rim) {
        n.local_transform = Transform::from_position(Vec3::Y * (height - 0.14));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: rim_mesh,
            material_id: mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        n.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [radius, 0.17, radius],
            },
            mass: 0.0,
            friction: 0.6,
            restitution: 0.0,
        });
    }

    pipe
}

fn spawn_goombo(
    scene: &mut SceneGraph,
    parent: EntityId,
    name: &str,
    pos: Vec3,
    patrol_axis: Vec3,
    patrol_range: f32,
) -> EnemySpawnMeta {
    let cap_mat = scene.add_material(DisneyMaterial::clearcoat_paint([0.52, 0.25, 0.12]));
    let stalk_mat = scene.add_material(DisneyMaterial {
        name: "Goombo_Corpo".to_string(),
        base_color: [0.92, 0.80, 0.64],
        roughness: 0.55,
        subsurface: 0.25,
        ..Default::default()
    });
    let dark_mat = scene.add_material(DisneyMaterial {
        name: "Goombo_Olhos".to_string(),
        base_color: [0.10, 0.08, 0.08],
        roughness: 0.35,
        ..Default::default()
    });

    let root = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(root) {
        n.local_transform = Transform::from_position(pos);
        let tmpl = include_str!("../../../examples/ColinaDoSino/assets/scripts/enemy_patrol.rhai");
        let src = tmpl
            .replacen("let AXIS_X = 1.0;", &format!("let AXIS_X = {:.3};", patrol_axis.x), 1)
            .replacen("let AXIS_Z = 0.0;", &format!("let AXIS_Z = {:.3};", patrol_axis.z), 1)
            .replacen("let RANGE = 2.4;", &format!("let RANGE = {:.3};", patrol_range), 1);
        n.script = Some(ScriptComp {
            name: "enemy_patrol".to_string(),
            source: src,
            enabled: true,
        });
    }

    let cap_mesh = scene.add_mesh(create_uv_sphere(0.42, 16, 12));
    let body_part = scene.create_node("Cabeca", Some(root));
    if let Some(n) = scene.get_mut(body_part) {
        n.local_transform = Transform::from_trs(
            Vec3::new(0.0, 0.54, 0.0),
            Quat::IDENTITY,
            Vec3::new(1.05, 0.82, 1.0),
        );
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: cap_mesh,
            material_id: cap_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    let stalk_mesh = scene.add_mesh(create_cylinder(0.24, 0.32, 14));
    let stalk = scene.create_node("Tronco", Some(body_part));
    if let Some(n) = scene.get_mut(stalk) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, -0.34, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: stalk_mesh,
            material_id: stalk_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    let eye_mesh = scene.add_mesh(create_uv_sphere(0.065, 10, 8));
    for (ei, ox) in [-0.14_f32, 0.14_f32].into_iter().enumerate() {
        let eye = scene.create_node(format!("Olho_{ei}"), Some(body_part));
        if let Some(n) = scene.get_mut(eye) {
            n.local_transform = Transform::from_position(Vec3::new(ox, -0.05, 0.36));
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: eye_mesh,
                material_id: dark_mat,
                cast_shadows: false,
                dynamic_mesh: None,
            });
        }
    }

    let foot_mesh = scene.add_mesh(create_box(Vec3::new(0.14, 0.09, 0.18)));
    let left_foot = scene.create_node("Pe_Esq", Some(root));
    if let Some(n) = scene.get_mut(left_foot) {
        n.local_transform = Transform::from_position(Vec3::new(-0.18, 0.09, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: foot_mesh,
            material_id: dark_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }
    let right_foot = scene.create_node("Pe_Dir", Some(root));
    if let Some(n) = scene.get_mut(right_foot) {
        n.local_transform = Transform::from_position(Vec3::new(0.18, 0.09, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: foot_mesh,
            material_id: dark_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    EnemySpawnMeta {
        entity_id: root,
        kind: EnemyKind::Goombo,
        spawn_pos: pos,
        patrol_axis,
        patrol_range,
        left_foot: Some(left_foot),
        right_foot: Some(right_foot),
        body_part: Some(body_part),
    }
}

fn spawn_koopino(
    scene: &mut SceneGraph,
    parent: EntityId,
    name: &str,
    pos: Vec3,
    patrol_axis: Vec3,
    patrol_range: f32,
) -> EnemySpawnMeta {
    let shell_mat = scene.add_material(DisneyMaterial::clearcoat_paint([0.08, 0.72, 0.22]));
    let belly_mat = scene.add_material(DisneyMaterial {
        name: "Koopino_Pele".to_string(),
        base_color: [0.98, 0.82, 0.34],
        roughness: 0.45,
        subsurface: 0.25,
        ..Default::default()
    });
    let boot_mat = scene.add_material(DisneyMaterial::clearcoat_paint([0.16, 0.56, 0.24]));

    let root = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(root) {
        n.local_transform = Transform::from_position(pos);
        let tmpl = include_str!("../../../examples/ColinaDoSino/assets/scripts/enemy_patrol.rhai");
        let src = tmpl
            .replacen("let IS_KOOPINO = false;", "let IS_KOOPINO = true;", 1)
            .replacen("let AXIS_X = 1.0;", &format!("let AXIS_X = {:.3};", patrol_axis.x), 1)
            .replacen("let AXIS_Z = 0.0;", &format!("let AXIS_Z = {:.3};", patrol_axis.z), 1)
            .replacen("let RANGE = 2.4;", &format!("let RANGE = {:.3};", patrol_range), 1);
        n.script = Some(ScriptComp {
            name: "enemy_patrol".to_string(),
            source: src,
            enabled: true,
        });
    }

    let shell_mesh = scene.add_mesh(create_uv_sphere(0.42, 16, 12));
    let body_part = scene.create_node("Casco", Some(root));
    if let Some(n) = scene.get_mut(body_part) {
        n.local_transform = Transform::from_trs(
            Vec3::new(0.0, 0.52, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.95, 1.05, 1.15),
        );
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: shell_mesh,
            material_id: shell_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    let head_mesh = scene.add_mesh(create_uv_sphere(0.24, 14, 10));
    let head = scene.create_node("Cabeca", Some(body_part));
    if let Some(n) = scene.get_mut(head) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.36, 0.28));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: head_mesh,
            material_id: belly_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    let foot_mesh = scene.add_mesh(create_box(Vec3::new(0.14, 0.10, 0.18)));
    let left_foot = scene.create_node("Bota_Esq", Some(root));
    if let Some(n) = scene.get_mut(left_foot) {
        n.local_transform = Transform::from_position(Vec3::new(-0.18, 0.10, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: foot_mesh,
            material_id: boot_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }
    let right_foot = scene.create_node("Bota_Dir", Some(root));
    if let Some(n) = scene.get_mut(right_foot) {
        n.local_transform = Transform::from_position(Vec3::new(0.18, 0.10, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: foot_mesh,
            material_id: boot_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    EnemySpawnMeta {
        entity_id: root,
        kind: EnemyKind::Koopino,
        spawn_pos: pos,
        patrol_axis,
        patrol_range,
        left_foot: Some(left_foot),
        right_foot: Some(right_foot),
        body_part: Some(body_part),
    }
}

fn spawn_piranha_pipe(
    scene: &mut SceneGraph,
    parent: EntityId,
    name: &str,
    pos: Vec3,
) -> EnemySpawnMeta {
    let bulb_mat = scene.add_material(DisneyMaterial::clearcoat_paint([0.92, 0.12, 0.18]));
    let stem_mat = scene.add_material(DisneyMaterial::clearcoat_paint([0.14, 0.72, 0.24]));
    let tooth_mat = scene.add_material(DisneyMaterial {
        name: "Piranha_Dentes".to_string(),
        base_color: [0.98, 0.98, 0.96],
        roughness: 0.3,
        ..Default::default()
    });

    let root = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(root) {
        n.local_transform = Transform::from_position(pos);
        n.script = Some(ScriptComp {
            name: "enemy_piranha".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/enemy_piranha.rhai").to_string(),
            enabled: true,
        });
    }

    let stem_mesh = scene.add_mesh(create_cylinder(0.15, 0.85, 12));
    let stem = scene.create_node("Caule", Some(root));
    if let Some(n) = scene.get_mut(stem) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.25, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: stem_mesh,
            material_id: stem_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    let bulb_mesh = scene.add_mesh(create_uv_sphere(0.40, 16, 12));
    let body_part = scene.create_node("Bulbo", Some(root));
    if let Some(n) = scene.get_mut(body_part) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.78, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: bulb_mesh,
            material_id: bulb_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }

    let lip_mesh = scene.add_mesh(create_box(Vec3::new(0.28, 0.08, 0.14)));
    let lip = scene.create_node("Boca", Some(body_part));
    if let Some(n) = scene.get_mut(lip) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.06, 0.34));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: lip_mesh,
            material_id: tooth_mat,
            cast_shadows: false,
            dynamic_mesh: None,
        });
    }

    EnemySpawnMeta {
        entity_id: root,
        kind: EnemyKind::PiranhaPipe,
        spawn_pos: pos,
        patrol_axis: Vec3::Y,
        patrol_range: 0.75,
        left_foot: None,
        right_foot: None,
        body_part: Some(body_part),
    }
}

/// Generates a crisp 5-pointed Green Star mesh.
fn create_green_star_mesh() -> engine_core::MeshData {
    let mut mesh = create_uv_sphere(0.42, 10, 6);
    mesh.name = "EstrelaVerde".to_string();
    for v in &mut mesh.vertices {
        let p = Vec3::from_array(v.position);
        let angle = p.y.atan2(p.x);
        let star_r = 1.0 + 0.42 * (5.0 * angle).cos();
        let scaled = Vec3::new(p.x * star_r, p.y * star_r, p.z * 0.42);
        v.position = scaled.to_array();
    }
    mesh.recompute_aabb();
    mesh.compute_tangents();
    mesh
}

#[inline]
fn hash_u32(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0
}

fn height_to_normal_rgba(heights: &[f32], size: u32, strength: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    let idx = |x: i32, y: i32| -> f32 {
        let wx = x.rem_euclid(size as i32) as usize;
        let wy = y.rem_euclid(size as i32) as usize;
        heights[wy * size as usize + wx]
    };
    for y in 0..size as i32 {
        for x in 0..size as i32 {
            let dh_dx = (idx(x + 1, y) - idx(x - 1, y)) * strength;
            let dh_dy = (idx(x, y + 1) - idx(x, y - 1)) * strength;
            let n = Vec3::new(-dh_dx, -dh_dy, 1.0).normalize_or(Vec3::Z);
            let r = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

fn pack_pbr_triplet(
    base_name: &str,
    size: u32,
    albedo_rgba: Vec<u8>,
    heights: &[f32],
    normal_strength: f32,
    mr_rgba: Vec<u8>,
) -> (TextureData, TextureData, TextureData) {
    let normal_rgba = height_to_normal_rgba(heights, size, normal_strength);
    (
        TextureData {
            name: format!("{base_name}_Albedo"),
            width: size,
            height: size,
            rgba8: albedo_rgba,
            srgb: true,
        },
        TextureData {
            name: format!("{base_name}_Normal"),
            width: size,
            height: size,
            rgba8: normal_rgba,
            srgb: false,
        },
        TextureData {
            name: format!("{base_name}_MR"),
            width: size,
            height: size,
            rgba8: mr_rgba,
            srgb: false,
        },
    )
}

fn make_grass_pbr_textures() -> (TextureData, TextureData, TextureData) {
    let size = 128u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut mr = Vec::with_capacity((size * size * 4) as usize);
    let mut heights = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let tile = ((x / 32) + (y / 32)) % 2 == 0;
            let border = x % 32 == 0 || y % 32 == 0;
            let blade = hash_u32(x, y, 101) * 0.65 + hash_u32(x / 2, y * 2, 202) * 0.35;
            let (base_r, base_g, base_b, h_base, rough) = if border {
                (44.0, 124.0, 38.0, 0.25, 0.88)
            } else if tile {
                (56.0, 162.0, 46.0, 0.65, 0.72)
            } else {
                (82.0, 188.0, 56.0, 0.80, 0.66)
            };
            let var = (blade - 0.5) * 26.0;
            let r = (base_r + var * 0.5).clamp(15.0, 235.0) as u8;
            let g = (base_g + var).clamp(25.0, 245.0) as u8;
            let b = (base_b + var * 0.4).clamp(15.0, 220.0) as u8;
            albedo.extend_from_slice(&[r, g, b, 255]);
            heights.push(h_base + blade * 0.35);
            let rough_u8 = ((rough + (0.5 - blade) * 0.14).clamp(0.45, 0.96) * 255.0) as u8;
            mr.extend_from_slice(&[255, rough_u8, 0, 255]);
        }
    }
    pack_pbr_triplet("Grama_3DW", size, albedo, &heights, 2.2, mr)
}

fn make_question_block_pbr_textures() -> (TextureData, TextureData, TextureData) {
    let size = 128u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut mr = Vec::with_capacity((size * size) as usize);
    let mut heights = Vec::with_capacity((size * size) as usize);
    let glyph: [&str; 9] = [
        "..XXX..",
        ".XXXXX.",
        ".XX..XX",
        "....XX.",
        "...XX..",
        "...XX..",
        ".......",
        "...XX..",
        "...XX..",
    ];
    for y in 0..size {
        for x in 0..size {
            let in_border = x < 9 || x >= size - 9 || y < 9 || y >= size - 9;
            let rivet_dist = |rx: u32, ry: u32| -> bool {
                let dx = x as i32 - rx as i32;
                let dy = y as i32 - ry as i32;
                dx * dx + dy * dy <= 25
            };
            let is_rivet = rivet_dist(17, 17)
                || rivet_dist(size - 18, 17)
                || rivet_dist(17, size - 18)
                || rivet_dist(size - 18, size - 18);

            let gx = (x as i32 - 36) / 8;
            let gy = ((size - 1 - y) as i32 - 28) / 8;
            let is_q = (0..7).contains(&gx)
                && (0..9).contains(&gy)
                && glyph[gy as usize].as_bytes()[gx as usize] == b'X';

            let brush = (hash_u32(x, y / 4, 303) - 0.5) * 14.0;
            let (r, g, b, h, met, rough): (f32, f32, f32, f32, f32, f32) = if is_q {
                (252.0, 245.0, 212.0, 0.96, 0.15, 0.24)
            } else if is_rivet {
                (176.0, 114.0, 24.0, 0.90, 0.92, 0.26)
            } else if in_border {
                (188.0 + brush, 126.0 + brush * 0.6, 22.0, 0.78, 0.88, 0.24)
            } else {
                (244.0 + brush, 186.0 + brush * 0.7, 34.0, 0.45, 0.45, 0.28)
            };
            albedo.extend_from_slice(&[
                r.clamp(0.0, 255.0) as u8,
                g.clamp(0.0, 255.0) as u8,
                b.clamp(0.0, 255.0) as u8,
                255,
            ]);
            heights.push(h);
            mr.extend_from_slice(&[255, (rough * 255.0) as u8, (met * 255.0) as u8, 255]);
        }
    }
    pack_pbr_triplet("Bloco_Interrogacao", size, albedo, &heights, 2.8, mr)
}

fn make_brick_pbr_textures() -> (TextureData, TextureData, TextureData) {
    let size = 128u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut mr = Vec::with_capacity((size * size) as usize);
    let mut heights = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        let row = y / 32;
        let offset = if row % 2 == 1 { 32 } else { 0 };
        for x in 0..size {
            let mortar_y = y % 32 < 4;
            let mortar_x = (x + offset) % 64 < 4;
            let grain = hash_u32(x, y, 404);
            if mortar_x || mortar_y {
                let m = 54.0 + grain * 18.0;
                albedo.extend_from_slice(&[(m * 1.1) as u8, (m * 0.85) as u8, (m * 0.75) as u8, 255]);
                heights.push(0.10 + grain * 0.08);
                mr.extend_from_slice(&[255, (0.92 * 255.0) as u8, 0, 255]);
            } else {
                let brick_id = ((x + offset) / 64) ^ (row * 17);
                let tone = (hash_u32(brick_id, row, 505) - 0.5) * 28.0;
                let speck = (grain - 0.5) * 20.0;
                let r = (176.0 + tone + speck).clamp(80.0, 235.0) as u8;
                let g = (74.0 + tone * 0.45 + speck * 0.5).clamp(30.0, 150.0) as u8;
                let b = (42.0 + tone * 0.3 + speck * 0.3).clamp(20.0, 110.0) as u8;
                albedo.extend_from_slice(&[r, g, b, 255]);
                heights.push(0.76 + grain * 0.22);
                mr.extend_from_slice(&[255, ((0.58 + grain * 0.16) * 255.0) as u8, 0, 255]);
            }
        }
    }
    pack_pbr_triplet("Bloco_Tijolo", size, albedo, &heights, 3.4, mr)
}

fn make_used_block_pbr_textures() -> (TextureData, TextureData, TextureData) {
    let size = 128u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut mr = Vec::with_capacity((size * size) as usize);
    let mut heights = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let border = x < 10 || x >= size - 10 || y < 10 || y >= size - 10;
            let n = hash_u32(x, y, 606);
            let (r, g, b, h, met, rough) = if border {
                (76.0, 58.0, 44.0, 0.78, 0.75, 0.44)
            } else {
                (128.0 + (n - 0.5) * 18.0, 98.0 + (n - 0.5) * 14.0, 68.0, 0.42 + n * 0.18, 0.62, 0.52)
            };
            albedo.extend_from_slice(&[r as u8, g as u8, b as u8, 255]);
            heights.push(h);
            mr.extend_from_slice(&[255, (rough * 255.0) as u8, (met * 255.0) as u8, 255]);
        }
    }
    pack_pbr_triplet("Bloco_Usado", size, albedo, &heights, 2.4, mr)
}

fn make_sandstone_path_pbr_textures() -> (TextureData, TextureData, TextureData) {
    let size = 128u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut mr = Vec::with_capacity((size * size) as usize);
    let mut heights = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        let row = y / 32;
        let off = if row % 2 == 1 { 32 } else { 0 };
        for x in 0..size {
            let seam = y % 32 < 3 || (x + off) % 64 < 3;
            let n = hash_u32(x, y, 707);
            let tile_var = (hash_u32((x + off) / 64, row, 708) - 0.5) * 18.0;
            if seam {
                albedo.extend_from_slice(&[138, 120, 96, 255]);
                heights.push(0.15 + n * 0.08);
                mr.extend_from_slice(&[255, (0.90 * 255.0) as u8, 0, 255]);
            } else {
                let r = (206.0 + tile_var + (n - 0.5) * 14.0).clamp(120.0, 240.0) as u8;
                let g = (186.0 + tile_var + (n - 0.5) * 12.0).clamp(105.0, 225.0) as u8;
                let b = (148.0 + tile_var * 0.8 + (n - 0.5) * 10.0).clamp(80.0, 195.0) as u8;
                albedo.extend_from_slice(&[r, g, b, 255]);
                heights.push(0.70 + n * 0.22);
                mr.extend_from_slice(&[255, ((0.64 + n * 0.16) * 255.0) as u8, 0, 255]);
            }
        }
    }
    pack_pbr_triplet("Arenito_Path", size, albedo, &heights, 2.6, mr)
}

fn make_cliff_rock_pbr_textures() -> (TextureData, TextureData, TextureData) {
    let size = 128u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut mr = Vec::with_capacity((size * size) as usize);
    let mut heights = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        let strata = ((y as f32) * 0.18).sin() * 0.5 + 0.5;
        for x in 0..size {
            let n = hash_u32(x / 2, y / 2, 808) * 0.7 + hash_u32(x, y, 809) * 0.3;
            let shade = strata * 0.4 + n * 0.6;
            let r = (128.0 + shade * 46.0).clamp(50.0, 200.0) as u8;
            let g = (78.0 + shade * 30.0).clamp(30.0, 140.0) as u8;
            let b = (42.0 + shade * 20.0).clamp(18.0, 95.0) as u8;
            albedo.extend_from_slice(&[r, g, b, 255]);
            heights.push(shade);
            mr.extend_from_slice(&[255, ((0.78 + n * 0.16) * 255.0) as u8, 0, 255]);
        }
    }
    pack_pbr_triplet("Penhasco_Rocha", size, albedo, &heights, 2.8, mr)
}

fn make_bark_pbr_textures() -> (TextureData, TextureData, TextureData) {
    let size = 128u32;
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut mr = Vec::with_capacity((size * size) as usize);
    let mut heights = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let ridge = ((x as f32) * 0.45 + hash_u32(x, y / 4, 909) * 1.5).sin() * 0.5 + 0.5;
            let n = hash_u32(x, y / 2, 910);
            let h = ridge * 0.7 + n * 0.3;
            let r = (74.0 + h * 44.0).clamp(35.0, 145.0) as u8;
            let g = (46.0 + h * 28.0).clamp(20.0, 100.0) as u8;
            let b = (24.0 + h * 16.0).clamp(12.0, 65.0) as u8;
            albedo.extend_from_slice(&[r, g, b, 255]);
            heights.push(h);
            mr.extend_from_slice(&[255, ((0.80 + (1.0 - h) * 0.15) * 255.0) as u8, 0, 255]);
        }
    }
    pack_pbr_triplet("Casca_Arvore", size, albedo, &heights, 3.0, mr)
}
