//! Procedural construction of the **"Pátio Prismático"** showcase scene.

use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};

use engine_core::{
    Aabb, DisneyMaterial, EntityId, LightData, LightKind, MeshData, Transform, Vertex,
};
use glam::{Quat, Vec2, Vec3};
use gltf_loader::{import_gltf_into_scene, write_procedural_glb};
use scene::{
    create_archway, create_box, create_cylinder, create_pedestal, create_plane, create_uv_sphere,
    AudioComp, BodyKind, ColliderShape, MeshRendererComp, PhysicsComp, SceneGraph, ScriptComp,
};
use scripting::ConsoleLog;

/// Summary of key entities created in **"Pátio Prismático"**.
#[derive(Debug, Clone)]
pub struct ShowcaseInfo {
    pub scene: SceneGraph,
    pub aegis_id: EntityId,
    pub lyra_id: EntityId,
    pub relic_id: EntityId,
    pub orb_id: EntityId,
    pub relic_glb_path: PathBuf,
}

/// Resolves the Colina do Sino example project directory (`assets/` parent).
pub fn workspace_root() -> PathBuf {
    if let Some(dir) = crate::asset_manager::default_example_project_dir() {
        return dir;
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.join("../../examples/ColinaDoSino");
    if root.join("assets").is_dir() {
        root.canonicalize().unwrap_or(root)
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }
}

fn load_script_asset(rel_name: &str, fallback: &str, console: &mut ConsoleLog) -> String {
    let path = workspace_root().join("assets/scripts").join(rel_name);
    match std::fs::read_to_string(&path) {
        Ok(src) => src,
        Err(err) => {
            console.warn(
                "Showcase",
                format!("Usando fallback para script '{}': {err}", path.display()),
            );
            fallback.to_string()
        }
    }
}

/// Builds the complete **"Pátio Prismático"** showcase scene with Disney PBR materials,
/// multi-light ReSTIR-PT illumination, physics terrace/ramp/props, scripted relic/lanterns/orb,
/// spatial audio, and both playable characters (`Aegis` and `Lyra`).
pub fn build_showcase_scene(console: &mut ConsoleLog) -> ShowcaseInfo {
    let mut scene = SceneGraph::new();
    let root_folder = scene.create_node("Patio_Prismatico", None);

    // -------------------------------------------------------------------------
    // 1. Marble Courtyard Floor + Static Physics Floor Collider
    // -------------------------------------------------------------------------
    let mut floor_mat = DisneyMaterial::stone_marble();
    floor_mat.name = "Mármore do Pátio".to_string();
    let floor_mat_id = scene.add_material(floor_mat);
    let floor_mesh_id = scene.add_mesh(create_plane(32.0, 32.0, 16));

    let floor_id = scene.create_node("Piso_Marmore", Some(root_folder));
    if let Some(node) = scene.get_mut(floor_id) {
        node.mesh_renderer = Some(MeshRendererComp {
            mesh_id: floor_mesh_id,
            material_id: floor_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }
    let floor_col = scene.create_node("Piso_Colisor", Some(floor_id));
    if let Some(node) = scene.get_mut(floor_col) {
        node.local_transform = Transform::from_position(Vec3::new(0.0, -0.5, 0.0));
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [16.0, 0.5, 16.0],
            },
            mass: 0.0,
            friction: 0.85,
            restitution: 0.0,
        });
    }

    // Subtle stone perimeter border slabs framing the courtyard
    let border_mat = scene.add_material(DisneyMaterial {
        name: "Borda Obsidiana".to_string(),
        base_color: [0.18, 0.19, 0.23],
        roughness: 0.42,
        ..Default::default()
    });
    let border_mesh = scene.add_mesh(create_box(Vec3::new(7.5, 0.18, 0.45)));
    for (name, pos, rot_y) in [
        ("Mureta_Norte", Vec3::new(0.0, 0.18, -8.5), 0.0),
        ("Mureta_Oeste", Vec3::new(-8.2, 0.18, -1.5), PI * 0.5),
        ("Mureta_Leste", Vec3::new(8.2, 0.18, -1.5), PI * 0.5),
    ] {
        let id = scene.create_node(name, Some(root_folder));
        if let Some(node) = scene.get_mut(id) {
            node.local_transform =
                Transform::from_trs(pos, Quat::from_rotation_y(rot_y), Vec3::ONE);
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: border_mesh,
                material_id: border_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [7.5, 0.18, 0.45],
                },
                mass: 0.0,
                friction: 0.8,
                restitution: 0.0,
            });
        }
    }

    // -------------------------------------------------------------------------
    // 2. Stepped Stone Terrace & Angled Ramp (autostep & slope climbing)
    // -------------------------------------------------------------------------
    let terrace_group = scene.create_node("Terraco_Escadas_Rampa", Some(root_folder));
    let stone_step_mat = scene.add_material(DisneyMaterial {
        name: "Pedra Calcária".to_string(),
        base_color: [0.68, 0.64, 0.58],
        roughness: 0.52,
        subsurface: 0.10,
        ..Default::default()
    });

    // 4 stairs rising 0.25m each (within 0.45m autostep) up to y = 1.0
    for i in 0..4 {
        let step_h = 0.25 * (i + 1) as f32;
        let he = Vec3::new(0.95, step_h * 0.5, 0.35);
        let m_id = scene.add_mesh(create_box(he));
        let z_pos = 1.4 - (i as f32) * 0.70;
        let step_id = scene.create_node(format!("Degrau_{}", i + 1), Some(terrace_group));
        if let Some(node) = scene.get_mut(step_id) {
            node.local_transform = Transform::from_position(Vec3::new(-5.8, step_h * 0.5, z_pos));
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: m_id,
                material_id: stone_step_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: he.to_array(),
                },
                mass: 0.0,
                friction: 0.85,
                restitution: 0.0,
            });
        }
    }

    // Upper terrace deck at y = 1.0
    let deck_he = Vec3::new(2.0, 0.5, 1.8);
    let deck_mesh = scene.add_mesh(create_box(deck_he));
    let deck_id = scene.create_node("Plataforma_Terraco", Some(terrace_group));
    if let Some(node) = scene.get_mut(deck_id) {
        node.local_transform = Transform::from_position(Vec3::new(-5.8, 0.5, -2.8));
        node.mesh_renderer = Some(MeshRendererComp {
            mesh_id: deck_mesh,
            material_id: stone_step_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: deck_he.to_array(),
            },
            mass: 0.0,
            friction: 0.85,
            restitution: 0.0,
        });
    }

    // Angled ramp (~20 degrees, well under 48 deg limit) leading up to the terrace
    let ramp_he = Vec3::new(0.85, 0.14, 1.85);
    let ramp_mesh = scene.add_mesh(create_box(ramp_he));
    let ramp_id = scene.create_node("Rampa_Acesso", Some(terrace_group));
    if let Some(node) = scene.get_mut(ramp_id) {
        let slope_rad = 18.0_f32.to_radians();
        node.local_transform = Transform::from_trs(
            Vec3::new(-3.8, 0.44, -0.35),
            Quat::from_rotation_x(slope_rad),
            Vec3::ONE,
        );
        node.mesh_renderer = Some(MeshRendererComp {
            mesh_id: ramp_mesh,
            material_id: stone_step_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: ramp_he.to_array(),
            },
            mass: 0.0,
            friction: 0.85,
            restitution: 0.0,
        });
    }

    // -------------------------------------------------------------------------
    // 3. Clearcoat Crimson/Obsidian Archways & Brushed-Steel Pillars
    // -------------------------------------------------------------------------
    let arch_group = scene.create_node("Arcos_e_Pilares", Some(root_folder));
    let mut obsidian_coat = DisneyMaterial::clearcoat_paint([0.08, 0.09, 0.12]);
    obsidian_coat.name = "Laca Obsidiana Clearcoat".to_string();
    let obsidian_mat = scene.add_material(obsidian_coat);

    let mut crimson_coat = DisneyMaterial::clearcoat_paint([0.62, 0.07, 0.09]);
    crimson_coat.name = "Laca Carmesim Clearcoat".to_string();
    let crimson_mat = scene.add_material(crimson_coat);

    let hero_arch_mesh = scene.add_mesh(create_archway(5.8, 5.4, 0.95, 0.72));
    let side_arch_mesh = scene.add_mesh(create_archway(4.2, 4.6, 0.78, 0.58));

    let hero_arch = scene.create_node("Arco_Obsidiana_Central", Some(arch_group));
    if let Some(node) = scene.get_mut(hero_arch) {
        node.local_transform = Transform::from_position(Vec3::new(0.0, 0.0, -6.5));
        node.mesh_renderer = Some(MeshRendererComp {
            mesh_id: hero_arch_mesh,
            material_id: obsidian_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::TriMesh,
            ..Default::default()
        });
    }

    for (name, pos, rot_y) in [
        ("Arco_Carmesim_Oeste", Vec3::new(-5.8, 0.0, -5.2), 0.42),
        ("Arco_Carmesim_Leste", Vec3::new(5.8, 0.0, -5.2), -0.42),
    ] {
        let arch_id = scene.create_node(name, Some(arch_group));
        if let Some(node) = scene.get_mut(arch_id) {
            node.local_transform =
                Transform::from_trs(pos, Quat::from_rotation_y(rot_y), Vec3::ONE);
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: side_arch_mesh,
                material_id: crimson_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::TriMesh,
                ..Default::default()
            });
        }
    }

    let steel_mat = scene.add_material(DisneyMaterial::brushed_steel());
    let pillar_height = 4.6;
    let pillar_radius = 0.36;
    let pillar_mesh = scene.add_mesh(create_cylinder(pillar_radius, pillar_height, 24));
    for (idx, pos) in [
        Vec3::new(-4.6, pillar_height * 0.5, -4.6),
        Vec3::new(4.6, pillar_height * 0.5, -4.6),
        Vec3::new(-5.8, pillar_height * 0.5, 2.8),
        Vec3::new(5.8, pillar_height * 0.5, 2.8),
    ]
    .into_iter()
    .enumerate()
    {
        let pid = scene.create_node(format!("Pilar_Aco_{}", idx + 1), Some(arch_group));
        if let Some(node) = scene.get_mut(pid) {
            node.local_transform = Transform::from_position(pos);
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: pillar_mesh,
                material_id: steel_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [pillar_radius, pillar_height * 0.5, pillar_radius],
                },
                mass: 0.0,
                friction: 0.5,
                restitution: 0.0,
            });
        }
    }

    // -------------------------------------------------------------------------
    // 4. Disney PBR Pedestals: Crystal Glass, Gold, Copper, Jade, Velvet, Interactive Orb
    // -------------------------------------------------------------------------
    let showcase_group = scene.create_node("Galeria_Disney_PBR", Some(root_folder));
    let ped_radius = 0.46;
    let ped_height = 0.85;
    let ped_mesh = scene.add_mesh(create_pedestal(ped_radius, ped_height));
    let ped_mat = scene.add_material(DisneyMaterial {
        name: "Pedestal Granito".to_string(),
        base_color: [0.34, 0.35, 0.39],
        roughness: 0.38,
        ..Default::default()
    });

    let sphere_mesh = scene.add_mesh(create_uv_sphere(0.35, 32, 24));
    let prism_mesh = scene.add_mesh(create_box(Vec3::new(0.26, 0.38, 0.26)));

    let mut glass_mat = DisneyMaterial::crystal_glass();
    glass_mat.transmission = 0.95;
    glass_mat.ior = 1.52;
    let glass_mat_id = scene.add_material(glass_mat);

    let mut tinted_prism_glass = DisneyMaterial::crystal_glass();
    tinted_prism_glass.name = "Prisma Cristalino".to_string();
    tinted_prism_glass.base_color = [0.90, 0.97, 1.0];
    tinted_prism_glass.transmission = 0.95;
    tinted_prism_glass.ior = 1.52;
    let prism_glass_mat_id = scene.add_material(tinted_prism_glass);

    let gold_mat_id = scene.add_material(DisneyMaterial::gold());
    let copper_mat_id = scene.add_material(DisneyMaterial {
        name: "Cobre Polido".to_string(),
        base_color: [0.95, 0.55, 0.38],
        metallic: 1.0,
        roughness: 0.19,
        anisotropic: 0.25,
        ..Default::default()
    });
    let jade_mat_id = scene.add_material(DisneyMaterial::subsurface_jade());
    let velvet_mat_id = scene.add_material(DisneyMaterial::velvet_cloth([0.52, 0.08, 0.28]));

    struct PedestalSpec<'a> {
        ped_name: &'a str,
        item_name: &'a str,
        pos_xz: [f32; 2],
        mesh_id: engine_core::MeshId,
        mat_id: engine_core::MaterialId,
        item_y_offset: f32,
        rot_y: f32,
    }

    let gallery_items = [
        PedestalSpec {
            ped_name: "Pedestal_Vidro",
            item_name: "Esfera_Cristal",
            pos_xz: [-2.8, -2.5],
            mesh_id: sphere_mesh,
            mat_id: glass_mat_id,
            item_y_offset: 0.35,
            rot_y: 0.0,
        },
        PedestalSpec {
            ped_name: "Pedestal_Prisma",
            item_name: "Bloco_Prisma_Vidro",
            pos_xz: [-3.9, -0.6],
            mesh_id: prism_mesh,
            mat_id: prism_glass_mat_id,
            item_y_offset: 0.38,
            rot_y: 0.55,
        },
        PedestalSpec {
            ped_name: "Pedestal_Ouro",
            item_name: "Esfera_Ouro_24k",
            pos_xz: [-1.6, -4.0],
            mesh_id: sphere_mesh,
            mat_id: gold_mat_id,
            item_y_offset: 0.35,
            rot_y: 0.0,
        },
        PedestalSpec {
            ped_name: "Pedestal_Cobre",
            item_name: "Esfera_Cobre",
            pos_xz: [1.6, -4.0],
            mesh_id: sphere_mesh,
            mat_id: copper_mat_id,
            item_y_offset: 0.35,
            rot_y: 0.0,
        },
        PedestalSpec {
            ped_name: "Pedestal_Jade",
            item_name: "Esfera_Jade_SSS",
            pos_xz: [2.8, -2.5],
            mesh_id: sphere_mesh,
            mat_id: jade_mat_id,
            item_y_offset: 0.35,
            rot_y: 0.0,
        },
        PedestalSpec {
            ped_name: "Pedestal_Veludo",
            item_name: "Esfera_Veludo",
            pos_xz: [3.9, -0.6],
            mesh_id: sphere_mesh,
            mat_id: velvet_mat_id,
            item_y_offset: 0.35,
            rot_y: 0.0,
        },
    ];

    for spec in gallery_items {
        let ped_id = scene.create_node(spec.ped_name, Some(showcase_group));
        if let Some(node) = scene.get_mut(ped_id) {
            node.local_transform =
                Transform::from_position(Vec3::new(spec.pos_xz[0], 0.0, spec.pos_xz[1]));
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: ped_mesh,
                material_id: ped_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [ped_radius, ped_height * 0.5, ped_radius],
                },
                mass: 0.0,
                friction: 0.7,
                restitution: 0.0,
            });
        }

        let item_id = scene.create_node(spec.item_name, Some(ped_id));
        if let Some(node) = scene.get_mut(item_id) {
            node.local_transform = Transform::from_trs(
                Vec3::new(0.0, ped_height + spec.item_y_offset, 0.0),
                Quat::from_rotation_y(spec.rot_y),
                Vec3::ONE,
            );
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: spec.mesh_id,
                material_id: spec.mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Sphere { radius: 0.35 },
                ..Default::default()
            });
        }
    }

    // -------------------------------------------------------------------------
    // 5. Interactive Orb (Dynamic Sphere Physics + interactive_orb.rhai)
    // -------------------------------------------------------------------------
    let orb_ped_height = 0.52;
    let orb_ped_mesh = scene.add_mesh(create_pedestal(0.42, orb_ped_height));
    let orb_ped = scene.create_node("Pedestal_Orbe_Interativo", Some(showcase_group));
    if let Some(node) = scene.get_mut(orb_ped) {
        node.local_transform = Transform::from_position(Vec3::new(3.4, 0.0, 0.8));
        node.mesh_renderer = Some(MeshRendererComp {
            mesh_id: orb_ped_mesh,
            material_id: ped_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [0.42, orb_ped_height * 0.5, 0.42],
            },
            ..Default::default()
        });
    }

    let orb_radius = 0.28;
    let orb_mesh = scene.add_mesh(create_uv_sphere(orb_radius, 28, 20));
    let orb_mat = scene.add_material(DisneyMaterial {
        name: "Orbe Interativo".to_string(),
        base_color: [0.35, 0.45, 0.95],
        metallic: 0.30,
        roughness: 0.25,
        emission: [0.20, 0.35, 0.95],
        emission_strength: 1.8,
        ..Default::default()
    });
    let orb_script_src = load_script_asset(
        "interactive_orb.rhai",
        include_str!("../../../examples/ColinaDoSino/assets/scripts/interactive_orb.rhai"),
        console,
    );
    let orb_id = scene.create_node("Orbe_Interativo", Some(root_folder));
    if let Some(node) = scene.get_mut(orb_id) {
        node.local_transform =
            Transform::from_position(Vec3::new(3.4, orb_ped_height + orb_radius, 0.8));
        node.mesh_renderer = Some(MeshRendererComp {
            mesh_id: orb_mesh,
            material_id: orb_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Dynamic,
            shape: ColliderShape::Sphere { radius: orb_radius },
            mass: 2.0,
            friction: 0.45,
            restitution: 0.55,
        });
        node.script = Some(ScriptComp {
            name: "interactive_orb".to_string(),
            source: orb_script_src,
            enabled: true,
        });
    }

    // -------------------------------------------------------------------------
    // 6. Central Pedestal + Procedural GLB (`arcane_relic.glb`) + floating_relic.rhai
    // -------------------------------------------------------------------------
    let central_ped_h = 1.10;
    let central_ped_mesh = scene.add_mesh(create_pedestal(0.75, central_ped_h));
    let central_ped_id = scene.create_node("Pedestal_Central_Reliquia", Some(showcase_group));
    if let Some(node) = scene.get_mut(central_ped_id) {
        node.local_transform = Transform::from_position(Vec3::new(0.0, 0.0, -2.5));
        node.mesh_renderer = Some(MeshRendererComp {
            mesh_id: central_ped_mesh,
            material_id: floor_mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        node.physics = Some(PhysicsComp {
            body_kind: BodyKind::Static,
            shape: ColliderShape::Box {
                half_extents: [0.75, central_ped_h * 0.5, 0.75],
            },
            ..Default::default()
        });
    }

    let relic_glb_path = workspace_root().join("assets/models/arcane_relic.glb");
    if let Err(err) = ensure_arcane_relic_glb(&relic_glb_path) {
        console.error(
            "Showcase",
            format!("Falha ao gerar {}: {err}", relic_glb_path.display()),
        );
    }

    let floating_script_src = load_script_asset(
        "floating_relic.rhai",
        include_str!("../../../examples/ColinaDoSino/assets/scripts/floating_relic.rhai"),
        console,
    );

    let relic_id = match import_gltf_into_scene(&relic_glb_path, &mut scene, Some(root_folder)) {
        Ok(imported_root) => {
            if let Some(node) = scene.get_mut(imported_root) {
                node.name = "Reliquia_Arcana_GLB".to_string();
                node.local_transform = Transform::from_position(Vec3::new(0.0, 1.4, -2.5));
            }
            // Attach floating_relic.rhai directly to the mesh-holding descendant so
            // set_emission / set_color / translate / rotate_y mutate both mesh & material.
            let script_target = scene
                .descendants(imported_root)
                .into_iter()
                .find(|&cid| scene.get(cid).is_some_and(|n| n.mesh_renderer.is_some()))
                .unwrap_or(imported_root);
            if let Some(target_node) = scene.get_mut(script_target) {
                target_node.script = Some(ScriptComp {
                    name: "floating_relic".to_string(),
                    source: floating_script_src,
                    enabled: true,
                });
                target_node.physics = Some(PhysicsComp {
                    body_kind: BodyKind::Kinematic,
                    shape: ColliderShape::Sphere { radius: 0.42 },
                    ..Default::default()
                });
            }
            console.info(
                "Showcase",
                format!("Importado GLB procedural: {}", relic_glb_path.display()),
            );
            imported_root
        }
        Err(err) => {
            console.error(
                "Showcase",
                format!("Erro ao importar arcane_relic.glb: {err}"),
            );
            let fallback_id = scene.create_node("Reliquia_Fallback", Some(root_folder));
            let fallback_mesh = scene.add_mesh(create_arcane_relic_mesh());
            let fallback_mat = scene.add_material(arcane_relic_material());
            if let Some(node) = scene.get_mut(fallback_id) {
                node.local_transform = Transform::from_position(Vec3::new(0.0, 1.4, -2.5));
                node.mesh_renderer = Some(MeshRendererComp {
                    mesh_id: fallback_mesh,
                    material_id: fallback_mat,
                    cast_shadows: true,
                    dynamic_mesh: None,
                });
                node.script = Some(ScriptComp {
                    name: "floating_relic".to_string(),
                    source: floating_script_src,
                    enabled: true,
                });
            }
            fallback_id
        }
    };

    // -------------------------------------------------------------------------
    // 7. Emissive Glowing Lanterns (`beacon_pulse.rhai`) & Multi-Light Setup
    // -------------------------------------------------------------------------
    let lights_group = scene.create_node("Iluminacao_e_Lanternas", Some(root_folder));
    let beacon_src = load_script_asset(
        "beacon_pulse.rhai",
        include_str!("../../../examples/ColinaDoSino/assets/scripts/beacon_pulse.rhai"),
        console,
    );
    let post_mesh = scene.add_mesh(create_cylinder(0.09, 1.65, 16));
    let lantern_orb_mesh = scene.add_mesh(create_uv_sphere(0.22, 20, 16));

    for (idx, pos_xz) in [
        [-3.9, -4.3],
        [3.9, -4.3],
        [-4.5, 1.6],
        [4.5, 1.6],
    ]
    .into_iter()
    .enumerate()
    {
        let post = scene.create_node(format!("Poste_Lanterna_{}", idx + 1), Some(lights_group));
        if let Some(node) = scene.get_mut(post) {
            node.local_transform =
                Transform::from_position(Vec3::new(pos_xz[0], 0.825, pos_xz[1]));
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: post_mesh,
                material_id: steel_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [0.11, 0.825, 0.11],
                },
                ..Default::default()
            });
        }

        let lantern_mat = scene.add_material(DisneyMaterial::emissive_lantern([1.0, 0.62, 0.22], 5.5));
        let lantern = scene.create_node(format!("Lanterna_{}", idx + 1), Some(post));
        if let Some(node) = scene.get_mut(lantern) {
            node.local_transform = Transform::from_position(Vec3::new(0.0, 0.96, 0.0));
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: lantern_orb_mesh,
                material_id: lantern_mat,
                cast_shadows: false,
                dynamic_mesh: None,
            });
            node.script = Some(ScriptComp {
                name: "beacon_pulse".to_string(),
                source: beacon_src.clone(),
                enabled: true,
            });
            node.light = Some(LightData {
                kind: LightKind::Point,
                color: [1.0, 0.66, 0.28],
                intensity: 11.0,
                range: 14.0,
                inner_cone: 0.3,
                outer_cone: 0.6,
            });
        }
    }

    // Overhead warm AreaQuad key light
    let warm_area = scene.create_node("Luz_Area_Quente", Some(lights_group));
    if let Some(node) = scene.get_mut(warm_area) {
        node.local_transform = Transform::from_trs(
            Vec3::new(-2.8, 5.8, 2.2),
            Quat::from_euler(glam::EulerRot::YXZ, -0.45, -0.95, 0.0),
            Vec3::ONE,
        );
        node.light = Some(LightData {
            kind: LightKind::AreaQuad {
                width: 3.4,
                height: 2.4,
            },
            color: [1.0, 0.89, 0.74],
            intensity: 16.0,
            range: 28.0,
            inner_cone: 0.3,
            outer_cone: 0.6,
        });
    }

    // Overhead cool AreaQuad rim/fill light for multi-light GI contrast
    let cool_area = scene.create_node("Luz_Area_Fria", Some(lights_group));
    if let Some(node) = scene.get_mut(cool_area) {
        node.local_transform = Transform::from_trs(
            Vec3::new(3.5, 5.2, -2.5),
            Quat::from_euler(glam::EulerRot::YXZ, 0.65, -0.85, 0.0),
            Vec3::ONE,
        );
        node.light = Some(LightData {
            kind: LightKind::AreaQuad {
                width: 2.8,
                height: 2.2,
            },
            color: [0.62, 0.82, 1.0],
            intensity: 13.0,
            range: 28.0,
            inner_cone: 0.3,
            outer_cone: 0.6,
        });
    }

    // Cyan arcane Point light around the floating relic
    let relic_light = scene.create_node("Luz_Reliquia_Ciano", Some(lights_group));
    if let Some(node) = scene.get_mut(relic_light) {
        node.local_transform = Transform::from_position(Vec3::new(0.0, 1.95, -2.5));
        node.light = Some(LightData {
            kind: LightKind::Point,
            color: [0.22, 0.88, 1.0],
            intensity: 10.0,
            range: 12.0,
            inner_cone: 0.3,
            outer_cone: 0.6,
        });
    }

    // -------------------------------------------------------------------------
    // 8. Pushable Dynamic Physics Props (Crates & Metallic Balls)
    // -------------------------------------------------------------------------
    let props_group = scene.create_node("Objetos_Dinamicos", Some(root_folder));
    let crate_he = Vec3::splat(0.30);
    let crate_mesh = scene.add_mesh(create_box(crate_he));
    let crate_mat = scene.add_material(DisneyMaterial {
        name: "Caixa Madeira Envernizada".to_string(),
        base_color: [0.58, 0.36, 0.18],
        roughness: 0.42,
        ..Default::default()
    });
    for (idx, pos) in [
        Vec3::new(-2.4, 0.30, 0.4),
        Vec3::new(-1.75, 0.30, 0.15),
        Vec3::new(-2.1, 0.90, 0.3),
    ]
    .into_iter()
    .enumerate()
    {
        let cid = scene.create_node(format!("Caixa_Dinamica_{}", idx + 1), Some(props_group));
        if let Some(node) = scene.get_mut(cid) {
            node.local_transform = Transform::from_position(pos);
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: crate_mesh,
                material_id: crate_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Dynamic,
                shape: ColliderShape::Box {
                    half_extents: crate_he.to_array(),
                },
                mass: 4.0,
                friction: 0.55,
                restitution: 0.12,
            });
        }
    }

    let dyn_ball_r = 0.26;
    let dyn_ball_mesh = scene.add_mesh(create_uv_sphere(dyn_ball_r, 24, 18));
    for (idx, (pos, mat_id)) in [
        (Vec3::new(0.85, dyn_ball_r, 0.25), copper_mat_id),
        (Vec3::new(1.55, dyn_ball_r, -0.35), gold_mat_id),
    ]
    .into_iter()
    .enumerate()
    {
        let bid = scene.create_node(format!("Esfera_Dinamica_{}", idx + 1), Some(props_group));
        if let Some(node) = scene.get_mut(bid) {
            node.local_transform = Transform::from_position(pos);
            node.mesh_renderer = Some(MeshRendererComp {
                mesh_id: dyn_ball_mesh,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            node.physics = Some(PhysicsComp {
                body_kind: BodyKind::Dynamic,
                shape: ColliderShape::Sphere { radius: dyn_ball_r },
                mass: 2.5,
                friction: 0.4,
                restitution: 0.45,
            });
        }
    }

    // -------------------------------------------------------------------------
    // 9. Playable Third-Person Characters (`Aegis` & `Lyra`)
    // -------------------------------------------------------------------------
    let (aegis_id, lyra_id) = characters::spawn_both_characters(&mut scene);

    // Align character capsule centers with ground y=0 while keeping boot soles flush at y=0.
    configure_character_ground_alignment(
        &mut scene,
        aegis_id,
        Vec3::new(-1.35, 0.0, 2.35),
        Quat::from_rotation_y(-0.86 * PI),
        0.90,
    );
    if let Some(n) = scene.get_mut(aegis_id) {
        n.script = Some(ScriptComp {
            name: "player_third_person".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/player_third_person.rhai").to_string(),
            enabled: true,
        });
    }
    configure_character_ground_alignment(
        &mut scene,
        lyra_id,
        Vec3::new(1.45, 0.0, 2.15),
        Quat::from_rotation_y(0.84 * PI),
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
        n.local_transform = Transform::from_position(Vec3::new(-1.0, 2.7, 7.0));
        n.camera = Some(scene::CameraComp::default());
        n.script = Some(ScriptComp {
            name: "third_person_camera".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/third_person_camera.rhai").to_string(),
            enabled: true,
        });
    }

    // -------------------------------------------------------------------------
    // 10. Ambient Courtyard Audio
    // -------------------------------------------------------------------------
    let ambient_id = scene.create_node("Audio_Ambiente_Patio", Some(root_folder));
    if let Some(node) = scene.get_mut(ambient_id) {
        node.local_transform = Transform::from_position(Vec3::new(0.0, 1.5, 0.0));
        node.audio = Some(AudioComp {
            clip_name: "ambient_courtyard".to_string(),
            volume: 0.35,
            pitch: 1.0,
            looping: true,
            spatial_3d: false,
            min_distance: 2.0,
            max_distance: 45.0,
            playing: true,
        });
    }

    scene.propagate_transforms();
    scene.sync_prev_transforms();
    characters::update_all_character_meshes_with_dt(&mut scene, 0.016);

    console.info(
        "Showcase",
        "Cena 'Pátio Prismático' construída com sucesso (Aegis + Lyra + Relíquia GLB).",
    );

    ShowcaseInfo {
        scene,
        aegis_id,
        lyra_id,
        relic_id,
        orb_id,
        relic_glb_path,
    }
}

/// Positions a character root so its physics capsule bottom rests on `foot_pos.y`
/// while shifting child visual meshes down by `capsule_bottom_offset` so boot soles stay at `foot_pos.y`.
pub fn configure_character_ground_alignment(
    scene: &mut SceneGraph,
    char_id: EntityId,
    foot_pos: Vec3,
    rotation: Quat,
    capsule_bottom_offset: f32,
) {
    if let Some(node) = scene.get_mut(char_id) {
        node.local_transform = Transform::from_trs(
            foot_pos + Vec3::Y * capsule_bottom_offset,
            rotation,
            Vec3::ONE,
        );
    }
    let children = scene
        .get(char_id)
        .map(|n| n.children.clone())
        .unwrap_or_default();
    for cid in children {
        if let Some(cnode) = scene.get_mut(cid) {
            cnode.local_transform.position.y -= capsule_bottom_offset;
        }
    }
}

/// Returns the vertical distance from a character root's physics center down to its boot soles.
pub fn character_capsule_bottom_offset(scene: &SceneGraph, char_id: EntityId) -> f32 {
    if let Some(physics) = scene.get(char_id).and_then(|n| n.physics) {
        if let ColliderShape::Capsule {
            half_height,
            radius,
        } = physics.shape
        {
            return half_height + radius;
        }
    }
    0.85
}

fn arcane_relic_material() -> DisneyMaterial {
    DisneyMaterial {
        name: "Arcane Relic Crystal".to_string(),
        base_color: [0.30, 0.85, 0.98],
        metallic: 0.72,
        roughness: 0.14,
        specular: 0.8,
        clearcoat: 0.95,
        clearcoat_roughness: 0.04,
        ior: 1.65,
        transmission: 0.25,
        emission: [0.15, 0.85, 1.0],
        emission_strength: 3.2,
        ..DisneyMaterial::default()
    }
}

/// Generates a sculpted multi-tiered crystalline octahedron + equatorial prism relic mesh.
pub fn create_arcane_relic_mesh() -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    let mut push_tri = |a: Vec3, b: Vec3, c: Vec3, uva: Vec2, uvb: Vec2, uvc: Vec2| {
        let n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        let base = vertices.len() as u32;
        vertices.push(Vertex {
            position: a.to_array(),
            normal: n.to_array(),
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: uva.to_array(),
        });
        vertices.push(Vertex {
            position: b.to_array(),
            normal: n.to_array(),
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: uvb.to_array(),
        });
        vertices.push(Vertex {
            position: c.to_array(),
            normal: n.to_array(),
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: uvc.to_array(),
        });
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    // Central faceted crystal spire (8-sided double pyramid)
    let sides = 8usize;
    let apex_top = Vec3::new(0.0, 0.48, 0.0);
    let apex_bot = Vec3::new(0.0, -0.42, 0.0);
    let mid_r = 0.22;
    let ring: Vec<Vec3> = (0..sides)
        .map(|i| {
            let a = (i as f32 / sides as f32) * TAU;
            Vec3::new(mid_r * a.cos(), 0.02, mid_r * a.sin())
        })
        .collect();

    for i in 0..sides {
        let next = (i + 1) % sides;
        let u0 = i as f32 / sides as f32;
        let u1 = (i + 1) as f32 / sides as f32;
        push_tri(
            ring[next],
            ring[i],
            apex_top,
            Vec2::new(u1, 0.5),
            Vec2::new(u0, 0.5),
            Vec2::new(0.5 * (u0 + u1), 1.0),
        );
        push_tri(
            ring[i],
            ring[next],
            apex_bot,
            Vec2::new(u0, 0.5),
            Vec2::new(u1, 0.5),
            Vec2::new(0.5 * (u0 + u1), 0.0),
        );
    }

    // Four orbiting prism shards around the equator
    for k in 0..4 {
        let angle = (k as f32) * (PI * 0.5) + PI * 0.25;
        let center = Vec3::new(0.32 * angle.cos(), 0.02, 0.32 * angle.sin());
        let radial = Vec3::new(angle.cos(), 0.0, angle.sin());
        let tangent = Vec3::new(-angle.sin(), 0.0, angle.cos());
        let s_top = center + Vec3::Y * 0.16;
        let s_bot = center - Vec3::Y * 0.16;
        let p_out = center + radial * 0.08;
        let p_in = center - radial * 0.06;
        let p_l = center - tangent * 0.07;
        let p_r = center + tangent * 0.07;

        let quad = [p_out, p_r, p_in, p_l];
        for j in 0..4 {
            let jn = (j + 1) % 4;
            push_tri(
                quad[jn],
                quad[j],
                s_top,
                Vec2::new(1.0, 0.5),
                Vec2::new(0.0, 0.5),
                Vec2::new(0.5, 1.0),
            );
            push_tri(
                quad[j],
                quad[jn],
                s_bot,
                Vec2::new(0.0, 0.5),
                Vec2::new(1.0, 0.5),
                Vec2::new(0.5, 0.0),
            );
        }
    }

    let mut mesh = MeshData {
        name: "ArcaneRelic".to_string(),
        vertices,
        indices,
        skin: None,
        aabb: Aabb::empty(),
    };
    mesh.recompute_aabb();
    mesh.compute_tangents();
    mesh
}

fn ensure_arcane_relic_glb(path: &Path) -> Result<(), String> {
    if path.exists() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory '{}': {e}", parent.display()))?;
    }
    let mesh = create_arcane_relic_mesh();
    let mat = arcane_relic_material();
    write_procedural_glb(path, &mesh, &mat)
}
