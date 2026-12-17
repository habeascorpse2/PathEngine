//! Rhai gameplay scripting runtime and console logging for PathGame.

pub mod commands;
pub mod console;
pub mod input_map;
pub mod runtime;

pub use commands::{
    apply_commands, apply_scene_commands, AppliedSideEffects, ScriptCharacterMotion, ScriptCommand,
    ScriptSpawnRequest, ScriptStepEffects,
};
pub use console::{ConsoleLog, LogEntry, LogLevel};
pub use engine_core;
pub use runtime::{CompiledScript, ScriptFrameContext, ScriptRuntime};
pub use scene;

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{DisneyMaterial, EntityId, InputState, KeyCode, Transform};
    use glam::Vec3;
    use scene::{CharacterComp, MeshRendererComp, SceneGraph, ScriptComp};
    use std::path::PathBuf;

    fn make_entity_with_script(
        scene: &mut SceneGraph,
        name: &str,
        script_name: &str,
        source: &str,
    ) -> EntityId {
        let mat_id = scene.add_material(DisneyMaterial::default());
        let id = scene.create_node(name, None);
        if let Some(node) = scene.get_mut(id) {
            node.mesh_renderer = Some(MeshRendererComp {
                material_id: mat_id,
                ..Default::default()
            });
            node.script = Some(ScriptComp {
                name: script_name.to_string(),
                source: source.to_string(),
                enabled: true,
            });
        }
        id
    }

    fn make_player(scene: &mut SceneGraph, pos: Vec3) -> EntityId {
        let id = scene.create_node("Player", None);
        if let Some(node) = scene.get_mut(id) {
            node.local_transform = Transform::from_position(pos);
            node.character = Some(CharacterComp {
                character_id: "hero".to_string(),
                display_name: "Hero".to_string(),
                active: true,
                ..Default::default()
            });
        }
        scene.propagate_transforms();
        id
    }

    fn asset_script_path(file_name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/ColinaDoSino/assets/scripts")
            .join(file_name)
    }

    #[test]
    fn compile_and_run_on_start_and_on_update_commands() {
        let mut scene = SceneGraph::new();
        let src = r#"
            fn on_start(ctx) {
                log("boot:" + ctx.entity_name);
                set_emission(0.1, 0.8, 1.0, 3.5);
            }

            fn on_update(ctx) {
                translate(0.0, 2.0 * ctx.dt, 0.0);
            }
        "#;
        let entity = make_entity_with_script(&mut scene, "Crystal", "crystal", src);

        let mut runtime = ScriptRuntime::new();
        let mut console = ConsoleLog::new();
        let input = InputState::new();

        // First tick runs both on_start and on_update.
        let cmds1 = runtime.tick(&scene, &input, 0.0, 0.5, &mut console);
        assert!(cmds1.contains(&ScriptCommand::Log {
            level: "info".to_string(),
            message: "boot:Crystal".to_string(),
        }));
        assert!(cmds1.contains(&ScriptCommand::SetEmission {
            entity,
            color: [0.1, 0.8, 1.0],
            strength: 3.5,
        }));
        assert!(cmds1.contains(&ScriptCommand::Translate {
            entity,
            delta: Vec3::new(0.0, 1.0, 0.0),
        }));
        assert!(runtime.check_syntax(src).is_ok());
        assert!(runtime.check_syntax("fn broken( { !!!").is_err());

        let (impulses, sounds) = ScriptRuntime::apply_commands(&cmds1, &mut scene, &mut console);
        assert!(impulses.is_empty());
        assert!(sounds.is_empty());
        assert_eq!(
            scene.get(entity).unwrap().local_transform.position,
            Vec3::new(0.0, 1.0, 0.0)
        );
        let mat_id = scene.get(entity).unwrap().mesh_renderer.unwrap().material_id;
        let mat = scene.get_material(mat_id).unwrap();
        assert_eq!(mat.emission, [0.1, 0.8, 1.0]);
        assert_eq!(mat.emission_strength, 3.5);
        assert_eq!(console.entries().len(), 1);
        assert_eq!(console.entries()[0].level, LogLevel::Info);
        assert_eq!(console.entries()[0].message, "boot:Crystal");

        // Second tick only runs on_update (not on_start again).
        let cmds2 = runtime.tick(&scene, &input, 0.5, 0.25, &mut console);
        assert_eq!(
            cmds2,
            vec![ScriptCommand::Translate {
                entity,
                delta: Vec3::new(0.0, 0.5, 0.0),
            }]
        );
    }

    #[test]
    fn hot_reload_replaces_behavior_and_reset_retriggers_start() {
        let mut scene = SceneGraph::new();
        let src_v1 = r#"
            fn on_start(ctx) { log("v1_start"); }
            fn on_update(ctx) { translate(1.0, 0.0, 0.0); }
        "#;
        let entity = make_entity_with_script(&mut scene, "Mover", "mover", src_v1);

        let mut runtime = ScriptRuntime::new();
        let mut console = ConsoleLog::new();
        let input = InputState::new();

        let cmds1 = runtime.tick(&scene, &input, 0.0, 0.016, &mut console);
        assert!(cmds1.contains(&ScriptCommand::Translate {
            entity,
            delta: Vec3::new(1.0, 0.0, 0.0),
        }));

        // Explicit reload_script replaces behavior immediately.
        let src_v2 = r#"
            fn on_start(ctx) { log("v2_start"); }
            fn on_update(ctx) { translate(0.0, 0.0, -3.0); }
        "#;
        scene.get_mut(entity).unwrap().script.as_mut().unwrap().source = src_v2.to_string();
        assert!(runtime.reload_script(entity, "mover", src_v2, &mut console));

        let cmds2 = runtime.tick(&scene, &input, 0.1, 0.016, &mut console);
        assert!(cmds2.contains(&ScriptCommand::Log {
            level: "info".to_string(),
            message: "v2_start".to_string(),
        }));
        assert!(cmds2.contains(&ScriptCommand::Translate {
            entity,
            delta: Vec3::new(0.0, 0.0, -3.0),
        }));

        // Auto hot-reload when ScriptComp.source changes in scene without manual reload_script.
        let src_v3 = r#"
            fn on_update(ctx) { set_scale(2.0, 2.0, 2.0); }
        "#;
        scene.get_mut(entity).unwrap().script.as_mut().unwrap().source = src_v3.to_string();
        let cmds3 = runtime.tick(&scene, &input, 0.2, 0.016, &mut console);
        assert_eq!(
            cmds3,
            vec![ScriptCommand::SetScale {
                entity,
                scale: Vec3::splat(2.0),
            }]
        );

        // Reset clears started flag & scope so on_start runs again on next Play tick.
        assert!(runtime.scripts().get(&entity).unwrap().started);
        runtime.reset();
        assert!(!runtime.scripts().get(&entity).unwrap().started);
    }

    #[test]
    fn syntax_and_runtime_error_recovery() {
        let mut scene = SceneGraph::new();
        let bad_syntax = "fn on_update(ctx) { let x = ; }";
        let entity = make_entity_with_script(&mut scene, "Broken", "broken", bad_syntax);

        let mut runtime = ScriptRuntime::new();
        let mut console = ConsoleLog::new();
        let input = InputState::new();

        // Syntax error logs once without panicking and does not spam on subsequent ticks.
        let cmds = runtime.tick(&scene, &input, 0.0, 0.016, &mut console);
        assert!(cmds.is_empty());
        assert_eq!(console.entries().len(), 1);
        assert_eq!(console.entries()[0].level, LogLevel::Error);

        let _ = runtime.tick(&scene, &input, 0.016, 0.016, &mut console);
        assert_eq!(console.entries().len(), 1);

        // Fix syntax, introduce runtime error (division by zero).
        let runtime_err = r#"
            fn on_update(ctx) {
                let x = 1 / 0;
            }
        "#;
        scene
            .get_mut(entity)
            .unwrap()
            .script
            .as_mut()
            .unwrap()
            .source = runtime_err.to_string();

        let cmds = runtime.tick(&scene, &input, 0.032, 0.016, &mut console);
        assert!(cmds.is_empty());
        assert_eq!(console.entries().len(), 2);
        assert_eq!(console.entries()[1].level, LogLevel::Error);

        // Next tick does not duplicate the same runtime error.
        let _ = runtime.tick(&scene, &input, 0.048, 0.016, &mut console);
        assert_eq!(console.entries().len(), 2);

        // Recover by fixing the script.
        let fixed = r#"fn on_update(ctx) { set_pos(1.0, 2.0, 3.0); }"#;
        scene
            .get_mut(entity)
            .unwrap()
            .script
            .as_mut()
            .unwrap()
            .source = fixed.to_string();
        assert!(runtime.reload_script(entity, "broken", fixed, &mut console));
        let cmds = runtime.tick(&scene, &input, 0.064, 0.016, &mut console);
        assert_eq!(
            cmds,
            vec![ScriptCommand::SetPosition {
                entity,
                pos: Vec3::new(1.0, 2.0, 3.0),
            }]
        );

        console.clear();
        assert!(console.is_empty());
    }

    #[test]
    fn key_mapping_supports_expected_desktop_keys() {
        let mut scene = SceneGraph::new();
        let src = r#"
            fn on_update(ctx) {
                if is_key_down("W") && is_key_down("Shift") && is_key_just_pressed("Space") {
                    apply_impulse(0.0, 10.0, 0.0);
                }
            }
        "#;
        let entity = make_entity_with_script(&mut scene, "InputTester", "input_test", src);

        let mut runtime = ScriptRuntime::new();
        let mut console = ConsoleLog::new();
        let mut input = InputState::new();
        input.begin_frame();
        input.on_key(KeyCode::W, true);
        input.on_key(KeyCode::LShift, true);
        input.on_key(KeyCode::Space, true);

        let cmds = runtime.tick(&scene, &input, 0.0, 0.016, &mut console);
        assert_eq!(
            cmds,
            vec![ScriptCommand::ApplyImpulse {
                entity,
                impulse: Vec3::new(0.0, 10.0, 0.0),
            }]
        );

        // Next frame: Space is still down, no longer just_pressed.
        input.begin_frame();
        let cmds2 = runtime.tick(&scene, &input, 0.016, 0.016, &mut console);
        assert!(cmds2.is_empty());
    }

    #[test]
    fn builtin_floating_relic_and_beacon_pulse_scripts() {
        let relic_src = std::fs::read_to_string(asset_script_path("floating_relic.rhai"))
            .expect("read floating_relic.rhai");
        let beacon_src = std::fs::read_to_string(asset_script_path("beacon_pulse.rhai"))
            .expect("read beacon_pulse.rhai");

        let mut scene = SceneGraph::new();
        let relic = make_entity_with_script(&mut scene, "Relic", "floating_relic", &relic_src);
        let beacon = make_entity_with_script(&mut scene, "Beacon", "beacon_pulse", &beacon_src);

        let mut runtime = ScriptRuntime::new();
        let mut console = ConsoleLog::new();
        let input = InputState::new();

        let cmds = runtime.tick(&scene, &input, 0.5, 0.016, &mut console);
        let _ = ScriptRuntime::apply_commands(&cmds, &mut scene, &mut console);

        // No compile/runtime errors recorded.
        assert!(
            console
                .entries()
                .iter()
                .all(|e| e.level != LogLevel::Error),
            "unexpected errors: {:?}",
            console.entries()
        );

        assert!(cmds.iter().any(|c| matches!(c, ScriptCommand::Translate { entity, .. } if *entity == relic)));
        assert!(cmds.iter().any(|c| matches!(c, ScriptCommand::RotateY { entity, .. } if *entity == relic)));
        assert!(cmds.iter().any(|c| matches!(c, ScriptCommand::SetEmission { entity, strength, .. } if *entity == relic && *strength > 0.0)));
        assert!(cmds.iter().any(|c| matches!(c, ScriptCommand::SetEmission { entity, strength, .. } if *entity == beacon && *strength > 0.0)));
    }

    #[test]
    fn builtin_interactive_orb_key_and_collision() {
        let orb_src = std::fs::read_to_string(asset_script_path("interactive_orb.rhai"))
            .expect("read interactive_orb.rhai");

        let mut scene = SceneGraph::new();
        let _player = make_player(&mut scene, Vec3::new(0.0, 0.0, 0.0));
        let orb = make_entity_with_script(&mut scene, "Orb", "interactive_orb", &orb_src);
        scene.get_mut(orb).unwrap().local_transform.position = Vec3::new(1.5, 0.0, 0.0);
        scene.propagate_transforms();

        let mut runtime = ScriptRuntime::new();
        let mut console = ConsoleLog::new();
        let mut input = InputState::new();
        input.begin_frame();
        input.on_key(KeyCode::E, true);

        let cmds = runtime.tick(&scene, &input, 0.2, 0.016, &mut console);
        let (impulses, sounds) = ScriptRuntime::apply_commands(&cmds, &mut scene, &mut console);

        assert_eq!(impulses.len(), 1);
        assert_eq!(impulses[0].0, orb);
        assert!(impulses[0].1.y > 0.0);

        assert_eq!(
            sounds,
            vec![(orb, "chime".to_string(), 0.9, true)]
        );

        let mat_id = scene.get(orb).unwrap().mesh_renderer.unwrap().material_id;
        let mat = scene.get_material(mat_id).unwrap();
        assert!(mat.emission_strength > 5.0);
        assert!((mat.metallic - 0.85).abs() < 1e-5);

        // Also test collision trigger without E key pressed.
        let col_cmds = runtime.dispatch_collision(orb, "Player", 4.2, &mut console);
        let (col_impulses, col_sounds) =
            ScriptRuntime::apply_commands(&col_cmds, &mut scene, &mut console);
        assert_eq!(col_impulses.len(), 1);
        assert_eq!(col_sounds, vec![(orb, "chime".to_string(), 0.9, true)]);
        assert!(
            console
                .entries()
                .iter()
                .all(|e| e.level != LogLevel::Error),
            "unexpected errors: {:?}",
            console.entries()
        );
    }

    #[test]
    fn extended_character_and_gameplay_primitives_work() {
        let mut scene = SceneGraph::new();
        let hero = make_player(&mut scene, Vec3::new(0.0, 0.5, 0.0));
        let cap_mat = scene.add_material(DisneyMaterial::default());
        let cap = scene.create_node("Hero_Cap", Some(hero));
        if let Some(n) = scene.get_mut(cap) {
            n.mesh_renderer = Some(MeshRendererComp {
                material_id: cap_mat,
                ..Default::default()
            });
        }

        let hero_script = r#"
            fn on_update(ctx) {
                if !is_active_character() { return; }
                let vx = 0.0;
                let vz = 0.0;
                if is_key_down("W") {
                    vx += ctx.cam_fwd_x * ctx.move_speed;
                    vz += ctx.cam_fwd_z * ctx.move_speed;
                }
                move_character(vx, vz, is_key_just_pressed("Space"), true);
                let total = add_global("coins", 1.0);
                set_child_color("Hero_Cap", 0.9, 0.1, 0.1);
                set_hud("Hero | Moedas: " + total, "Online");
                set_banner("VITÓRIA", "Teste OK");
                spawn_object("fireball", ctx.pos_x, ctx.pos_y, ctx.pos_z, 0.0, 1.0, -5.0, 1.0, 0.4, 0.1, 0.15, 2.0);
                set_player_vy(8.5);
            }
        "#;
        if let Some(n) = scene.get_mut(hero) {
            n.script = Some(ScriptComp {
                name: "hero".to_string(),
                source: hero_script.to_string(),
                enabled: true,
            });
        }

        let pickup = make_entity_with_script(
            &mut scene,
            "Coin_1",
            "coin",
            r#"
            fn on_update(ctx) {
                if ctx.distance_to_player < 2.0 {
                    set_enabled(false);
                }
            }
            "#,
        );
        scene.get_mut(pickup).unwrap().local_transform.position = Vec3::new(0.5, 0.5, 0.0);
        scene.propagate_transforms();

        let mut runtime = ScriptRuntime::new();
        let mut console = ConsoleLog::new();
        let mut input = InputState::new();
        input.begin_frame();
        input.on_key(KeyCode::W, true);
        input.on_key(KeyCode::Space, true);

        let fctx = ScriptFrameContext {
            active_character: Some(hero),
            cam_fwd_xz: Vec3::NEG_Z,
            cam_right_xz: Vec3::X,
            player_foot_pos: Some(Vec3::new(0.0, 0.5, 0.0)),
            player_vel_y: 0.0,
            player_grounded: true,
        };
        let cmds = runtime.tick_with_context(&scene, &input, 0.1, 0.016, &fctx, &mut console);
        let fx = ScriptRuntime::apply_scene_commands(&cmds, &mut scene, &mut console);

        assert!(console.entries().iter().all(|e| e.level != LogLevel::Error), "{:?}", console.entries());
        assert_eq!(fx.char_motions.len(), 1);
        assert_eq!(fx.char_motions[0].entity, hero);
        assert!(fx.char_motions[0].vel_xz.z < -4.0);
        assert!(fx.char_motions[0].jump);
        assert_eq!(fx.spawns.len(), 1);
        assert_eq!(fx.spawns[0].kind, "fireball");
        assert_eq!(fx.force_vertical_vels, vec![(hero, 8.5)]);
        assert_eq!(fx.hud_text, Some(("Hero | Moedas: 1.0".to_string(), "Online".to_string())));
        assert_eq!(fx.banner, Some(Some(("VITÓRIA".to_string(), "Teste OK".to_string()))));
        assert!(!scene.get(pickup).unwrap().enabled);
        assert!((scene.get_material(cap_mat).unwrap().base_color[0] - 0.9).abs() < 1e-4);
    }
}
