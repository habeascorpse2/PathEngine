//! PathGame Studio & Runtime Engine library modules.

pub mod anim_editor;
pub mod app;
pub mod asset_manager;
pub mod audio_window;
pub mod cli;
pub mod deadspace;
pub mod dnd;
pub mod engine_state;
pub mod fur;
pub mod gizmo;
pub mod hierarchy;
pub mod material_editor;
pub mod platformer;
pub mod script_editor;
pub mod showcase;
pub mod ui;
pub mod world1_1;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use engine_core::{IntegratorMode, ToneMapMode, ViewportRenderMode};
    use scripting::ConsoleLog;

    use crate::cli::{parse_cli_args, CliCharacter};
    use crate::engine_state::EngineState;
    use crate::showcase::build_showcase_scene;
    use crate::ui::{configure_studio_theme, load_studio_fonts};

    #[test]
    fn showcase_spawns_characters_imports_glb_attaches_scripts_and_has_valid_aabbs() {
        let mut console = ConsoleLog::new();
        let info = build_showcase_scene(&mut console);

        // Both Aegis and Lyra exist with valid CharacterComp active flags.
        let aegis_node = info.scene.get(info.aegis_id).expect("Aegis missing");
        let lyra_node = info.scene.get(info.lyra_id).expect("Lyra missing");
        assert_eq!(aegis_node.name, "Aegis");
        assert_eq!(lyra_node.name, "Lyra");
        assert!(aegis_node.character.as_ref().unwrap().active);
        assert!(!lyra_node.character.as_ref().unwrap().active);
        assert_eq!(
            characters::active_character_entity(&info.scene),
            Some(info.aegis_id)
        );

        // Procedural arcane_relic.glb was generated and imported into the scene.
        assert!(
            info.relic_glb_path.exists(),
            "Expected {} to exist",
            info.relic_glb_path.display()
        );
        let relic_node = info.scene.get(info.relic_id).expect("Relic missing");
        assert!(relic_node.world_matrix.w_axis.y > 1.0);

        // Required scripts attached.
        let script_names: Vec<&str> = info
            .scene
            .nodes()
            .values()
            .filter_map(|n| n.script.as_ref().map(|s| s.name.as_str()))
            .collect();
        assert!(script_names.contains(&"floating_relic"));
        assert!(script_names.contains(&"beacon_pulse"));
        assert!(script_names.contains(&"interactive_orb"));

        // Every registered mesh has a valid finite AABB and every rendered node has finite world_matrix.
        assert!(!info.scene.meshes.is_empty());
        for mesh in &info.scene.meshes {
            assert!(
                mesh.aabb.is_valid(),
                "Mesh '{}' has invalid AABB {:?}",
                mesh.name,
                mesh.aabb
            );
        }
        for node in info.scene.nodes().values() {
            for col in 0..4 {
                assert!(node.world_matrix.col(col).is_finite());
            }
        }
    }

    #[test]
    fn cli_argument_parser_handles_all_flags_and_errors() {
        let args = vec![
            "--screenshot".to_string(),
            "/tmp/out.png".to_string(),
            "--integrator".to_string(),
            "restir-di".to_string(),
            "--frames".to_string(),
            "32".to_string(),
            "--width".to_string(),
            "1920".to_string(),
            "--height".to_string(),
            "1080".to_string(),
            "--character".to_string(),
            "lyra".to_string(),
            "--denoiser".to_string(),
            "off".to_string(),
            "--tonemap".to_string(),
            "aces".to_string(),
        ];

        let parsed = parse_cli_args(&args).expect("valid CLI flags should parse");
        assert_eq!(parsed.screenshot, Some(PathBuf::from("/tmp/out.png")));
        assert_eq!(parsed.integrator, IntegratorMode::ReStirDI);
        assert_eq!(parsed.frames, 32);
        assert_eq!(parsed.width, 1920);
        assert_eq!(parsed.height, 1080);
        assert_eq!(parsed.character, CliCharacter::Lyra);
        assert!(!parsed.denoiser);
        assert_eq!(parsed.denoiser_mode, engine_core::DenoiserMode::Off);
        assert_eq!(parsed.tonemap, ToneMapMode::AcesFilmic);

        let pt_pure = parse_cli_args(&[
            "--mode".to_string(),
            "raster".to_string(),
            "--integrator".to_string(),
            "pt-pure".to_string(),
            "--denoiser".to_string(),
            "optix".to_string(),
            "--tonemap".to_string(),
            "reinhard".to_string(),
        ])
        .unwrap();
        assert_eq!(pt_pure.viewport_mode, ViewportRenderMode::Raster);
        assert_eq!(pt_pure.integrator, IntegratorMode::PurePathTracing);
        assert!(pt_pure.denoiser);
        assert_eq!(pt_pure.denoiser_mode, engine_core::DenoiserMode::OptixAi);
        assert_eq!(pt_pure.tonemap, ToneMapMode::Reinhard);

        assert!(parse_cli_args(&["--mode".to_string(), "invalid".to_string()]).is_err());

        assert!(parse_cli_args(&["--integrator".to_string(), "bad".to_string()]).is_err());
        assert!(parse_cli_args(&["--frames".to_string(), "0".to_string()]).is_err());
        assert!(parse_cli_args(&["--character".to_string(), "nobody".to_string()]).is_err());
        assert!(parse_cli_args(&["--denoiser".to_string(), "maybe".to_string()]).is_err());
        assert!(parse_cli_args(&["--unknown-flag".to_string()]).is_err());
    }

    #[test]
    fn switch_active_character_toggles_between_aegis_and_lyra() {
        let mut state = EngineState::new(false);
        let marco_id = state.scene.find_by_name("Marco").expect("Marco must exist");
        let aegis_id = state.scene.find_by_name("Aegis").expect("Aegis must exist");
        let lyra_id = state.scene.find_by_name("Lyra").expect("Lyra must exist");

        assert_eq!(state.active_character, marco_id);
        assert!(state.scene.get(marco_id).unwrap().character.as_ref().unwrap().active);

        assert!(state.switch_active_character(lyra_id));
        assert_eq!(state.active_character, lyra_id);
        assert!(!state.scene.get(marco_id).unwrap().character.as_ref().unwrap().active);
        assert!(!state.scene.get(aegis_id).unwrap().character.as_ref().unwrap().active);
        assert!(state.scene.get(lyra_id).unwrap().character.as_ref().unwrap().active);
        assert_eq!(characters::active_character_entity(&state.scene), Some(lyra_id));

        state.cycle_active_character();
        assert_eq!(state.active_character, marco_id);
    }

    #[test]
    fn studio_fonts_load_non_empty_proportional_and_monospace_and_layout_portuguese() {
        let fonts = load_studio_fonts();
        assert!(!fonts.font_data.is_empty(), "expected loaded TTF font data");
        assert!(
            !fonts
                .families
                .get(&egui::FontFamily::Proportional)
                .is_none_or(Vec::is_empty),
            "Proportional font family must not be empty"
        );
        assert!(
            !fonts
                .families
                .get(&egui::FontFamily::Monospace)
                .is_none_or(Vec::is_empty),
            "Monospace font family must not be empty"
        );

        let ctx = egui::Context::default();
        configure_studio_theme(&ctx);
        let raw_input = egui::RawInput::default();
        let mut full_output = ctx.run_ui(raw_input, |ui| {
            let galley = ui.ctx().fonts_mut(|f| {
                f.layout_no_wrap(
                    "Árvore de Objetos · Rasterização ▶ ⏸ ⏹ ★ ● ○".to_string(),
                    egui::FontId::proportional(14.0),
                    egui::Color32::WHITE,
                )
            });
            assert!(galley.size().x > 100.0, "expected positive text layout width");
            assert!(galley.size().y > 10.0, "expected positive text layout height");
        });
        assert!(!full_output.textures_delta.set.is_empty());
        full_output.textures_delta.clear();
    }

    #[test]
    fn editor_starts_in_raster_play_switches_to_pathtracer_and_restores() {
        let mut state = EngineState::new(false);
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::Raster);

        state.enter_play_mode();
        assert!(state.play_mode);
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::PathTracer);

        state.exit_play_mode();
        assert!(!state.play_mode);
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::Raster);

        state.toggle_viewport_mode();
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::PathTracer);
        state.toggle_viewport_mode();
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::Raster);
    }

    #[test]
    fn animation_editor_skeleton_bones_keyframes_and_new_clip() {
        let mut state = EngineState::new(false);
        let aegis_id = state.scene.find_by_name("Aegis").expect("Aegis exists");

        let bones = crate::anim_editor::collect_skeleton_world_bones(&state.scene, aegis_id);
        assert!(bones.len() >= 16, "expected full humanoid rig");
        assert!(bones.iter().all(|b| b.world_pos.is_finite()));

        let new_clip_id = crate::anim_editor::create_new_clip_for_entity(
            &mut state.scene,
            aegis_id,
            "Saudacao".to_string(),
            2.0,
        )
        .expect("new clip created");
        let clip = state.scene.get_clip_mut(new_clip_id).unwrap();
        let pose = engine_core::Transform::from_trs(
            glam::Vec3::new(0.0, 0.25, 0.0),
            glam::Quat::from_rotation_y(0.5),
            glam::Vec3::ONE,
        );
        crate::anim_editor::upsert_joint_keyframe(clip, 4, 0.75, pose);
        assert!(clip.channels.iter().any(|c| c.joint_index == 4));
        assert!(crate::anim_editor::remove_joint_keyframe(clip, 4, 0.75));
        assert!(!clip.channels.iter().any(|c| c.joint_index == 4));

        crate::anim_editor::refresh_skinned_entity(&mut state, aegis_id);
        assert!(!state.dirty_meshes.is_empty());
    }

    #[test]
    fn script_editor_scan_templates_syntax_check_and_attach() {
        let mut state = EngineState::new(false);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/ColinaDoSino/assets/scripts");
        let found = crate::script_editor::scan_disk_scripts(&root);
        assert!(found.len() >= 3, "expected built-in .rhai scripts");

        let tmp_dir = std::env::temp_dir().join(format!("pathgame_script_test_{}", std::process::id()));
        let created = crate::script_editor::create_script_file(&tmp_dir, "demo_orb", 1)
            .expect("create script file");
        assert!(created.exists());
        let src = std::fs::read_to_string(&created).unwrap();
        assert!(state.scripts.check_syntax(&src).is_ok());

        let node_id = state.scene.create_node("TestScripted", None);
        assert!(crate::script_editor::attach_script_to_entity(
            &mut state,
            node_id,
            "demo_orb".to_string(),
            src,
        ));
        assert!(state.scene.get(node_id).unwrap().script.is_some());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn asset_manager_scan_presets_texture_import_and_assignment() {
        let mut state = EngineState::new(false);
        let assets_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/ColinaDoSino/assets");
        let entries = crate::asset_manager::scan_assets_dir(&assets_root);
        assert!(entries
            .iter()
            .any(|e| e.kind == crate::asset_manager::DiskAssetKind::Script));

        let gold_id = crate::asset_manager::create_material_from_preset(&mut state, "Ouro");
        let spawned = crate::asset_manager::instantiate_mesh_asset(
            &mut state,
            engine_core::MeshId(0),
        );
        assert!(crate::asset_manager::apply_material_to_selected(&mut state, gold_id));
        assert_eq!(
            state.scene.get(spawned).unwrap().mesh_renderer.unwrap().material_id,
            gold_id
        );

        let tmp_png = std::env::temp_dir().join(format!("pathgame_tex_test_{}.png", std::process::id()));
        image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 120, 60, 255]))
            .save(&tmp_png)
            .unwrap();
        let tex_id = crate::asset_manager::import_texture_file(&tmp_png, &mut state.scene, true)
            .expect("import png texture");
        assert!(crate::asset_manager::assign_texture_to_selected_material(
            &mut state,
            tex_id,
            crate::asset_manager::TextureSlot::BaseColor,
        ));
        assert_eq!(
            state.scene.get_material(gold_id).unwrap().base_color_tex,
            Some(tex_id)
        );
        let _ = std::fs::remove_file(&tmp_png);
    }

    #[test]
    fn studio_ui_renders_all_bottom_workspace_tabs_without_panic() {
        let mut state = EngineState::new(false);
        let mut ui_state = crate::ui::StudioUiState::default();
        let ctx = egui::Context::default();
        configure_studio_theme(&ctx);

        for tab in [
            crate::ui::BottomTab::Assets,
            crate::ui::BottomTab::Animation,
            crate::ui::BottomTab::Console,
        ] {
            ui_state.bottom_tab = tab;
            ui_state.window_scripts_open = tab == crate::ui::BottomTab::Assets;
            ui_state.window_materials_open = tab == crate::ui::BottomTab::Assets;
            ui_state.window_audio_open = tab == crate::ui::BottomTab::Console;
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(1440.0, 900.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw_input, |ui| {
                let _ = crate::ui::draw_studio_ui(
                    ui,
                    &mut state,
                    &mut ui_state,
                    egui::TextureId::Managed(0),
                    [1280, 720],
                    renderer::RendererStats::default(),
                    "Test GPU",
                );
            });
            out.textures_delta.clear();
        }
    }

    #[test]
    fn skeleton_bones_stay_grounded_with_character_boots_and_editor_starts_silent() {
        let state = EngineState::new(false);
        assert_eq!(
            state.audio.active_voice_count(),
            0,
            "Editor must start silent with zero active audio voices"
        );

        for name in ["Marco", "Aegis", "Lyra"] {
            let eid = state.scene.find_by_name(name).expect("character missing");
            let bones = crate::anim_editor::collect_skeleton_world_bones(&state.scene, eid);
            assert!(bones.len() >= 16);
            let foot_bone = bones
                .iter()
                .find(|b| b.name.contains("Foot"))
                .expect("foot bone missing");
            assert!(
                foot_bone.world_pos.y >= -0.05 && foot_bone.world_pos.y <= 0.25,
                "{name} foot bone should be grounded near y=0..0.2, got {}",
                foot_bone.world_pos.y
            );
        }
    }

    #[test]
    fn world_1_1_stage_and_platformer_gameplay_loop() {
        let mut console = ConsoleLog::new();
        let mut info = crate::world1_1::build_world_1_1_scene(&mut console);
        assert_eq!(info.green_stars.len(), 3);
        assert!(info.blocks.len() >= 10);
        assert!(info.coins.len() >= 8);
        assert!(info.enemies.len() >= 8);
        assert!(info.scene.textures.len() >= 4);
        for mesh in &info.scene.meshes {
            assert!(mesh.aabb.is_valid());
        }

        let mut plat = crate::platformer::PlatformerState::from_world_info(&info);
        let audio = audio::AudioEngine::new(false);
        let mut physics = physics::PhysicsWorld::new();
        physics.sync_from_scene(&info.scene);

        // 1. Bump a `?` block containing a SuperBell -> spawns pickup, collect it -> BellCat form!
        let bell_idx = plat
            .blocks
            .iter()
            .position(|b| b.kind == crate::world1_1::BlockKind::Question(crate::world1_1::QuestionReward::SuperBell))
            .expect("SuperBell ? block exists");
        plat.activate_block(&mut info.scene, &audio, &mut console, bell_idx, false);
        assert_eq!(plat.blocks[bell_idx].kind, crate::world1_1::BlockKind::Used);
        assert_eq!(plat.pickups.len(), 1);
        plat.apply_powerup_reward(
            &mut info.scene,
            &audio,
            &mut console,
            crate::world1_1::QuestionReward::SuperBell,
        );
        assert_eq!(plat.powerup, crate::platformer::PowerUpState::BellCat);
        assert!((info.scene.get(info.marco_id).unwrap().local_transform.scale.x - 1.18).abs() < 1e-4);

        // 2. Collect FireFlower -> throw fireball at first Goombo -> defeats it!
        plat.apply_powerup_reward(
            &mut info.scene,
            &audio,
            &mut console,
            crate::world1_1::QuestionReward::FireFlower,
        );
        assert_eq!(plat.powerup, crate::platformer::PowerUpState::Fire);
        let goombo_pos = plat.enemies[0].pos;
        plat.spawn_fireball(&mut info.scene, goombo_pos + glam::Vec3::Y * 0.45, glam::Vec3::NEG_Z);
        let _ = plat.post_move_step(
            &mut info.scene,
            &mut physics,
            &audio,
            &mut console,
            info.marco_id,
            info.start_pos,
            0.0,
            true,
            0.016,
        );
        assert_eq!(plat.enemies[0].state, crate::platformer::EnemyBehaviorState::Defeated);

        // 3. Collect a Coin and a Green Star, then touch Goal Flagpole -> stage_cleared!
        let coin_pos = plat.coins[0].base_pos;
        let _ = plat.post_move_step(
            &mut info.scene,
            &mut physics,
            &audio,
            &mut console,
            info.marco_id,
            coin_pos - glam::Vec3::Y * 0.5,
            0.0,
            true,
            0.016,
        );
        assert!(plat.coins_collected >= 1);

        let star_pos = plat.green_stars[0].base_pos;
        let _ = plat.post_move_step(
            &mut info.scene,
            &mut physics,
            &audio,
            &mut console,
            info.marco_id,
            star_pos - glam::Vec3::Y * 0.5,
            0.0,
            true,
            0.016,
        );
        assert!(plat.green_stars_collected[0]);

        let _ = plat.post_move_step(
            &mut info.scene,
            &mut physics,
            &audio,
            &mut console,
            info.marco_id,
            plat.flagpole_base + glam::Vec3::Y * 2.0,
            0.0,
            true,
            0.016,
        );
        assert!(plat.stage_cleared);
        assert!(plat.victory_bonus >= 500);
    }

    #[test]
    fn floating_windows_do_not_grow_across_frames() {
        let mut state = EngineState::new(false);
        let mut ui_state = crate::ui::StudioUiState {
            window_materials_open: true,
            window_audio_open: true,
            window_scripts_open: true,
            ..Default::default()
        };
        let ctx = egui::Context::default();
        configure_studio_theme(&ctx);

        let mut frame3_sizes: Option<[egui::Vec2; 3]> = None;
        let mut frame15_sizes: Option<[egui::Vec2; 3]> = None;

        for frame in 0..16 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(1440.0, 900.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw_input, |ui| {
                let _ = crate::ui::draw_studio_ui(
                    ui,
                    &mut state,
                    &mut ui_state,
                    egui::TextureId::Managed(0),
                    [1280, 720],
                    renderer::RendererStats::default(),
                    "Test GPU",
                );
            });
            out.textures_delta.clear();

            let sizes = [
                ctx.memory(|m| m.area_rect(egui::Id::unique("studio_win_materials")))
                    .map(|r| r.size())
                    .unwrap_or(egui::Vec2::ZERO),
                ctx.memory(|m| m.area_rect(egui::Id::unique("studio_win_audio")))
                    .map(|r| r.size())
                    .unwrap_or(egui::Vec2::ZERO),
                ctx.memory(|m| m.area_rect(egui::Id::unique("studio_win_scripts")))
                    .map(|r| r.size())
                    .unwrap_or(egui::Vec2::ZERO),
            ];
            if frame == 3 {
                frame3_sizes = Some(sizes);
            } else if frame == 15 {
                frame15_sizes = Some(sizes);
            }
        }

        let s3 = frame3_sizes.unwrap();
        let s15 = frame15_sizes.unwrap();
        for i in 0..3 {
            assert!(s3[i].x > 100.0 && s3[i].y > 100.0, "window {i} should exist");
            assert!(
                (s15[i].x - s3[i].x).abs() <= 1.0 && (s15[i].y - s3[i].y).abs() <= 1.0,
                "floating window {i} grew unboundedly: frame3={:?} frame15={:?}",
                s3[i],
                s15[i]
            );
        }
    }

    #[test]
    fn hierarchy_allows_selecting_child_entity() {
        let mut state = EngineState::new(false);
        let child_id = state
            .scene
            .find_by_name("Marco_Cap")
            .expect("Marco_Cap child should exist");
        assert_ne!(state.selected_entity, Some(child_id));

        state.search_filter = "Marco_Cap".to_string();
        let mut hier_state = crate::hierarchy::HierarchyState::default();
        let ctx = egui::Context::default();
        configure_studio_theme(&ctx);

        // Frame 1: find rendered label position for Marco_Cap
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(400.0, 600.0),
                )),
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = crate::hierarchy::draw_hierarchy_panel(
                        ui,
                        &mut state,
                        &mut hier_state,
                    );
                });
            },
        );
        out.textures_delta.clear();
        fn find_last_text_pos(
            shapes: &[egui::epaint::ClippedShape],
            needle: &str,
        ) -> Option<egui::Pos2> {
            let mut found = None;
            for cs in shapes {
                match &cs.shape {
                    egui::epaint::Shape::Text(t) => {
                        if t.galley.text() == needle {
                            found = Some(t.pos + egui::Vec2::new(12.0, 6.0));
                        }
                    }
                    egui::epaint::Shape::Vec(v) => {
                        for s in v {
                            if let egui::epaint::Shape::Text(t) = s {
                                if t.galley.text() == needle {
                                    found = Some(t.pos + egui::Vec2::new(12.0, 6.0));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            found
        }
        let target_pos = find_last_text_pos(&out.shapes, "Marco_Cap");
        let click_pos = target_pos.expect("Marco_Cap row must be visible when filtered");

        // Frames 2 & 3: simulate pointer move, press, release on Marco_Cap row
        for pressed in [true, false] {
            let events = vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ];
            let mut step_out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::Vec2::new(400.0, 600.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = crate::hierarchy::draw_hierarchy_panel(
                            ui,
                            &mut state,
                            &mut hier_state,
                        );
                    });
                },
            );
            step_out.textures_delta.clear();
        }

        assert_eq!(
            state.selected_entity,
            Some(child_id),
            "clicking child row in Hierarchy must select the child entity"
        );
    }

    #[test]
    fn bone_pose_edit_pauses_animator_and_deforms_mesh() {
        let mut state = EngineState::new(false);
        let marco_id = state.active_character;
        let cap_id = state.scene.find_by_name("Marco_Cap").expect("Marco_Cap");
        let dyn_mesh_id = state
            .scene
            .get(cap_id)
            .and_then(|n| n.mesh_renderer)
            .and_then(|mr| mr.dynamic_mesh)
            .expect("Marco_Cap dynamic mesh");
        let before_verts: Vec<[f32; 3]> = state
            .scene
            .get_mesh(dyn_mesh_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position)
            .collect();

        // Ensure animator starts playing
        if let Some(a) = state.scene.get_mut(marco_id).and_then(|n| n.animator.as_mut()) {
            a.playing = true;
            a.time = 0.25;
        }
        let pose = engine_core::Transform::from_position(glam::Vec3::new(0.45, 0.35, 0.0));
        assert!(crate::anim_editor::apply_bone_pose_edit(
            &mut state, marco_id, 2, pose
        ));

        let playing = state
            .scene
            .get(marco_id)
            .and_then(|n| n.animator.as_ref())
            .map(|a| a.playing)
            .unwrap();
        assert!(!playing, "editing a bone pose must auto-pause playback");

        let after_verts: Vec<[f32; 3]> = state
            .scene
            .get_mesh(dyn_mesh_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position)
            .collect();
        let max_disp = before_verts
            .iter()
            .zip(&after_verts)
            .map(|(a, b)| glam::Vec3::from(*a).distance(glam::Vec3::from(*b)))
            .fold(0.0_f32, f32::max);
        assert!(
            max_disp > 0.05,
            "moving head/joint bone must deform skinned vertices (max_disp={max_disp})"
        );
    }

    #[test]
    fn character_movement_is_strictly_script_driven() {
        let mut state = EngineState::new(false);
        let marco_id = state.active_character;
        state.enter_play_mode();
        assert!(state.play_mode);

        // 1. With Marco's Rhai script enabled, pressing W moves Marco forward and sets HUD.
        let p0 = state.scene.world_position(marco_id);
        state.input.begin_frame();
        state.input.on_key(engine_core::KeyCode::W, true);
        for _ in 0..12 {
            state.step_simulation(1.0 / 60.0);
        }
        let p1 = state.scene.world_position(marco_id);
        assert!(
            state
                .console
                .entries()
                .iter()
                .all(|e| e.level != scripting::LogLevel::Error),
            "World 1-1 scripts must run with zero errors: {:?}",
            state.console.entries()
        );
        assert!(
            (p1 - p0).length() > 0.25,
            "Marco should move when driven by marco_platformer.rhai: p0={p0:?}, p1={p1:?}, hud={:?}",
            state.script_hud_line1
        );
        assert!(
            state.script_hud_line1.as_deref().is_some_and(|s| s.contains("Marco")),
            "Marco HUD should be set by script: {:?}",
            state.script_hud_line1
        );

        // 2. Disable Marco's ScriptComp -> pressing W must NOT move Marco.
        state.input.on_key(engine_core::KeyCode::W, false);
        state.exit_play_mode();
        state
            .scene
            .get_mut(marco_id)
            .and_then(|n| n.script.as_mut())
            .unwrap()
            .enabled = false;
        state.enter_play_mode();

        let p_before_disabled = state.scene.world_position(marco_id);
        state.input.begin_frame();
        state.input.on_key(engine_core::KeyCode::W, true);
        for _ in 0..12 {
            state.step_simulation(1.0 / 60.0);
        }
        let p_after_disabled = state.scene.world_position(marco_id);
        assert!(
            glam::Vec2::new(p_after_disabled.x - p_before_disabled.x, p_after_disabled.z - p_before_disabled.z)
                .length()
                < 1e-4,
            "disabling Marco's script must stop all WASD movement: before={p_before_disabled:?}, after={p_after_disabled:?}"
        );

        // 3. Also verify every .rhai file in examples/ColinaDoSino/assets/scripts/ compiles without syntax error.
        let scripts_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("examples/ColinaDoSino/assets/scripts");
        let rt = scripting::ScriptRuntime::new();
        for entry in std::fs::read_dir(&scripts_dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("rhai") {
                let src = std::fs::read_to_string(&p).unwrap();
                rt.check_syntax(&src)
                    .unwrap_or_else(|e| panic!("syntax error in {}: {e}", p.display()));
            }
        }
    }

    #[test]
    fn fur_system_generates_deforms_with_gravity_length_and_animation() {
        let mut state = EngineState::new(false);
        let sphere_id = state.spawn_primitive(crate::engine_state::SpawnPrimitiveKind::Sphere);

        state
            .scene
            .get_mut(sphere_id)
            .unwrap()
            .fur = Some(scene::FurComp {
            strand_count: 120,
            length: 0.15,
            thickness: 0.02,
            segments: 4,
            gravity_enabled: false,
            gravity_strength: 0.0,
            animation_enabled: false,
            ..Default::default()
        });
        state.step_simulation(1.0 / 60.0);

        let fur_child = state
            .scene
            .get(sphere_id)
            .unwrap()
            .fur
            .as_ref()
            .unwrap()
            .fur_child_entity
            .expect("fur child node must be created");
        let fur_mesh_id = state
            .scene
            .get(fur_child)
            .unwrap()
            .mesh_renderer
            .unwrap()
            .mesh_id;
        assert!(!state.scene.get_mesh(fur_mesh_id).unwrap().vertices.is_empty());

        let max_y_short = state
            .scene
            .get_mesh(fur_mesh_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::NEG_INFINITY, f32::max);

        // Increase strand length -> tips extend farther outward
        state
            .scene
            .get_mut(sphere_id)
            .unwrap()
            .fur
            .as_mut()
            .unwrap()
            .length = 0.65;
        state.step_simulation(1.0 / 60.0);
        let max_y_long = state
            .scene
            .get_mesh(fur_mesh_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_y_long > max_y_short + 0.25,
            "increasing fur length must extend strand geometry: short={max_y_short}, long={max_y_long}"
        );

        // Enable strong gravity -> mean Y shifts downward (-Y)
        let mean_y_no_grav: f32 = state
            .scene
            .get_mesh(fur_mesh_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position[1])
            .sum::<f32>()
            / state.scene.get_mesh(fur_mesh_id).unwrap().vertices.len() as f32;
        {
            let f = state.scene.get_mut(sphere_id).unwrap().fur.as_mut().unwrap();
            f.gravity_enabled = true;
            f.gravity_strength = 2.2;
        }
        state.step_simulation(1.0 / 60.0);
        let mean_y_with_grav: f32 = state
            .scene
            .get_mesh(fur_mesh_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position[1])
            .sum::<f32>()
            / state.scene.get_mesh(fur_mesh_id).unwrap().vertices.len() as f32;
        assert!(
            mean_y_with_grav < mean_y_no_grav - 0.04,
            "enabling gravity must droop fur strands downward: before={mean_y_no_grav}, after={mean_y_with_grav}"
        );

        // Enable animation and step time -> vertices sway
        {
            let f = state.scene.get_mut(sphere_id).unwrap().fur.as_mut().unwrap();
            f.animation_enabled = true;
            f.wind_strength = 1.4;
            f.wind_speed = 4.0;
        }
        state.step_simulation(1.0 / 60.0);
        let snapshot_v: Vec<[f32; 3]> = state
            .scene
            .get_mesh(fur_mesh_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position)
            .collect();
        for _ in 0..10 {
            state.step_simulation(0.04);
        }
        let moved_dist: f32 = snapshot_v
            .iter()
            .zip(&state.scene.get_mesh(fur_mesh_id).unwrap().vertices)
            .map(|(a, b)| glam::Vec3::from(*a).distance(glam::Vec3::from(b.position)))
            .fold(0.0, f32::max);
        assert!(
            moved_dist > 0.02,
            "fur animation must displace vertices over time (moved={moved_dist})"
        );
    }

    #[test]
    fn disney_material_presets_include_transparents_and_apply_uniquely() {
        let transparents: Vec<_> = engine_core::DisneyMaterial::preset_catalog()
            .iter()
            .filter(|e| e.category == engine_core::MaterialPresetCategory::Transparent)
            .collect();
        assert!(
            transparents.len() >= 5,
            "expected several transparent Disney PBR presets"
        );
        let glass = engine_core::DisneyMaterial::preset_by_name("Vidro Claro").unwrap();
        assert!(glass.transmission > 0.9);

        let mut scene = scene::SceneGraph::new();
        let m = scene.add_mesh(scene::create_cube(1.0));
        let default_m = scene.add_material(engine_core::DisneyMaterial::default());
        let e1 = scene.create_node("Obj1", None);
        let e2 = scene.create_node("Obj2", None);
        for eid in [e1, e2] {
            scene.get_mut(eid).unwrap().mesh_renderer = Some(scene::MeshRendererComp {
                mesh_id: m,
                material_id: default_m,
                ..Default::default()
            });
        }

        let m1 = crate::material_editor::apply_preset_to_entity_unique(&mut scene, e1, &glass)
            .unwrap();
        let m2 = crate::material_editor::apply_preset_to_entity_unique(&mut scene, e2, &glass)
            .unwrap();
        assert_ne!(m1, m2, "each object must get its own unique material copy");

        scene.get_material_mut(m1).unwrap().base_color = [1.0, 0.2, 0.2];
        scene.get_material_mut(m1).unwrap().roughness = 0.65;

        assert_ne!(
            scene.get_material(m2).unwrap().base_color,
            [1.0, 0.2, 0.2],
            "tweaking Obj1 material must not mutate Obj2"
        );
        assert!(scene.get_material(m2).unwrap().roughness < 0.1);
    }

    #[test]
    fn render_options_window_does_not_grow_and_editor_stays_raster() {
        let mut state = EngineState::new(false);
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::Raster);
        assert_eq!(state.render_config.play_window_width, 888);
        assert_eq!(state.render_config.play_window_height, 500);

        let mut ui_state = crate::ui::StudioUiState {
            inspector_tab: crate::ui::InspectorTab::RenderPathTracer,
            ..Default::default()
        };
        let ctx = egui::Context::default();
        configure_studio_theme(&ctx);

        let mut r3 = None;
        let mut r15 = None;
        for frame in 0..16 {
            let mut ui_out = crate::ui::UiFrameOutput::default();
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::Vec2::new(1440.0, 900.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    ui_out = crate::ui::draw_studio_ui(
                        ui,
                        &mut state,
                        &mut ui_state,
                        egui::TextureId::Managed(0),
                        [1280, 720],
                        renderer::RendererStats::default(),
                        "Test GPU",
                    );
                },
            );
            out.textures_delta.clear();

            assert!(
                ctx.memory(|m| m.area_rect(egui::Id::unique("studio_win_render_options")))
                    .is_none(),
                "render options must be integrated inside the Inspector panel, not a floating window"
            );
            let sz = ui_out.viewport_rect.size();
            if frame == 3 {
                r3 = Some(sz);
            } else if frame == 15 {
                r15 = Some(sz);
            }
        }
        let s3 = r3.unwrap();
        let s15 = r15.unwrap();
        assert!(s3.x > 400.0 && s3.y > 200.0, "unexpected viewport rect size: {s3:?}");
        assert!((s15.x - s3.x).abs() <= 1.0 && (s15.y - s3.y).abs() <= 1.0);

        // Editor step keeps Raster; Play Mode forces PathTracer; Exit restores Raster
        state.step_simulation(1.0 / 60.0);
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::Raster);
        state.enter_play_mode();
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::PathTracer);
        state.exit_play_mode();
        assert_eq!(state.render_config.viewport_mode, ViewportRenderMode::Raster);
    }

    #[test]
    fn fbx_import_auto_plays_and_deforms_mesh_in_engine() {
        let mut state = EngineState::new(false);
        let fbx_path = std::env::temp_dir().join(format!(
            "pathgame_editor_fbx_test_{}.fbx",
            std::process::id()
        ));
        gltf_loader::write_procedural_animated_fbx(&fbx_path).expect("write test fbx");

        let root_id = state.import_model_file(&fbx_path).expect("import fbx into engine");
        let _ = std::fs::remove_file(&fbx_path);

        let child_id = state.scene.get(root_id).unwrap().children[0];
        let dyn_id = state
            .scene
            .get(child_id)
            .unwrap()
            .mesh_renderer
            .unwrap()
            .dynamic_mesh
            .expect("imported animated FBX must have dynamic_mesh");
        let verts_t0: Vec<[f32; 3]> = state
            .scene
            .get_mesh(dyn_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position)
            .collect();

        for _ in 0..30 {
            state.step_simulation(1.0 / 30.0);
        }

        let verts_t1: Vec<[f32; 3]> = state
            .scene
            .get_mesh(dyn_id)
            .unwrap()
            .vertices
            .iter()
            .map(|v| v.position)
            .collect();
        let disp: f32 = verts_t0
            .iter()
            .zip(&verts_t1)
            .map(|(a, b)| glam::Vec3::from(*a).distance(glam::Vec3::from(*b)))
            .fold(0.0, f32::max);
        assert!(
            disp > 0.1,
            "animated FBX must play and deform automatically in Editor (disp={disp})"
        );
    }

    #[test]
    fn editor_starts_blank_and_can_open_example_project() {
        crate::asset_manager::set_active_project_dir(None);
        let mut state = EngineState::new_empty(false);
        assert!(state.scene.nodes().is_empty());
        assert!(state.project_dir.is_none());
        assert_eq!(state.scene_preset, crate::engine_state::ScenePreset::Empty);
        assert_eq!(state.window_title(), "PathGame Studio — Sem Projeto");

        let mut ui_state = crate::ui::StudioUiState::default();
        assert!(ui_state.asset_manager.disk_assets.is_empty());

        let ctx = egui::Context::default();
        configure_studio_theme(&ctx);
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1440.0, 900.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw_input, |ui| {
            let _ = crate::ui::draw_studio_ui(
                ui,
                &mut state,
                &mut ui_state,
                egui::TextureId::Managed(0),
                [640, 360],
                renderer::RendererStats::default(),
                "Test GPU",
            );
        });
        out.textures_delta.clear();

        let example_dir = crate::asset_manager::default_example_project_dir()
            .expect("examples/ColinaDoSino must exist in repository");
        let msg = state
            .open_project_dir(&example_dir)
            .expect("open example project should succeed");
        assert!(msg.contains("Colina"));
        assert!(state.project_dir.is_some());
        assert!(state.scene.nodes().len() > 10);

        ui_state.asset_manager.refresh_disk_assets();
        assert!(
            ui_state
                .asset_manager
                .disk_assets
                .iter()
                .any(|a| a.kind == crate::asset_manager::DiskAssetKind::Script),
            "example project must expose .rhai scripts in AssetManager"
        );
        assert!(
            ui_state
                .asset_manager
                .disk_assets
                .iter()
                .any(|a| a.kind == crate::asset_manager::DiskAssetKind::Model),
            "example project must expose .glb models in AssetManager"
        );

        state.close_project();
        assert!(state.scene.nodes().is_empty());
        assert!(state.project_dir.is_none());
    }

    #[test]
    fn save_project_persists_scene_render_config_and_reloads() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "pathgame_save_project_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let mut state = EngineState::new_empty(false);
        state.create_new_project(&tmp_dir).expect("create project");
        let cube_id = state.spawn_primitive(crate::engine_state::SpawnPrimitiveKind::Cube);
        if let Some(n) = state.scene.get_mut(cube_id) {
            n.name = "Cubo_Persistido".to_string();
            n.local_transform.position = glam::Vec3::new(3.5, 2.25, -4.0);
        }
        state.scene.propagate_transforms();
        state.render_config.max_bounces = 7;
        state.render_config.play_window_width = 1280;
        state.render_config.play_window_height = 720;
        state.editor_camera.position = glam::Vec3::new(9.0, 5.5, 11.0);

        let saved_scene = state.save_project().expect("save project");
        assert!(saved_scene.is_file());
        assert!(tmp_dir.join("project.json").is_file());

        let mut reopened = EngineState::new_empty(false);
        reopened
            .open_project_dir(&tmp_dir)
            .expect("reopen saved project");
        let found = reopened
            .scene
            .find_by_name("Cubo_Persistido")
            .expect("saved cube must reload from default_scene");
        let pos = reopened.scene.get(found).unwrap().local_transform.position;
        assert!((pos - glam::Vec3::new(3.5, 2.25, -4.0)).length() < 1e-4);
        assert_eq!(reopened.render_config.max_bounces, 7);
        assert_eq!(reopened.render_config.play_window_width, 1280);
        assert_eq!(reopened.render_config.play_window_height, 720);
        assert_eq!(
            reopened.render_config.viewport_mode,
            ViewportRenderMode::Raster
        );
        assert!((reopened.editor_camera.position - glam::Vec3::new(9.0, 5.5, 11.0)).length() < 1e-4);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn viewport_picking_selects_non_physics_meshes_lights_and_cameras() {
        let mut state = EngineState::new_empty(false);

        // Mesh WITHOUT PhysicsComp
        let mesh_id = state.scene.add_mesh(scene::create_cube(1.0));
        let mat_id = state.scene.add_material(engine_core::DisneyMaterial::default());
        let bare_cube = state.scene.create_node("Cubo_Sem_Fisica", None);
        if let Some(n) = state.scene.get_mut(bare_cube) {
            n.local_transform = engine_core::Transform::from_position(glam::Vec3::new(0.0, 1.0, 0.0));
            n.mesh_renderer = Some(scene::MeshRendererComp {
                mesh_id,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }

        // Light helper node
        let light_id = state.scene.create_node("Luz_Teste", None);
        if let Some(n) = state.scene.get_mut(light_id) {
            n.local_transform = engine_core::Transform::from_position(glam::Vec3::new(5.0, 2.0, 0.0));
            n.light = Some(engine_core::LightData::default());
        }

        // Camera helper node
        let cam_id = state.scene.create_node("Cam_Teste", None);
        if let Some(n) = state.scene.get_mut(cam_id) {
            n.local_transform = engine_core::Transform::from_position(glam::Vec3::new(-5.0, 2.0, 0.0));
            n.camera = Some(scene::CameraComp::default());
        }

        state.scene.propagate_transforms();
        state.physics.sync_from_scene(&state.scene);

        let r_mesh = engine_core::Ray::new(glam::Vec3::new(0.0, 1.0, 5.0), glam::Vec3::NEG_Z);
        assert_eq!(
            state.pick_entity_from_ray(r_mesh, 100.0).map(|h| h.0),
            Some(bare_cube)
        );
        let r_light = engine_core::Ray::new(glam::Vec3::new(5.0, 2.0, 5.0), glam::Vec3::NEG_Z);
        assert_eq!(
            state.pick_entity_from_ray(r_light, 100.0).map(|h| h.0),
            Some(light_id)
        );
        let r_cam = engine_core::Ray::new(glam::Vec3::new(-5.0, 2.0, 5.0), glam::Vec3::NEG_Z);
        assert_eq!(
            state.pick_entity_from_ray(r_cam, 100.0).map(|h| h.0),
            Some(cam_id)
        );
    }

    #[test]
    fn camera_is_script_driven_scene_object_and_culls_obstructing_objects() {
        let mut state = EngineState::new(false);
        let cam_id = state
            .main_camera_entity()
            .expect("World 1-1 must include a Camera_Principal object");
        assert!(state.scene.get(cam_id).unwrap().script.is_some());

        let marco_pos = state.scene.world_position(state.active_character);
        // Place a tall blocker directly between the camera (behind +Z) and Marco.
        let wall_mesh = state
            .scene
            .add_mesh(scene::create_box(glam::Vec3::new(1.5, 2.0, 0.2)));
        let wall_mat = state.scene.add_material(engine_core::DisneyMaterial::default());
        let wall_id = state.scene.create_node("Parede_Obstrutora", None);
        if let Some(n) = state.scene.get_mut(wall_id) {
            n.local_transform =
                engine_core::Transform::from_position(marco_pos + glam::Vec3::new(0.2, 1.5, 2.2));
            n.mesh_renderer = Some(scene::MeshRendererComp {
                mesh_id: wall_mesh,
                material_id: wall_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
        state.scene.propagate_transforms();

        state.enter_play_mode();
        let cam_pos_0 = state.scene.world_position(cam_id);
        state.input.begin_frame();
        state.input.on_mouse_button(engine_core::MouseButton::Right, true);
        state.input.on_mouse_delta(120.0, -25.0);
        for _ in 0..8 {
            state.step_simulation(1.0 / 60.0);
        }
        let cam_pos_1 = state.scene.world_position(cam_id);
        assert!(
            state
                .console
                .entries()
                .iter()
                .all(|e| e.level != scripting::LogLevel::Error),
            "camera script must run with zero errors: {:?}",
            state.console.entries()
        );
        assert!(
            (cam_pos_1 - cam_pos_0).length() > 0.1,
            "script-driven camera should orbit when RMB+mouse delta is applied"
        );

        // Now step back with neutral yaw so the wall sits squarely in the sightline again.
        state.exit_play_mode();
        state.input.on_mouse_button(engine_core::MouseButton::Right, false);
        state.enter_play_mode();
        assert!(
            state.camera_culled_entities.contains(&wall_id),
            "obstructing wall between camera and character must be culled: {:?}",
            state.camera_culled_entities
        );
        assert!(
            !state.camera_culled_entities.contains(&state.active_character),
            "active character must never be culled"
        );
        state.exit_play_mode();
        assert!(state.camera_culled_entities.is_empty());
    }

    #[test]
    fn deadspace_station_builds_valid_scene_and_opens_as_example_project() {
        let mut console = ConsoleLog::new();
        let info = crate::deadspace::build_deadspace_scene(&mut console);
        assert!(info.scene.nodes().len() > 25);
        assert!(info.scene.get(info.aegis_id).is_some());
        assert!(info.scene.get(info.camera_id).is_some());
        assert!(info.scene.get(info.reactor_core_id).is_some());
        assert!(
            info.scene.find_by_name("Capacete_Danificado_Hero").is_some(),
            "Khronos DamagedHelmet.glb must be imported into USG Acheron"
        );
        for mesh in &info.scene.meshes {
            assert!(mesh.aabb.is_valid(), "invalid AABB on mesh '{}'", mesh.name);
        }
    }
}
