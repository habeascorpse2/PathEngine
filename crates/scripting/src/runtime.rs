//! Rhai script compilation, hot-reload management, and per-frame execution runtime.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use engine_core::{EntityId, InputState};
use glam::{Mat4, Vec3};
use rhai::{AST, CallFnOptions, Dynamic, Engine, EvalAltResult, Map, Scope};
use scene::SceneGraph;

use crate::commands::{
    self, AppliedSideEffects, ScriptCommand, ScriptStepEffects,
};
use crate::console::ConsoleLog;
use crate::input_map;

/// Per-frame gameplay context passed from the engine loop to [`ScriptRuntime::tick_with_context`].
#[derive(Debug, Clone)]
pub struct ScriptFrameContext {
    pub active_character: Option<EntityId>,
    pub cam_fwd_xz: Vec3,
    pub cam_right_xz: Vec3,
    pub player_foot_pos: Option<Vec3>,
    pub player_vel_y: f32,
    pub player_grounded: bool,
}

impl Default for ScriptFrameContext {
    fn default() -> Self {
        Self {
            active_character: None,
            cam_fwd_xz: Vec3::NEG_Z,
            cam_right_xz: Vec3::X,
            player_foot_pos: None,
            player_vel_y: 0.0,
            player_grounded: true,
        }
    }
}

/// Compiled Rhai script state tracked per scene entity.
#[derive(Debug, Clone)]
pub struct CompiledScript {
    pub ast: AST,
    pub source_hash: u64,
    pub started: bool,
    pub scope: Scope<'static>,
    pub last_error: Option<String>,
    compile_failed: bool,
}

#[derive(Debug, Default)]
struct FrameBridge {
    current_entity: Option<EntityId>,
    active_character: Option<EntityId>,
    cam_fwd_xz: Vec3,
    cam_right_xz: Vec3,
    player_foot_pos: Option<Vec3>,
    player_vel_y: f32,
    player_grounded: bool,
    entities: Vec<(EntityId, String, Vec3, bool)>,
    globals_num: HashMap<String, f64>,
    globals_str: HashMap<String, String>,
    input: InputState,
    commands: Vec<ScriptCommand>,
}

impl FrameBridge {
    fn push_command(&mut self, make_cmd: impl FnOnce(EntityId) -> ScriptCommand) {
        if let Some(entity) = self.current_entity {
            self.commands.push(make_cmd(entity));
        }
    }

    fn current_entity_pos(&self) -> Option<Vec3> {
        let id = self.current_entity?;
        self.entities
            .iter()
            .find(|(eid, _, _, _)| *eid == id)
            .map(|(_, _, p, _)| *p)
    }
}

/// Manages Rhai script compilation, hot-reloading, and per-frame execution for scene entities.
pub struct ScriptRuntime {
    engine: Engine,
    scripts: HashMap<EntityId, CompiledScript>,
    bridge: Arc<Mutex<FrameBridge>>,
}

impl Default for ScriptRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptRuntime {
    /// Creates a new [`ScriptRuntime`] with all PathGame Rhai bindings registered.
    pub fn new() -> Self {
        let mut engine = Engine::new();
        engine.set_max_operations(100_000);
        engine.set_max_expr_depths(128, 128);

        let bridge = Arc::new(Mutex::new(FrameBridge::default()));
        register_api(&mut engine, &bridge);

        Self {
            engine,
            scripts: HashMap::new(),
            bridge,
        }
    }

    /// Returns a read-only view of compiled script entries by entity.
    pub fn scripts(&self) -> &HashMap<EntityId, CompiledScript> {
        &self.scripts
    }

    /// Validates Rhai script syntax without altering any active entity runtime state.
    pub fn check_syntax(&self, source: &str) -> Result<(), String> {
        self.engine
            .compile(source)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    /// Compiles (or hot-reloads) `source` for `entity`, resetting its `started` flag and `Scope`.
    ///
    /// Returns `true` on compile success, or `false` if compilation failed (logging the error once
    /// into `console` and storing `last_error`).
    pub fn reload_script(
        &mut self,
        entity: EntityId,
        name: &str,
        source: &str,
        console: &mut ConsoleLog,
    ) -> bool {
        let source_hash = hash_source(source);
        let label = if name.is_empty() { "Script" } else { name };

        match self.engine.compile(source) {
            Ok(ast) => {
                self.scripts.insert(
                    entity,
                    CompiledScript {
                        ast,
                        source_hash,
                        started: false,
                        scope: Scope::new(),
                        last_error: None,
                        compile_failed: false,
                    },
                );
                true
            }
            Err(err) => {
                let msg = format!("Compile error in '{label}': {err}");
                console.error(label, msg.clone());
                self.scripts.insert(
                    entity,
                    CompiledScript {
                        ast: AST::empty(),
                        source_hash,
                        started: false,
                        scope: Scope::new(),
                        last_error: Some(msg),
                        compile_failed: true,
                    },
                );
                false
            }
        }
    }

    /// Executes enabled scripts across `scene` for one frame using default frame context.
    pub fn tick(
        &mut self,
        scene: &SceneGraph,
        input: &InputState,
        time: f32,
        dt: f32,
        console: &mut ConsoleLog,
    ) -> Vec<ScriptCommand> {
        self.tick_with_context(
            scene,
            input,
            time,
            dt,
            &ScriptFrameContext::default(),
            console,
        )
    }

    /// Executes enabled scripts across `scene` for one frame with camera, player physics, and entity
    /// snapshot context, hot-reloading any changed sources.
    pub fn tick_with_context(
        &mut self,
        scene: &SceneGraph,
        input: &InputState,
        time: f32,
        dt: f32,
        frame_ctx: &ScriptFrameContext,
        console: &mut ConsoleLog,
    ) -> Vec<ScriptCommand> {
        self.tick_filtered(scene, input, time, dt, frame_ctx, console, |_| true)
    }

    /// Executes enabled scripts matching `filter` across `scene` for one frame while still
    /// populating the full entity snapshot for cross-entity queries.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_filtered(
        &mut self,
        scene: &SceneGraph,
        input: &InputState,
        time: f32,
        dt: f32,
        frame_ctx: &ScriptFrameContext,
        console: &mut ConsoleLog,
        filter: impl Fn(&scene::SceneNode) -> bool,
    ) -> Vec<ScriptCommand> {
        self.prune_removed_scripts(scene);

        let mut entity_ids: Vec<EntityId> = scene.nodes().keys().copied().collect();
        entity_ids.sort_unstable();

        let entity_snapshot: Vec<(EntityId, String, Vec3, bool)> = entity_ids
            .iter()
            .filter_map(|&id| {
                let n = scene.get(id)?;
                Some((
                    id,
                    n.name.clone(),
                    compute_world_position(scene, id),
                    scene.is_effectively_enabled(id),
                ))
            })
            .collect();

        let player_pos = frame_ctx
            .player_foot_pos
            .or_else(|| find_player_position(scene));
        let active_char = frame_ctx.active_character.or_else(|| {
            entity_ids.iter().copied().find(|&id| {
                scene.is_effectively_enabled(id)
                    && scene
                        .get(id)
                        .and_then(|n| n.character.as_ref())
                        .is_some_and(|c| c.active)
            })
        });

        {
            let mut bridge = self.bridge.lock().unwrap_or_else(|e| e.into_inner());
            bridge.input = input.clone();
            bridge.active_character = active_char;
            bridge.cam_fwd_xz = frame_ctx.cam_fwd_xz;
            bridge.cam_right_xz = frame_ctx.cam_right_xz;
            bridge.player_foot_pos = player_pos;
            bridge.player_vel_y = frame_ctx.player_vel_y;
            bridge.player_grounded = frame_ctx.player_grounded;
            bridge.entities = entity_snapshot;
            bridge.commands.clear();
            bridge.current_entity = None;
        }

        console.set_sim_time(Some(time as f64));

        for entity in entity_ids {
            if !scene.is_effectively_enabled(entity) {
                continue;
            }
            let Some(node) = scene.get(entity) else {
                continue;
            };
            let Some(script_comp) = node.script.as_ref() else {
                continue;
            };
            if !script_comp.enabled || !filter(node) {
                continue;
            }

            let source_hash = hash_source(&script_comp.source);
            let needs_reload = self
                .scripts
                .get(&entity)
                .is_none_or(|compiled| compiled.source_hash != source_hash);

            let label = if script_comp.name.is_empty() {
                node.name.as_str()
            } else {
                script_comp.name.as_str()
            };

            if needs_reload
                && !self.reload_script(entity, label, &script_comp.source, console)
            {
                continue;
            }

            let Some(entry) = self.scripts.get_mut(&entity) else {
                continue;
            };
            if entry.last_error.is_some() {
                continue;
            }

            let entity_pos = compute_world_position(scene, entity);
            let ctx = build_ctx_map(
                &node.name,
                entity,
                node.character.as_ref(),
                time,
                dt,
                entity_pos,
                player_pos,
                frame_ctx,
                active_char,
            );

            {
                let mut bridge = self.bridge.lock().unwrap_or_else(|e| e.into_inner());
                bridge.current_entity = Some(entity);
            }

            if !entry.started {
                if let Err(err) = self.engine.run_ast_with_scope(&mut entry.scope, &entry.ast) {
                    record_runtime_error(entry, label, "top-level", &err, console);
                    continue;
                }

                if let Err(err) = call_optional_ctx_fn(
                    &self.engine,
                    &mut entry.scope,
                    &entry.ast,
                    "on_start",
                    &ctx,
                ) {
                    record_runtime_error(entry, label, "on_start", &err, console);
                    continue;
                }
                entry.started = true;
            }

            if let Err(err) = call_optional_ctx_fn(
                &self.engine,
                &mut entry.scope,
                &entry.ast,
                "on_update",
                &ctx,
            ) {
                record_runtime_error(entry, label, "on_update", &err, console);
            }
        }

        console.set_sim_time(None);

        let mut bridge = self.bridge.lock().unwrap_or_else(|e| e.into_inner());
        bridge.current_entity = None;
        std::mem::take(&mut bridge.commands)
    }

    /// Invokes `on_collision(other_name, impact_speed)` on `entity` if compiled and defined.
    pub fn dispatch_collision(
        &mut self,
        entity: EntityId,
        other_name: &str,
        impact_speed: f32,
        console: &mut ConsoleLog,
    ) -> Vec<ScriptCommand> {
        let Some(entry) = self.scripts.get_mut(&entity) else {
            return Vec::new();
        };
        if entry.last_error.is_some() {
            return Vec::new();
        }

        {
            let mut bridge = self.bridge.lock().unwrap_or_else(|e| e.into_inner());
            bridge.commands.clear();
            bridge.current_entity = Some(entity);
        }

        let has_two_arg = has_fn(&entry.ast, "on_collision", 2);
        let has_one_arg = !has_two_arg && has_fn(&entry.ast, "on_collision", 1);

        if has_two_arg || has_one_arg {
            let options = CallFnOptions::new().eval_ast(false);
            let res: Result<Dynamic, Box<EvalAltResult>> = if has_two_arg {
                self.engine.call_fn_with_options(
                    options,
                    &mut entry.scope,
                    &entry.ast,
                    "on_collision",
                    (other_name.to_string(), impact_speed as f64),
                )
            } else {
                self.engine.call_fn_with_options(
                    options,
                    &mut entry.scope,
                    &entry.ast,
                    "on_collision",
                    (other_name.to_string(),),
                )
            };

            if let Err(err) = res {
                let source = format!("Entity({})", entity.0);
                record_runtime_error(entry, &source, "on_collision", &err, console);
            }
        }

        let mut bridge = self.bridge.lock().unwrap_or_else(|e| e.into_inner());
        bridge.current_entity = None;
        std::mem::take(&mut bridge.commands)
    }

    /// Applies `commands` to `scene` and `console`, returning pending physics impulses and audio
    /// play requests (legacy wrapper around [`Self::apply_scene_commands`]).
    pub fn apply_commands(
        commands: &[ScriptCommand],
        scene: &mut SceneGraph,
        console: &mut ConsoleLog,
    ) -> AppliedSideEffects {
        commands::apply_commands(commands, scene, console)
    }

    /// Applies `commands` to `scene` and `console`, returning full [`ScriptStepEffects`].
    pub fn apply_scene_commands(
        commands: &[ScriptCommand],
        scene: &mut SceneGraph,
        console: &mut ConsoleLog,
    ) -> ScriptStepEffects {
        commands::apply_scene_commands(commands, scene, console)
    }

    /// Clears persistent runtime globals (for deterministic Play Mode resets).
    pub fn clear_globals(&mut self) {
        let mut bridge = self.bridge.lock().unwrap_or_else(|e| e.into_inner());
        bridge.globals_num.clear();
        bridge.globals_str.clear();
    }

    /// Resets `started` and clears each compiled script's `Scope` and globals (e.g. when exiting Play mode).
    pub fn reset(&mut self) {
        for script in self.scripts.values_mut() {
            script.started = false;
            script.scope.clear();
            if !script.compile_failed {
                script.last_error = None;
            }
        }
        let mut bridge = self.bridge.lock().unwrap_or_else(|e| e.into_inner());
        bridge.current_entity = None;
        bridge.commands.clear();
        bridge.globals_num.clear();
        bridge.globals_str.clear();
    }

    fn prune_removed_scripts(&mut self, scene: &SceneGraph) {
        self.scripts.retain(|id, _| {
            scene
                .get(*id)
                .is_some_and(|node| node.script.is_some())
        });
    }
}

fn register_api(engine: &mut Engine, bridge: &Arc<Mutex<FrameBridge>>) {
    let b = Arc::clone(bridge);
    engine.register_fn("is_key_down", move |name: &str| -> bool {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        input_map::is_key_down(&guard.input, name)
    });

    let b = Arc::clone(bridge);
    engine.register_fn("is_key_just_pressed", move |name: &str| -> bool {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        input_map::is_key_just_pressed(&guard.input, name)
    });

    let b = Arc::clone(bridge);
    engine.register_fn("is_mouse_down", move |name: &str| -> bool {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        input_map::is_mouse_down(&guard.input, name)
    });

    let b = Arc::clone(bridge);
    engine.register_fn("is_mouse_just_pressed", move |name: &str| -> bool {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        input_map::is_mouse_just_pressed(&guard.input, name)
    });

    let b = Arc::clone(bridge);
    engine.register_fn(
        "translate",
        move |x: Dynamic, y: Dynamic, z: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let delta = Vec3::new(to_f32(x)?, to_f32(y)?, to_f32(z)?);
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::Translate { entity, delta });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_pos",
        move |x: Dynamic, y: Dynamic, z: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let pos = Vec3::new(to_f32(x)?, to_f32(y)?, to_f32(z)?);
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetPosition { entity, pos });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "rotate_y",
        move |radians: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let radians = to_f32(radians)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::RotateY { entity, radians });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_scale",
        move |x: Dynamic, y: Dynamic, z: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let scale = Vec3::new(to_f32(x)?, to_f32(y)?, to_f32(z)?);
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetScale { entity, scale });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_emission",
        move |r: Dynamic,
              g: Dynamic,
              b_col: Dynamic,
              strength: Dynamic|
              -> Result<(), Box<EvalAltResult>> {
            let color = [to_f32(r)?, to_f32(g)?, to_f32(b_col)?];
            let strength = to_f32(strength)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetEmission {
                    entity,
                    color,
                    strength,
                });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_color",
        move |r: Dynamic, g: Dynamic, b_col: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let color = [to_f32(r)?, to_f32(g)?, to_f32(b_col)?];
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetBaseColor { entity, color });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_roughness",
        move |roughness: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let roughness = to_f32(roughness)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetRoughness { entity, roughness });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_metallic",
        move |metallic: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let metallic = to_f32(metallic)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetMetallic { entity, metallic });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "apply_impulse",
        move |x: Dynamic, y: Dynamic, z: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let impulse = Vec3::new(to_f32(x)?, to_f32(y)?, to_f32(z)?);
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::ApplyImpulse { entity, impulse });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "play_sound",
        move |clip: &str, volume: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let volume = to_f32(volume)?;
            let clip = clip.to_string();
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::PlaySound {
                    entity,
                    clip,
                    volume,
                    spatial: true,
                });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn("log", move |msg: Dynamic| {
        let message = msg.to_string();
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(ScriptCommand::Log {
                level: "info".to_string(),
                message,
            });
    });

    let b = Arc::clone(bridge);
    engine.register_fn("log_warn", move |msg: Dynamic| {
        let message = msg.to_string();
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(ScriptCommand::Log {
                level: "warn".to_string(),
                message,
            });
    });

    let b = Arc::clone(bridge);
    engine.register_fn("log_error", move |msg: Dynamic| {
        let message = msg.to_string();
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(ScriptCommand::Log {
                level: "error".to_string(),
                message,
            });
    });

    engine.register_fn(
        "clamp",
        |v: Dynamic, lo: Dynamic, hi: Dynamic| -> Result<f64, Box<EvalAltResult>> {
            let v = to_f64(v)?;
            let lo = to_f64(lo)?;
            let hi = to_f64(hi)?;
            Ok(v.clamp(lo.min(hi), lo.max(hi)))
        },
    );

    engine.register_fn(
        "lerp",
        |a: Dynamic, b: Dynamic, t: Dynamic| -> Result<f64, Box<EvalAltResult>> {
            let a = to_f64(a)?;
            let b = to_f64(b)?;
            let t = to_f64(t)?;
            Ok(a + (b - a) * t)
        },
    );

    engine.register_fn(
        "min",
        |a: Dynamic, b: Dynamic| -> Result<f64, Box<EvalAltResult>> {
            Ok(to_f64(a)?.min(to_f64(b)?))
        },
    );

    engine.register_fn(
        "max",
        |a: Dynamic, b: Dynamic| -> Result<f64, Box<EvalAltResult>> {
            Ok(to_f64(a)?.max(to_f64(b)?))
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn("mouse_delta_x", move || -> f64 {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .input
            .mouse_delta()
            .x as f64
    });

    let b = Arc::clone(bridge);
    engine.register_fn("mouse_delta_y", move || -> f64 {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .input
            .mouse_delta()
            .y as f64
    });

    let b = Arc::clone(bridge);
    engine.register_fn("scroll_delta", move || -> f64 {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .input
            .scroll_delta() as f64
    });

    let b = Arc::clone(bridge);
    engine.register_fn("is_cursor_locked", move || -> bool {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .input
            .is_cursor_locked()
    });

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_look_at",
        move |x: Dynamic, y: Dynamic, z: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let target = Vec3::new(to_f32(x)?, to_f32(y)?, to_f32(z)?);
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetLookAt { entity, target });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_camera_fov",
        move |deg: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let fov_deg = to_f32(deg)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetCameraFov { entity, fov_deg });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn("is_active_character", move || -> bool {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        guard.current_entity.is_some() && guard.current_entity == guard.active_character
    });

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_rotation_y",
        move |radians: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let radians = to_f32(radians)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetRotationY { entity, radians });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn("set_enabled", move |enabled: bool| {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_command(|entity| ScriptCommand::SetEnabled { entity, enabled });
    });

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_child_color",
        move |prefix: &str, r: Dynamic, g: Dynamic, b_col: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let child_prefix = prefix.to_string();
            let color = [to_f32(r)?, to_f32(g)?, to_f32(b_col)?];
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetChildColor {
                    entity,
                    child_prefix,
                    color,
                    roughness: None,
                });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_child_pbr",
        move |prefix: &str,
              r: Dynamic,
              g: Dynamic,
              b_col: Dynamic,
              rough: Dynamic|
              -> Result<(), Box<EvalAltResult>> {
            let child_prefix = prefix.to_string();
            let color = [to_f32(r)?, to_f32(g)?, to_f32(b_col)?];
            let roughness = Some(to_f32(rough)?);
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetChildColor {
                    entity,
                    child_prefix,
                    color,
                    roughness,
                });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_child_emission",
        move |prefix: &str,
              r: Dynamic,
              g: Dynamic,
              b_col: Dynamic,
              strength: Dynamic|
              -> Result<(), Box<EvalAltResult>> {
            let child_prefix = prefix.to_string();
            let color = [to_f32(r)?, to_f32(g)?, to_f32(b_col)?];
            let strength = to_f32(strength)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::SetChildEmission {
                    entity,
                    child_prefix,
                    color,
                    strength,
                });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "move_character",
        move |vx: Dynamic, vz: Dynamic, jump: bool, face_move: bool| -> Result<(), Box<EvalAltResult>> {
            let vel_xz = Vec3::new(to_f32(vx)?, 0.0, to_f32(vz)?);
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|entity| ScriptCommand::MoveCharacter {
                    entity,
                    vel_xz,
                    jump,
                    face_move,
                });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_player_vy",
        move |vy: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let vy = to_f32(vy)?;
            let mut guard = b.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(target) = guard.active_character.or(guard.current_entity) {
                guard
                    .commands
                    .push(ScriptCommand::SetCharacterVerticalVel { entity: target, vy });
            }
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "teleport_player",
        move |x: Dynamic, y: Dynamic, z: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let pos = Vec3::new(to_f32(x)?, to_f32(y)?, to_f32(z)?);
            let mut guard = b.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(target) = guard.active_character.or(guard.current_entity) {
                guard
                    .commands
                    .push(ScriptCommand::TeleportCharacter { entity: target, pos });
            }
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "spawn_object",
        move |kind: &str,
              x: Dynamic,
              y: Dynamic,
              z: Dynamic,
              vx: Dynamic,
              vy: Dynamic,
              vz: Dynamic,
              r: Dynamic,
              g: Dynamic,
              b_col: Dynamic,
              radius: Dynamic,
              ttl: Dynamic|
              -> Result<(), Box<EvalAltResult>> {
            let kind = kind.to_string();
            let pos = Vec3::new(to_f32(x)?, to_f32(y)?, to_f32(z)?);
            let vel = Vec3::new(to_f32(vx)?, to_f32(vy)?, to_f32(vz)?);
            let color = [to_f32(r)?, to_f32(g)?, to_f32(b_col)?];
            let radius = to_f32(radius)?;
            let ttl = to_f32(ttl)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_command(|spawner| ScriptCommand::SpawnObject {
                    spawner,
                    kind,
                    pos,
                    vel,
                    color,
                    radius,
                    ttl,
                });
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn("set_hud", move |line1: &str, line2: &str| {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(ScriptCommand::SetHudText {
                line1: line1.to_string(),
                line2: line2.to_string(),
            });
    });

    let b = Arc::clone(bridge);
    engine.register_fn("set_banner", move |title: &str, subtitle: &str| {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(ScriptCommand::SetBanner {
                title: title.to_string(),
                subtitle: subtitle.to_string(),
            });
    });

    let b = Arc::clone(bridge);
    engine.register_fn("clear_banner", move || {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(ScriptCommand::ClearBanner);
    });

    let b = Arc::clone(bridge);
    engine.register_fn("reload_scene", move || {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .commands
            .push(ScriptCommand::ReloadScene);
    });

    let b = Arc::clone(bridge);
    engine.register_fn("get_global", move |key: &str| -> f64 {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .globals_num
            .get(key)
            .copied()
            .unwrap_or(0.0)
    });

    let b = Arc::clone(bridge);
    engine.register_fn(
        "set_global",
        move |key: &str, val: Dynamic| -> Result<(), Box<EvalAltResult>> {
            let v = to_f64(val)?;
            b.lock()
                .unwrap_or_else(|e| e.into_inner())
                .globals_num
                .insert(key.to_string(), v);
            Ok(())
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn(
        "add_global",
        move |key: &str, delta: Dynamic| -> Result<f64, Box<EvalAltResult>> {
            let d = to_f64(delta)?;
            let mut guard = b.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.globals_num.entry(key.to_string()).or_insert(0.0);
            *entry += d;
            Ok(*entry)
        },
    );

    let b = Arc::clone(bridge);
    engine.register_fn("get_global_str", move |key: &str| -> String {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .globals_str
            .get(key)
            .cloned()
            .unwrap_or_default()
    });

    let b = Arc::clone(bridge);
    engine.register_fn("set_global_str", move |key: &str, val: &str| {
        b.lock()
            .unwrap_or_else(|e| e.into_inner())
            .globals_str
            .insert(key.to_string(), val.to_string());
    });

    let b = Arc::clone(bridge);
    engine.register_fn("distance_to_prefix", move |prefix: &str| -> f64 {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        let Some(my_pos) = guard.current_entity_pos() else {
            return 9999.0;
        };
        let mut best = f32::INFINITY;
        for (eid, name, pos, enabled) in &guard.entities {
            if !*enabled || Some(*eid) == guard.current_entity {
                continue;
            }
            if name.starts_with(prefix) {
                let d = my_pos.distance(*pos);
                if d < best {
                    best = d;
                }
            }
        }
        if best.is_finite() {
            best as f64
        } else {
            9999.0
        }
    });

    let b = Arc::clone(bridge);
    engine.register_fn("get_entity_x", move |name: &str| -> f64 {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entities
            .iter()
            .find(|(_, n, _, _)| n == name)
            .map(|(_, _, p, _)| p.x as f64)
            .unwrap_or(0.0)
    });

    let b = Arc::clone(bridge);
    engine.register_fn("get_entity_y", move |name: &str| -> f64 {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entities
            .iter()
            .find(|(_, n, _, _)| n == name)
            .map(|(_, _, p, _)| p.y as f64)
            .unwrap_or(0.0)
    });

    let b = Arc::clone(bridge);
    engine.register_fn("get_entity_z", move |name: &str| -> f64 {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entities
            .iter()
            .find(|(_, n, _, _)| n == name)
            .map(|(_, _, p, _)| p.z as f64)
            .unwrap_or(0.0)
    });

    let b = Arc::clone(bridge);
    engine.register_fn("is_entity_enabled", move |name: &str| -> bool {
        let guard = b.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entities
            .iter()
            .find(|(_, n, _, _)| n == name)
            .is_some_and(|(_, _, _, en)| *en)
    });
}

fn to_f64(val: Dynamic) -> Result<f64, Box<EvalAltResult>> {
    if let Ok(f) = val.as_float() {
        Ok(f)
    } else if let Ok(i) = val.as_int() {
        Ok(i as f64)
    } else {
        Err(format!("Expected number, got {}", val.type_name()).into())
    }
}

#[inline]
fn to_f32(val: Dynamic) -> Result<f32, Box<EvalAltResult>> {
    to_f64(val).map(|v| v as f32)
}

fn has_fn(ast: &AST, name: &str, arity: usize) -> bool {
    ast.iter_functions()
        .any(|f| f.name == name && f.params.len() == arity)
}

fn call_optional_ctx_fn(
    engine: &Engine,
    scope: &mut Scope<'static>,
    ast: &AST,
    fn_name: &str,
    ctx: &Map,
) -> Result<(), Box<EvalAltResult>> {
    let options = CallFnOptions::new().eval_ast(false);
    if has_fn(ast, fn_name, 1) {
        let _ = engine.call_fn_with_options::<Dynamic>(
            options,
            scope,
            ast,
            fn_name,
            (ctx.clone(),),
        )?;
    } else if has_fn(ast, fn_name, 0) {
        let _ = engine.call_fn_with_options::<Dynamic>(options, scope, ast, fn_name, ())?;
    }
    Ok(())
}

fn record_runtime_error(
    entry: &mut CompiledScript,
    label: &str,
    phase: &str,
    err: &EvalAltResult,
    console: &mut ConsoleLog,
) {
    let msg = format!("Runtime error in '{label}' ({phase}): {err}");
    if entry.last_error.as_deref() != Some(msg.as_str()) {
        console.error(label, msg.clone());
        entry.last_error = Some(msg);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ctx_map(
    entity_name: &str,
    entity_id: EntityId,
    character: Option<&scene::CharacterComp>,
    time: f32,
    dt: f32,
    pos: Vec3,
    player_pos: Option<Vec3>,
    frame_ctx: &ScriptFrameContext,
    active_char: Option<EntityId>,
) -> Map {
    let p_pos = player_pos.unwrap_or(Vec3::ZERO);
    let distance_to_player = match player_pos {
        Some(p) => pos.distance(p) as f64,
        None => f64::INFINITY,
    };

    let mut ctx = Map::new();
    ctx.insert("entity_name".into(), entity_name.into());
    ctx.insert("time".into(), (time as f64).into());
    ctx.insert("dt".into(), (dt as f64).into());
    ctx.insert("pos_x".into(), (pos.x as f64).into());
    ctx.insert("pos_y".into(), (pos.y as f64).into());
    ctx.insert("pos_z".into(), (pos.z as f64).into());
    ctx.insert("player_pos_x".into(), (p_pos.x as f64).into());
    ctx.insert("player_pos_y".into(), (p_pos.y as f64).into());
    ctx.insert("player_pos_z".into(), (p_pos.z as f64).into());
    ctx.insert("distance_to_player".into(), distance_to_player.into());
    ctx.insert("is_active_character".into(), (Some(entity_id) == active_char).into());
    ctx.insert("player_vy".into(), (frame_ctx.player_vel_y as f64).into());
    ctx.insert("player_grounded".into(), frame_ctx.player_grounded.into());
    ctx.insert("cam_fwd_x".into(), (frame_ctx.cam_fwd_xz.x as f64).into());
    ctx.insert("cam_fwd_z".into(), (frame_ctx.cam_fwd_xz.z as f64).into());
    ctx.insert("cam_right_x".into(), (frame_ctx.cam_right_xz.x as f64).into());
    ctx.insert("cam_right_z".into(), (frame_ctx.cam_right_xz.z as f64).into());
    let (move_spd, sprint_spd, jump_spd) = character
        .map(|c| (c.move_speed, c.sprint_speed, c.jump_speed))
        .unwrap_or((4.8, 7.8, 7.0));
    ctx.insert("move_speed".into(), (move_spd as f64).into());
    ctx.insert("sprint_speed".into(), (sprint_spd as f64).into());
    ctx.insert("jump_speed".into(), (jump_spd as f64).into());
    ctx
}

fn find_player_position(scene: &SceneGraph) -> Option<Vec3> {
    let mut active_chars: Vec<EntityId> = scene
        .nodes()
        .iter()
        .filter_map(|(&id, node)| {
            node.character
                .as_ref()
                .filter(|c| c.active)
                .map(|_| id)
        })
        .collect();
    active_chars.sort_unstable();

    if let Some(&id) = active_chars
        .iter()
        .find(|&&id| scene.is_effectively_enabled(id))
    {
        return Some(compute_world_position(scene, id));
    }

    if let Some(id) = scene.find_by_name("Player") {
        if scene.is_effectively_enabled(id) {
            return Some(compute_world_position(scene, id));
        }
    }

    None
}

fn compute_world_position(scene: &SceneGraph, id: EntityId) -> Vec3 {
    let Some(node) = scene.get(id) else {
        return Vec3::ZERO;
    };
    if node.parent.is_none() {
        return node.local_transform.position;
    }

    let mut chain = Vec::new();
    let mut cursor = Some(id);
    let mut visited = HashSet::new();
    while let Some(curr) = cursor {
        if !visited.insert(curr) {
            break;
        }
        let Some(n) = scene.get(curr) else {
            break;
        };
        chain.push(n.local_transform.to_matrix());
        cursor = n.parent;
    }

    let mut world = Mat4::IDENTITY;
    for m in chain.into_iter().rev() {
        world *= m;
    }
    world.w_axis.truncate()
}

/// FNV-1a 64-bit hash for deterministic script source change detection.
fn hash_source(source: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in source.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
