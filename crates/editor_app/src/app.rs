//! Windowed Studio application (`winit 0.30` + `wgpu 30.0` + `egui 0.38.1`)
//! and Headless CLI screenshot runner.

use std::sync::Arc;
use std::time::Instant;

use engine_core::{CameraState, KeyCode, MouseButton, RenderConfig, ViewportRenderMode};
use glam::Vec3;
use log::{error, info};
use physics::PhysicsWorld;
use renderer::PathTracerRenderer;
use scripting::ConsoleLog;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode as WinitKey, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes};

use crate::asset_manager::{
    ensure_project_folders_in, import_any_asset, set_active_project_dir,
};
use crate::cli::{CliArgs, CliCharacter, CliScene};
use crate::engine_state::{EngineState, ProjectManifest};
use crate::material_editor::ensure_starter_materials_in;
use crate::showcase::build_showcase_scene;
use crate::ui::{configure_studio_theme, draw_studio_ui, StudioUiState};
use crate::world1_1::build_world_1_1_scene;

/// Runs headless rendering of the requested built-in scene and writes the PNG screenshot.
pub fn run_headless_screenshot(args: &CliArgs) -> Result<(), String> {
    let out_path = args
        .screenshot
        .as_deref()
        .ok_or_else(|| "Missing --screenshot output path".to_string())?;

    let mut console = ConsoleLog::new();
    let aspect = (args.width as f32 / args.height.max(1) as f32).max(1e-4);

    let (mut scene, camera) = match args.scene {
        CliScene::World1_1 => {
            let mut info = build_world_1_1_scene(&mut console);
            let target_char = match args.character {
                CliCharacter::Marco => info.marco_id,
                CliCharacter::Aegis => info.aegis_id,
                CliCharacter::Lyra => info.lyra_id,
            };
            for id in [info.marco_id, info.aegis_id, info.lyra_id] {
                if let Some(c) = info.scene.get_mut(id).and_then(|n| n.character.as_mut()) {
                    c.active = id == target_char;
                }
            }
            let cam = CameraState {
                // Elevated 3/4 hero camera framing Marco, `?`/Brick blocks, Coins,
                // Clear Pipe, Green Pipe, Goombos, and Bell Hill Plateau.
                position: Vec3::new(1.85, 4.05, 18.85),
                target: Vec3::new(-0.15, 1.35, 2.5),
                up: Vec3::Y,
                fov_y_rad: 48.0_f32.to_radians(),
                aspect,
                near: 0.05,
                far: 500.0,
            };
            (info.scene, cam)
        }
        CliScene::Courtyard => {
            let mut info = build_showcase_scene(&mut console);
            let target_char = match args.character {
                CliCharacter::Aegis | CliCharacter::Marco => info.aegis_id,
                CliCharacter::Lyra => info.lyra_id,
            };
            for id in [info.aegis_id, info.lyra_id] {
                if let Some(c) = info.scene.get_mut(id).and_then(|n| n.character.as_mut()) {
                    c.active = id == target_char;
                }
            }
            let cam = match args.character {
                CliCharacter::Aegis | CliCharacter::Marco => CameraState {
                    position: Vec3::new(0.25, 2.35, 6.25),
                    target: Vec3::new(0.0, 1.15, -1.65),
                    up: Vec3::Y,
                    fov_y_rad: 46.0_f32.to_radians(),
                    aspect,
                    near: 0.05,
                    far: 500.0,
                },
                CliCharacter::Lyra => CameraState {
                    position: Vec3::new(3.40, 1.55, 4.45),
                    target: Vec3::new(0.65, 1.02, 0.55),
                    up: Vec3::Y,
                    fov_y_rad: 45.0_f32.to_radians(),
                    aspect,
                    near: 0.05,
                    far: 500.0,
                },
            };
            (info.scene, cam)
        }
        CliScene::DeadSpace => {
            let info = crate::deadspace::build_deadspace_scene(&mut console);
            let cam = CameraState {
                position: Vec3::new(0.42, 2.15, 9.35),
                target: Vec3::new(0.0, 1.55, -7.5),
                up: Vec3::Y,
                fov_y_rad: 50.0_f32.to_radians(),
                aspect,
                near: 0.05,
                far: 200.0,
            };
            (info.scene, cam)
        }
    };

    // Settle physics & initial idle character skinning for 1 frame cleanly.
    let mut physics = PhysicsWorld::new();
    physics.sync_from_scene(&scene);
    let _ = physics.step(&mut scene, 1.0 / 60.0);
    characters::update_all_character_meshes_with_dt(&mut scene, 0.016);
    scene.propagate_transforms();
    scene.sync_prev_transforms();

    let mut config = RenderConfig {
        viewport_mode: args.viewport_mode,
        integrator: args.integrator,
        enable_denoiser: args.denoiser,
        denoiser_mode: args.denoiser_mode,
        tonemap: args.tonemap,
        progressive_accumulate: true,
        ..RenderConfig::default()
    };
    if args.scene == CliScene::DeadSpace {
        crate::engine_state::ScenePreset::DeadSpaceStation.recommended_render_lighting(&mut config);
    }

    let mut renderer = PathTracerRenderer::new_headless(args.width, args.height)?;
    renderer.sync_scene(&scene, &[], true);

    let start = Instant::now();
    for _frame in 0..args.frames {
        let mut encoder =
            renderer
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("headless_pt_encoder"),
                });
        renderer.render_frame(&mut encoder, &camera, &camera, &config);
        renderer.queue().submit(Some(encoder.finish()));
        renderer
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed: {e}"))?;
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    renderer.dump_profile();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("Failed to create output directory '{}': {e}", parent.display())
            })?;
        }
    }
    renderer.readback_png(out_path)?;

    let stats = renderer.stats();
    println!(
        "[Headless] GPU: {} | {}x{} | Mode: {} | Integrator: {} | Denoiser: {} | ToneMap: {}",
        renderer.adapter_name(),
        args.width,
        args.height,
        config.viewport_mode.display_name(),
        config.integrator.display_name(),
        config.effective_denoiser().display_name(),
        config.tonemap.display_name(),
    );
    println!(
        "[Headless] Stats: {} tris, {} instances, {} lights, {} emissive tris, {} accum frames",
        stats.triangles,
        stats.instances,
        stats.lights,
        stats.emissive_tris,
        stats.accum_frames
    );
    println!(
        "[Headless] Rendered {} frames in {:.1} ms ({:.2} ms/frame) -> {}",
        args.frames,
        elapsed_ms,
        elapsed_ms / args.frames.max(1) as f64,
        out_path.display()
    );

    Ok(())
}

/// Populates starter materials, `project.json`, and scenes inside `dir` for the example project.
pub fn export_example_project(dir: &std::path::Path) -> Result<(), String> {
    let assets_dir = dir.join("assets");
    ensure_project_folders_in(&assets_dir);
    ensure_starter_materials_in(&assets_dir.join("Materials"));

    let mut console = ConsoleLog::new();
    let w1 = build_world_1_1_scene(&mut console);
    let patio = build_showcase_scene(&mut console);

    let scenes_dir = assets_dir.join("Scenes");
    std::fs::create_dir_all(&scenes_dir)
        .map_err(|e| format!("Falha ao criar '{}': {e}", scenes_dir.display()))?;

    let w1_path = scenes_dir.join("colina_do_sino_1_1.scene.json");
    let patio_path = scenes_dir.join("patio_prismatico.scene.json");
    scene::save_scene_json_compact(&w1.scene, &w1_path)?;
    scene::save_scene_json_compact(&patio.scene, &patio_path)?;

    let manifest = ProjectManifest {
        name: "Colina do Sino — Exemplo 3D".to_string(),
        version: "0.1.0".to_string(),
        default_preset: Some("World1_1".to_string()),
        default_scene: Some("assets/Scenes/colina_do_sino_1_1.scene.json".to_string()),
        description: Some(
            "Projeto de exemplo completo com Fase 1-1 (Marco, inimigos, blocos e power-ups), Pátio Prismático, materiais PBR Disney, relíquia GLB e scripts Rhai."
                .to_string(),
        ),
        render_config: Some(RenderConfig {
            viewport_mode: ViewportRenderMode::Raster,
            ..RenderConfig::default()
        }),
        editor_camera: Some(animation::EditorCamera {
            position: Vec3::new(1.5, 4.1, 18.6),
            yaw: 0.08,
            pitch: (-14.0_f32).to_radians(),
            orbit_distance: 8.5,
            ..animation::EditorCamera::default()
        }),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Falha ao serializar project.json: {e}"))?;
    std::fs::write(dir.join("project.json"), manifest_json)
        .map_err(|e| format!("Falha ao salvar project.json: {e}"))?;

    let w1_mb = std::fs::metadata(&w1_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
    let patio_mb =
        std::fs::metadata(&patio_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
    println!(
        "[Export] Projeto de exemplo exportado em '{}' (colina_do_sino_1_1: {:.2} MB, patio_prismatico: {:.2} MB)",
        dir.display(),
        w1_mb,
        patio_mb
    );
    Ok(())
}

/// Exports the Dead Space sci-fi example project (**USG Acheron**) into `dir`.
pub fn export_deadspace_example_project(dir: &std::path::Path) -> Result<(), String> {
    let assets_dir = dir.join("assets");
    ensure_project_folders_in(&assets_dir);
    ensure_starter_materials_in(&assets_dir.join("Materials"));

    let mut console = ConsoleLog::new();
    let info = crate::deadspace::build_deadspace_scene(&mut console);

    let scenes_dir = assets_dir.join("Scenes");
    std::fs::create_dir_all(&scenes_dir)
        .map_err(|e| format!("Falha ao criar '{}': {e}", scenes_dir.display()))?;
    let scene_path = scenes_dir.join("usg_acheron_deck.scene.json");
    scene::save_scene_json_compact(&info.scene, &scene_path)?;

    let mut rc = RenderConfig {
        viewport_mode: ViewportRenderMode::Raster,
        ..RenderConfig::default()
    };
    crate::engine_state::ScenePreset::DeadSpaceStation.recommended_render_lighting(&mut rc);

    let manifest = ProjectManifest {
        name: "USG Acheron — Deck de Engenharia".to_string(),
        version: "0.1.0".to_string(),
        default_preset: Some("DeadSpaceStation".to_string()),
        default_scene: Some("assets/Scenes/usg_acheron_deck.scene.json".to_string()),
        description: Some(
            "Cena futurista industrial realista (estilo Dead Space) com assets CC0 Poly Haven, Khronos DamagedHelmet, câmara de bio-criogenia, reator de singularidade e janela para o espaço profundo."
                .to_string(),
        ),
        render_config: Some(rc),
        editor_camera: Some(animation::EditorCamera {
            position: Vec3::new(0.42, 2.20, 9.40),
            yaw: 0.025,
            pitch: (-3.0_f32).to_radians(),
            orbit_distance: 12.0,
            ..animation::EditorCamera::default()
        }),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Falha ao serializar project.json: {e}"))?;
    std::fs::write(dir.join("project.json"), manifest_json)
        .map_err(|e| format!("Falha ao salvar project.json: {e}"))?;

    let mb = std::fs::metadata(&scene_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
    println!(
        "[Export] USG Acheron exportado em '{}' (usg_acheron_deck: {:.2} MB)",
        dir.display(),
        mb
    );
    Ok(())
}

/// Launches the windowed PathGame Studio interactive editor & runtime.
pub fn run_studio_app() -> Result<(), String> {
    let event_loop =
        EventLoop::new().map_err(|e| format!("Failed to create winit EventLoop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = StudioApp::new();
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Event loop terminated with error: {e}"))
}

struct GpuContext {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    path_tracer: PathTracerRenderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    viewport_tex_id: egui::TextureId,
}

struct StudioApp {
    state: EngineState,
    ui_state: StudioUiState,
    gpu: Option<GpuContext>,
    last_frame_time: Instant,
    last_resize_time: Instant,
    pending_viewport_size: Option<[u32; 2]>,
    viewport_hovered: bool,
    gizmo_active: bool,
    cursor_locked_active: bool,
    last_window_title: String,
}

impl StudioApp {
    fn new() -> Self {
        set_active_project_dir(None);
        let mut ui_state = StudioUiState::default();
        ui_state.asset_manager.refresh_disk_assets();
        ui_state.script_editor.refresh_disk_scripts();
        let state = EngineState::new_empty(true);
        let last_window_title = state.window_title();
        Self {
            state,
            ui_state,
            gpu: None,
            last_frame_time: Instant::now(),
            last_resize_time: Instant::now(),
            pending_viewport_size: None,
            viewport_hovered: false,
            gizmo_active: false,
            cursor_locked_active: false,
            last_window_title,
        }
    }

    fn init_gpu(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let attrs = WindowAttributes::default()
            .with_title(self.state.window_title())
            .with_inner_size(LogicalSize::new(1480.0, 900.0))
            .with_min_inner_size(LogicalSize::new(960.0, 600.0));

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| format!("Failed to create window: {e}"))?,
        );

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_with_display_handle(Box::new(Arc::clone(&window)))
        });

        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| format!("Failed to create wgpu surface: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("Failed to request GPU adapter: {e}"))?;

        let adapter_info = adapter.get_info();
        info!(
            "Studio GPU Adapter: {} ({:?})",
            adapter_info.name, adapter_info.backend
        );

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("PathGameStudioDevice"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
                )
            })
            .unwrap_or(caps.formats[0]);

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            caps.present_modes[0]
        };

        let win_size = window.inner_size();
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: win_size.width.max(1),
            height: win_size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let init_rt_w = (win_size.width / 2).max(320);
        let init_rt_h = (win_size.height / 2).max(240);
        let mut path_tracer =
            PathTracerRenderer::new_with_device(Arc::clone(&device), Arc::clone(&queue), init_rt_w, init_rt_h)?;
        path_tracer.sync_scene(&self.state.scene, &[], true);
        self.state.scene_needs_full_rebuild = false;

        let egui_ctx = egui::Context::default();
        configure_studio_theme(&egui_ctx);

        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            window.theme(),
            None,
        );

        let mut egui_renderer = egui_wgpu::Renderer::new(
            &device,
            surface_format,
            egui_wgpu::RendererOptions::default(),
        );

        let viewport_tex_id = egui_renderer.register_native_texture(
            &device,
            path_tracer.output_texture_view(),
            wgpu::FilterMode::Linear,
        );

        self.gpu = Some(GpuContext {
            window,
            surface,
            surface_config,
            device,
            queue,
            path_tracer,
            egui_ctx,
            egui_state,
            egui_renderer,
            viewport_tex_id,
        });

        self.last_frame_time = Instant::now();
        Ok(())
    }

    fn apply_cursor_lock(&mut self, locked: bool) {
        let Some(win) = self.gpu.as_ref().map(|g| &g.window) else {
            return;
        };
        if self.cursor_locked_active == locked {
            return;
        }
        if locked {
            let grab_res = win
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
            if grab_res.is_ok() {
                win.set_cursor_visible(false);
                self.cursor_locked_active = true;
                self.state.input.set_cursor_locked(true);
            } else {
                self.state.cursor_grab_requested = false;
                self.state.input.set_cursor_locked(false);
            }
        } else {
            let _ = win.set_cursor_grab(CursorGrabMode::None);
            win.set_cursor_visible(true);
            self.cursor_locked_active = false;
            self.state.input.set_cursor_locked(false);
        }
    }

    fn render_and_present(&mut self) {
        let now = Instant::now();
        let raw_dt = (now - self.last_frame_time).as_secs_f32();
        self.last_frame_time = now;
        let dt = raw_dt.clamp(0.0001, 0.05);
        self.state.last_frame_ms = raw_dt * 1000.0;

        if self.state.play_mode {
            let want_lock = self.state.cursor_grab_requested;
            self.apply_cursor_lock(want_lock);
        } else {
            self.apply_cursor_lock(false);
            let wants_kb_for_ui = self
                .gpu
                .as_ref()
                .is_some_and(|g| g.egui_ctx.egui_wants_keyboard_input());

            if !wants_kb_for_ui && !self.gizmo_active {
                let dragging_cam = self.state.input.is_mouse_down(MouseButton::Right)
                    || self.state.input.is_mouse_down(MouseButton::Middle)
                    || (self.state.input.is_mouse_down(MouseButton::Left)
                        && (self.state.input.is_key_down(KeyCode::LAlt)
                            || self.state.input.is_key_down(KeyCode::RAlt)));
                if self.viewport_hovered || dragging_cam {
                    self.state.editor_camera.update(&self.state.input, dt);
                }
            }
        }

        self.state.step_simulation(dt);

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let rt_size = gpu.path_tracer.size();
        let stats = gpu.path_tracer.stats();
        let adapter_name = gpu.path_tracer.adapter_name().to_string();

        let mut ui_out = Default::default();
        let full_output = gpu.egui_ctx.run_ui(raw_input, |ui| {
            ui_out = draw_studio_ui(
                ui,
                &mut self.state,
                &mut self.ui_state,
                gpu.viewport_tex_id,
                [rt_size.0, rt_size.1],
                stats,
                &adapter_name,
            );
        });

        self.viewport_hovered = ui_out.viewport_hovered;
        self.gizmo_active = ui_out.gizmo_consumed_pointer;

        let desired_title = self.state.window_title();
        if desired_title != self.last_window_title {
            gpu.window.set_title(&desired_title);
            self.last_window_title = desired_title;
        }

        if self.state.play_mode {
            if ui_out.viewport_clicked_in_play {
                self.state.cursor_grab_requested = true;
            }
        } else if let Some(ndc) = ui_out.pick_ndc {
            if !ui_out.gizmo_consumed_pointer {
                let cam = self.state.current_camera_state();
                let ray = cam.screen_ray(ndc[0], ndc[1]);
                if let Some((hit_entity, _, _)) =
                    self.state.pick_entity_from_ray(ray, 200.0)
                {
                    self.state.select_entity(Some(hit_entity));
                }
            }
        }
        if let Some(shot_path) = ui_out.request_screenshot {
            self.state.pending_screenshot_path = Some(shot_path);
        }

        if ui_out.desired_render_size != [rt_size.0, rt_size.1] {
            if self.pending_viewport_size != Some(ui_out.desired_render_size) {
                self.pending_viewport_size = Some(ui_out.desired_render_size);
                self.last_resize_time = now;
            }
            let mouse_held = self.state.input.is_mouse_down(MouseButton::Left);
            if !mouse_held || now.duration_since(self.last_resize_time).as_millis() >= 90 {
                if let Some([rw, rh]) = self.pending_viewport_size.take() {
                    gpu.path_tracer.resize(rw, rh);
                    gpu.egui_renderer.update_egui_texture_from_wgpu_texture(
                        &gpu.device,
                        gpu.path_tracer.output_texture_view(),
                        wgpu::FilterMode::Linear,
                        gpu.viewport_tex_id,
                    );
                }
            }
        } else {
            self.pending_viewport_size = None;
        }

        let dirty = std::mem::take(&mut self.state.dirty_meshes);
        let full_rebuild = std::mem::take(&mut self.state.scene_needs_full_rebuild);
        let empty_hidden = std::collections::HashSet::new();
        gpu.path_tracer.set_hidden_entities(if self.state.play_mode {
            &self.state.camera_culled_entities
        } else {
            &empty_hidden
        });
        gpu.path_tracer
            .sync_scene(&self.state.scene, &dirty, full_rebuild);

        gpu.path_tracer.set_selected_entity(if self.state.play_mode {
            None
        } else {
            self.state.selected_entity
        });
        let curr_cam = self.state.current_camera_state();
        let prev_cam = self.state.prev_camera_state;
        let mut pt_encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(if self.state.play_mode {
                    "studio_integrated_play_pathtracer_encoder"
                } else {
                    "studio_editor_raster_encoder"
                }),
            });
        let mut frame_cfg = self.state.render_config.clone();
        frame_cfg.viewport_mode = if self.state.play_mode {
            ViewportRenderMode::PathTracer
        } else {
            ViewportRenderMode::Raster
        };
        gpu.path_tracer
            .render_frame(&mut pt_encoder, &curr_cam, &prev_cam, &frame_cfg);
        gpu.queue.submit(Some(pt_encoder.finish()));
        self.state.prev_camera_state = curr_cam;
        self.state.scene.sync_prev_transforms();

        if let Some(path) = self.state.pending_screenshot_path.take() {
            match gpu.path_tracer.readback_png(&path) {
                Ok(()) => self
                    .state
                    .console
                    .info("Captura", format!("PNG salvo em '{}'.", path.display())),
                Err(err) => self.state.console.error("Captura", err),
            }
        }

        let surface_tex = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                self.state.input.begin_frame();
                return;
            }
            wgpu::CurrentSurfaceTexture::Outdated
            | wgpu::CurrentSurfaceTexture::Lost
            | wgpu::CurrentSurfaceTexture::Validation => {
                let sz = gpu.window.inner_size();
                if sz.width > 0 && sz.height > 0 {
                    gpu.surface_config.width = sz.width;
                    gpu.surface_config.height = sz.height;
                    gpu.surface.configure(&gpu.device, &gpu.surface_config);
                }
                self.state.input.begin_frame();
                return;
            }
        };

        gpu.egui_state
            .handle_platform_output(&gpu.window, full_output.platform_output);

        let paint_jobs = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.surface_config.width, gpu.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        for (id, deltas) in &full_output.textures_delta.set {
            for image_delta in deltas {
                gpu.egui_renderer
                    .update_texture(&gpu.device, &gpu.queue, *id, image_delta);
            }
        }

        let mut ui_encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("studio_egui_encoder"),
            });
        let extra_cmds = gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut ui_encoder,
            &paint_jobs,
            &screen_descriptor,
        );

        let surface_view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let rpass = ui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("studio_egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.05,
                            g: 0.06,
                            b: 0.08,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut rpass_static, &paint_jobs, &screen_descriptor);
        }

        let mut all_cmds = extra_cmds;
        all_cmds.push(ui_encoder.finish());
        gpu.queue.submit(all_cmds);
        gpu.queue.present(surface_tex);

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        self.state.input.begin_frame();
    }
}

impl ApplicationHandler for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            if let Err(err) = self.init_gpu(event_loop) {
                error!("Studio initialization failed: {err}");
                eprintln!("Fatal GPU initialization error: {err}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        match &event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
                return;
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = &mut self.gpu {
                    if new_size.width > 0 && new_size.height > 0 {
                        gpu.surface_config.width = new_size.width;
                        gpu.surface_config.height = new_size.height;
                        gpu.surface.configure(&gpu.device, &gpu.surface_config);
                    }
                }
            }
            WindowEvent::DroppedFile(path) => {
                match import_any_asset(path, &mut self.state) {
                    Ok(msg) => {
                        self.ui_state.asset_manager.status_message = Some(msg);
                        self.ui_state.asset_manager.refresh_disk_assets();
                    }
                    Err(err) => self.state.console.error("Assets", err),
                }
            }
            WindowEvent::Focused(false) => {
                self.state.cursor_grab_requested = false;
                self.apply_cursor_lock(false);
            }
            _ => {}
        }

        // Forward events to egui when cursor is not locked for gameplay.
        let mut egui_consumed = false;
        if !self.cursor_locked_active {
            if let Some(gpu) = &mut self.gpu {
                let resp = gpu.egui_state.on_window_event(&gpu.window, &event);
                egui_consumed = resp.consumed;
            }
        }

        // Translate strictly Mouse & Keyboard events into `engine_core::InputState`.
        match event {
            WindowEvent::KeyboardInput { event: key_ev, .. } => {
                if let PhysicalKey::Code(winit_key) = key_ev.physical_key {
                    if let Some(mapped) = map_winit_key(winit_key) {
                        let pressed = key_ev.state == ElementState::Pressed;
                        if pressed && mapped == KeyCode::F5 && !key_ev.repeat {
                            self.state.toggle_play_mode();
                            return;
                        }
                        if self.cursor_locked_active || !pressed || !egui_consumed {
                            self.state.input.on_key(mapped, pressed);
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if let Some(mapped_btn) = map_winit_mouse_button(button) {
                    let pressed = state == ElementState::Pressed;
                    if self.cursor_locked_active
                        || !pressed
                        || self.viewport_hovered
                        || !egui_consumed
                    {
                        self.state.input.on_mouse_button(mapped_btn, pressed);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.state
                    .input
                    .on_cursor_moved(position.x as f32, position.y as f32);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.cursor_locked_active || self.viewport_hovered || !egui_consumed {
                    let dy = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 32.0,
                    };
                    self.state.input.on_scroll(dy);
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_and_present();
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.state.input.on_mouse_delta(dx as f32, dy as f32);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}

fn map_winit_mouse_button(btn: winit::event::MouseButton) -> Option<MouseButton> {
    match btn {
        winit::event::MouseButton::Left => Some(MouseButton::Left),
        winit::event::MouseButton::Right => Some(MouseButton::Right),
        winit::event::MouseButton::Middle => Some(MouseButton::Middle),
        _ => None,
    }
}

fn map_winit_key(key: WinitKey) -> Option<KeyCode> {
    Some(match key {
        WinitKey::KeyA => KeyCode::A,
        WinitKey::KeyB => KeyCode::B,
        WinitKey::KeyC => KeyCode::C,
        WinitKey::KeyD => KeyCode::D,
        WinitKey::KeyE => KeyCode::E,
        WinitKey::KeyF => KeyCode::F,
        WinitKey::KeyG => KeyCode::G,
        WinitKey::KeyH => KeyCode::H,
        WinitKey::KeyI => KeyCode::I,
        WinitKey::KeyJ => KeyCode::J,
        WinitKey::KeyK => KeyCode::K,
        WinitKey::KeyL => KeyCode::L,
        WinitKey::KeyM => KeyCode::M,
        WinitKey::KeyN => KeyCode::N,
        WinitKey::KeyO => KeyCode::O,
        WinitKey::KeyP => KeyCode::P,
        WinitKey::KeyQ => KeyCode::Q,
        WinitKey::KeyR => KeyCode::R,
        WinitKey::KeyS => KeyCode::S,
        WinitKey::KeyT => KeyCode::T,
        WinitKey::KeyU => KeyCode::U,
        WinitKey::KeyV => KeyCode::V,
        WinitKey::KeyW => KeyCode::W,
        WinitKey::KeyX => KeyCode::X,
        WinitKey::KeyY => KeyCode::Y,
        WinitKey::KeyZ => KeyCode::Z,
        WinitKey::Space => KeyCode::Space,
        WinitKey::ShiftLeft => KeyCode::LShift,
        WinitKey::ShiftRight => KeyCode::RShift,
        WinitKey::ControlLeft => KeyCode::LCtrl,
        WinitKey::ControlRight => KeyCode::RCtrl,
        WinitKey::AltLeft => KeyCode::LAlt,
        WinitKey::AltRight => KeyCode::RAlt,
        WinitKey::Tab => KeyCode::Tab,
        WinitKey::Escape => KeyCode::Escape,
        WinitKey::Enter => KeyCode::Enter,
        WinitKey::Backspace => KeyCode::Backspace,
        WinitKey::Delete => KeyCode::Delete,
        WinitKey::Digit0 => KeyCode::Num0,
        WinitKey::Digit1 => KeyCode::Num1,
        WinitKey::Digit2 => KeyCode::Num2,
        WinitKey::Digit3 => KeyCode::Num3,
        WinitKey::Digit4 => KeyCode::Num4,
        WinitKey::Digit5 => KeyCode::Num5,
        WinitKey::Digit6 => KeyCode::Num6,
        WinitKey::Digit7 => KeyCode::Num7,
        WinitKey::Digit8 => KeyCode::Num8,
        WinitKey::Digit9 => KeyCode::Num9,
        WinitKey::F1 => KeyCode::F1,
        WinitKey::F2 => KeyCode::F2,
        WinitKey::F3 => KeyCode::F3,
        WinitKey::F4 => KeyCode::F4,
        WinitKey::F5 => KeyCode::F5,
        WinitKey::F6 => KeyCode::F6,
        WinitKey::F7 => KeyCode::F7,
        WinitKey::F8 => KeyCode::F8,
        WinitKey::F9 => KeyCode::F9,
        WinitKey::F10 => KeyCode::F10,
        WinitKey::F11 => KeyCode::F11,
        WinitKey::F12 => KeyCode::F12,
        WinitKey::ArrowUp => KeyCode::Up,
        WinitKey::ArrowDown => KeyCode::Down,
        WinitKey::ArrowLeft => KeyCode::Left,
        WinitKey::ArrowRight => KeyCode::Right,
        _ => return None,
    })
}
