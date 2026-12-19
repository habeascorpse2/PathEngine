//! Central simulation, physics, animation, scripting, audio, and camera state for PathGame.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use animation::{
    evaluate_and_apply_animator, update_character_animation, EditorCamera,
    ThirdPersonAnimController, ThirdPersonCamera,
};
use audio::{AudioEngine, ListenerState};
use engine_core::{
    Aabb, CameraState, DisneyMaterial, EntityId, InputState, KeyCode, LightData, LightKind, MeshId,
    Ray, RenderConfig, Transform, ViewportRenderMode,
};
use glam::{Quat, Vec3};
use gltf_loader::{import_fbx_into_scene, import_gltf_into_scene};
use physics::PhysicsWorld;
use scene::{
    create_capsule, create_cube, create_plane, create_uv_sphere, instantiate_prefab,
    load_prefab_json, load_scene_json, save_prefab_json, save_scene_json, save_scene_json_compact,
    AudioComp, BodyKind, CameraComp, ColliderShape, MeshRendererComp, PhysicsComp, SceneGraph,
};
use serde::{Deserialize, Serialize};
use scripting::{ConsoleLog, ScriptCommand, ScriptFrameContext, ScriptRuntime};

use crate::fur::FurRuntimeState;
use crate::platformer::PlatformerState;
use crate::showcase::{build_showcase_scene, character_capsule_bottom_offset};
use crate::world1_1::build_world_1_1_scene;

/// On-disk metadata manifest (`project.json`) for a PathGame Studio project folder.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProjectManifest {
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub default_preset: Option<String>,
    #[serde(default)]
    pub default_scene: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub render_config: Option<RenderConfig>,
    #[serde(default)]
    pub editor_camera: Option<EditorCamera>,
}

/// Built-in playable scene presets selectable from the Studio Top Bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScenePreset {
    #[default]
    Empty,
    World1_1,
    PrismaticCourtyard,
    DeadSpaceStation,
}

impl ScenePreset {
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Empty => "Cena em Branco",
            Self::World1_1 => "Fase 1-1 (3D World)",
            Self::PrismaticCourtyard => "Pátio Prismático",
            Self::DeadSpaceStation => "USG Acheron (Dead Space)",
        }
    }

    /// Applies recommended path-tracer lighting/exposure defaults for this preset.
    pub fn recommended_render_lighting(&self, cfg: &mut RenderConfig) {
        match self {
            Self::DeadSpaceStation => {
                cfg.sun_intensity = 0.0;
                cfg.sky_intensity = 0.008;
                cfg.sun_elevation_deg = 2.0;
                cfg.exposure = 0.95;
                cfg.max_bounces = 5;
                cfg.firefly_clamp = 20.0;
                cfg.tonemap = engine_core::ToneMapMode::AgX;
            }
            Self::Empty | Self::World1_1 | Self::PrismaticCourtyard => {
                cfg.sun_intensity = 6.0;
                cfg.sky_intensity = 1.0;
                cfg.sun_elevation_deg = 42.0;
                cfg.exposure = 1.0;
                cfg.max_bounces = 4;
                cfg.firefly_clamp = 15.0;
            }
        }
    }
}

/// Built-in entity creation presets for the Editor toolbar & console.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpawnPrimitiveKind {
    Cube,
    Sphere,
    Capsule,
    Plane,
    PointLight,
    AreaLight,
    DirectionalLight,
    AudioEmitter,
    Camera,
    Empty,
}

#[derive(Debug, Clone)]
struct ScriptProjectile {
    entity_id: EntityId,
    pos: Vec3,
    vel: Vec3,
    radius: f32,
    ttl: f32,
}

/// Complete engine runtime and editor state.
pub struct EngineState {
    pub scene: SceneGraph,
    pub physics: PhysicsWorld,
    pub scripts: ScriptRuntime,
    pub audio: AudioEngine,
    pub console: ConsoleLog,
    pub render_config: RenderConfig,
    pub input: InputState,
    pub editor_camera: EditorCamera,
    pub third_person_camera: ThirdPersonCamera,
    pub anim_controllers: HashMap<EntityId, ThirdPersonAnimController>,
    pub play_mode: bool,
    pub paused: bool,
    pub scene_preset: ScenePreset,
    pub platformer: Option<PlatformerState>,
    pub script_hud_line1: Option<String>,
    pub script_hud_line2: Option<String>,
    pub script_banner: Option<(String, String)>,
    pub selected_entity: Option<EntityId>,
    pub active_character: EntityId,
    pub time_sec: f32,
    pub editor_time_sec: f32,
    pub last_frame_ms: f32,
    pub script_edit_buf: String,
    pub search_filter: String,
    pub import_path_buf: String,

    pub dirty_meshes: Vec<MeshId>,
    pub scene_needs_full_rebuild: bool,
    pub viewport_aspect: f32,
    pub prev_camera_state: CameraState,
    pub cursor_grab_requested: bool,
    pub pending_screenshot_path: Option<PathBuf>,
    pub project_dir: Option<PathBuf>,
    pub project_name: Option<String>,
    pub active_scene_path: Option<PathBuf>,
    pub camera_culled_entities: HashSet<EntityId>,

    saved_editor_snapshot: Option<String>,
    saved_platformer_backup: Option<PlatformerState>,
    editor_viewport_mode_backup: ViewportRenderMode,
    last_collision_sfx_time: HashMap<(EntityId, EntityId), f32>,
    was_character_grounded: bool,
    script_projectiles: Vec<ScriptProjectile>,
    spawn_counter: u32,
    pub fur_runtime: FurRuntimeState,
}

impl EngineState {
    /// Initializes the engine with **"Colina do Sino — Fase 1-1"** (Mario 3D World style).
    pub fn new(enable_audio_output: bool) -> Self {
        let mut console = ConsoleLog::new();
        let info = build_world_1_1_scene(&mut console);
        let platformer = PlatformerState::from_world_info(&info);

        let mut physics = PhysicsWorld::new();
        physics.sync_from_scene(&info.scene);

        let audio = AudioEngine::new(enable_audio_output);
        audio.set_master_volume(0.65);

        let mut editor_camera = EditorCamera::new();
        editor_camera.position = Vec3::new(1.5, 4.1, 18.6);
        editor_camera.yaw = 0.08;
        editor_camera.pitch = (-14.0_f32).to_radians();
        editor_camera.orbit_distance = 8.5;

        let mut third_person_camera = ThirdPersonCamera::new();
        third_person_camera.aspect = 16.0 / 9.0;

        let initial_cam = editor_camera.to_camera_state(16.0 / 9.0);
        let editor_render_config = RenderConfig {
            viewport_mode: ViewportRenderMode::Raster,
            ..RenderConfig::default()
        };
        let mut state = Self {
            scene: info.scene,
            physics,
            scripts: ScriptRuntime::new(),
            audio,
            console,
            render_config: editor_render_config,
            input: InputState::new(),
            editor_camera,
            third_person_camera,
            anim_controllers: HashMap::new(),
            play_mode: false,
            paused: false,
            scene_preset: ScenePreset::World1_1,
            platformer: Some(platformer.clone()),
            script_hud_line1: None,
            script_hud_line2: None,
            script_banner: None,
            selected_entity: None,
            active_character: info.marco_id,
            time_sec: 0.0,
            editor_time_sec: 0.0,
            last_frame_ms: 16.6,
            script_edit_buf: String::new(),
            search_filter: String::new(),
            import_path_buf: String::new(),
            dirty_meshes: Vec::new(),
            scene_needs_full_rebuild: true,
            viewport_aspect: 16.0 / 9.0,
            prev_camera_state: initial_cam,
            cursor_grab_requested: false,
            pending_screenshot_path: None,
            project_dir: None,
            project_name: None,
            active_scene_path: None,
            camera_culled_entities: HashSet::new(),
            saved_editor_snapshot: None,
            saved_platformer_backup: Some(platformer),
            editor_viewport_mode_backup: ViewportRenderMode::Raster,
            last_collision_sfx_time: HashMap::new(),
            was_character_grounded: true,
            script_projectiles: Vec::new(),
            spawn_counter: 0,
            fur_runtime: FurRuntimeState::default(),
        };

        state.select_entity(Some(info.marco_id));
        state.snap_third_person_camera();
        state
    }

    /// Initializes the Studio editor completely blank (no project open, empty scene).
    pub fn new_empty(enable_audio_output: bool) -> Self {
        let mut console = ConsoleLog::new();
        console.info(
            "Studio",
            "Editor iniciado em branco. Use Arquivo -> Abrir Projeto, Novo Projeto ou Abrir Projeto de Exemplo.",
        );

        let audio = AudioEngine::new(enable_audio_output);
        audio.set_master_volume(0.65);

        let mut editor_camera = EditorCamera::new();
        editor_camera.position = Vec3::new(0.0, 2.5, 7.0);
        editor_camera.yaw = 0.0;
        editor_camera.pitch = (-15.0_f32).to_radians();
        editor_camera.orbit_distance = 6.5;

        let mut third_person_camera = ThirdPersonCamera::new();
        third_person_camera.aspect = 16.0 / 9.0;

        let initial_cam = editor_camera.to_camera_state(16.0 / 9.0);
        let editor_render_config = RenderConfig {
            viewport_mode: ViewportRenderMode::Raster,
            ..RenderConfig::default()
        };

        Self {
            scene: SceneGraph::new(),
            physics: PhysicsWorld::new(),
            scripts: ScriptRuntime::new(),
            audio,
            console,
            render_config: editor_render_config,
            input: InputState::new(),
            editor_camera,
            third_person_camera,
            anim_controllers: HashMap::new(),
            play_mode: false,
            paused: false,
            scene_preset: ScenePreset::Empty,
            platformer: None,
            script_hud_line1: None,
            script_hud_line2: None,
            script_banner: None,
            selected_entity: None,
            active_character: EntityId(0),
            time_sec: 0.0,
            editor_time_sec: 0.0,
            last_frame_ms: 16.6,
            script_edit_buf: String::new(),
            search_filter: String::new(),
            import_path_buf: String::new(),
            dirty_meshes: Vec::new(),
            scene_needs_full_rebuild: true,
            viewport_aspect: 16.0 / 9.0,
            prev_camera_state: initial_cam,
            cursor_grab_requested: false,
            pending_screenshot_path: None,
            project_dir: None,
            project_name: None,
            active_scene_path: None,
            camera_culled_entities: HashSet::new(),
            saved_editor_snapshot: None,
            saved_platformer_backup: None,
            editor_viewport_mode_backup: ViewportRenderMode::Raster,
            last_collision_sfx_time: HashMap::new(),
            was_character_grounded: true,
            script_projectiles: Vec::new(),
            spawn_counter: 0,
            fur_runtime: FurRuntimeState::default(),
        }
    }

    /// Returns the window title reflecting the active project name.
    pub fn window_title(&self) -> String {
        match &self.project_name {
            Some(name) if !name.trim().is_empty() => format!("PathGame Studio — {name}"),
            _ => "PathGame Studio — Sem Projeto".to_string(),
        }
    }

    /// Opens a project folder (`dir`), activates its `assets/` directory, and loads its default scene/preset if defined.
    pub fn open_project_dir(&mut self, dir: &Path) -> Result<String, String> {
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let assets_dir = canon.join("assets");
        crate::asset_manager::ensure_project_folders_in(&assets_dir);
        crate::material_editor::ensure_starter_materials_in(&assets_dir.join("Materials"));
        crate::asset_manager::set_active_project_dir(Some(canon.clone()));

        let fallback_name = canon
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Projeto")
            .to_string();

        let manifest_path = canon.join("project.json");
        let manifest: Option<ProjectManifest> = if manifest_path.is_file() {
            let raw = std::fs::read_to_string(&manifest_path)
                .map_err(|e| format!("Falha ao ler '{}': {e}", manifest_path.display()))?;
            let parsed: ProjectManifest = serde_json::from_str(&raw)
                .map_err(|e| format!("project.json inválido '{}': {e}", manifest_path.display()))?;
            Some(parsed)
        } else {
            None
        };

        let proj_name = manifest
            .as_ref()
            .map(|m| m.name.trim().to_string())
            .filter(|n| !n.is_empty())
            .unwrap_or(fallback_name);

        self.project_dir = Some(canon.clone());
        self.project_name = Some(proj_name.clone());

        let preset_name = manifest
            .as_ref()
            .and_then(|m| m.default_preset.as_deref())
            .map(|s| s.to_ascii_lowercase());
        let parsed_preset = match preset_name.as_deref() {
            Some("world1_1") | Some("world1-1") => Some(ScenePreset::World1_1),
            Some("prismaticcourtyard") | Some("courtyard") => Some(ScenePreset::PrismaticCourtyard),
            Some("deadspacestation") | Some("deadspace") | Some("acheron") => {
                Some(ScenePreset::DeadSpaceStation)
            }
            _ => None,
        };

        let default_scene = manifest
            .as_ref()
            .and_then(|m| m.default_scene.as_ref())
            .map(|rel| canon.join(rel))
            .filter(|p| p.is_file());

        if let Some(scene_path) = default_scene {
            self.load_scene_file(&scene_path)?;
            self.active_scene_path = Some(scene_path);
            if let Some(p) = parsed_preset {
                self.scene_preset = p;
            }
        } else if let Some(preset) = parsed_preset {
            self.load_preset(preset);
        } else {
            self.load_preset(ScenePreset::Empty);
        }

        if let Some(rc) = manifest.as_ref().and_then(|m| m.render_config.clone()) {
            self.render_config = rc;
            self.render_config.viewport_mode = ViewportRenderMode::Raster;
        }
        if let Some(ec) = manifest.as_ref().and_then(|m| m.editor_camera.clone()) {
            self.editor_camera = ec;
        }

        let msg = format!("Projeto '{proj_name}' aberto em '{}'.", canon.display());
        self.console.info("Projeto", msg.clone());
        Ok(msg)
    }

    /// Creates a new empty PathGame Studio project inside `dir` and opens it.
    pub fn create_new_project(&mut self, dir: &Path) -> Result<String, String> {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("Falha ao criar pasta '{}': {e}", dir.display()))?;
        let assets_dir = dir.join("assets");
        crate::asset_manager::ensure_project_folders_in(&assets_dir);
        crate::material_editor::ensure_starter_materials_in(&assets_dir.join("Materials"));

        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("NovoProjeto")
            .to_string();
        let manifest = ProjectManifest {
            name: name.clone(),
            version: "0.1.0".to_string(),
            default_preset: None,
            default_scene: None,
            description: Some("Projeto criado no PathGame Studio".to_string()),
            render_config: None,
            editor_camera: None,
        };
        let json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("Falha ao serializar project.json: {e}"))?;
        std::fs::write(dir.join("project.json"), json)
            .map_err(|e| format!("Falha ao salvar project.json: {e}"))?;

        self.open_project_dir(dir)
    }

    /// Initializes `dir` as a project folder while keeping the current in-memory scene intact,
    /// then saves the scene and `project.json` immediately.
    pub fn initialize_project_in_dir_keeping_scene(&mut self, dir: &Path) -> Result<PathBuf, String> {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("Falha ao criar pasta '{}': {e}", dir.display()))?;
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let assets_dir = canon.join("assets");
        crate::asset_manager::ensure_project_folders_in(&assets_dir);
        crate::material_editor::ensure_starter_materials_in(&assets_dir.join("Materials"));
        crate::asset_manager::set_active_project_dir(Some(canon.clone()));

        let name = canon
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("MeuProjeto")
            .to_string();
        self.project_dir = Some(canon);
        self.project_name = Some(name);
        self.active_scene_path = None;
        self.save_project()
    }

    /// Saves the active scene (compact JSON with all entities, transforms, materials, meshes,
    /// embedded scripts, cameras, lights, animations, and fur) and updates `project.json`.
    pub fn save_project(&mut self) -> Result<PathBuf, String> {
        if self.play_mode {
            return Err("Pare o Modo Play antes de salvar o projeto.".to_string());
        }
        let Some(proj_dir) = self.project_dir.clone() else {
            return Err("Nenhum projeto aberto.".to_string());
        };
        let assets_dir = proj_dir.join("assets");
        crate::asset_manager::ensure_project_folders_in(&assets_dir);

        let scenes_dir = assets_dir.join("Scenes");
        std::fs::create_dir_all(&scenes_dir)
            .map_err(|e| format!("Falha ao criar '{}': {e}", scenes_dir.display()))?;

        let scene_path = self
            .active_scene_path
            .clone()
            .filter(|p| p.starts_with(&proj_dir))
            .unwrap_or_else(|| {
                let slug = match self.scene_preset {
                    ScenePreset::World1_1 => "colina_do_sino_1_1.scene.json",
                    ScenePreset::PrismaticCourtyard => "patio_prismatico.scene.json",
                    ScenePreset::DeadSpaceStation => "usg_acheron_deck.scene.json",
                    ScenePreset::Empty => "cena_principal.scene.json",
                };
                scenes_dir.join(slug)
            });

        save_scene_json_compact(&self.scene, &scene_path)?;
        self.active_scene_path = Some(scene_path.clone());

        let rel_scene = scene_path
            .strip_prefix(&proj_dir)
            .unwrap_or(&scene_path)
            .to_string_lossy()
            .replace('\\', "/");

        let manifest_path = proj_dir.join("project.json");
        let existing_manifest: Option<ProjectManifest> = std::fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());

        let proj_name = self
            .project_name
            .clone()
            .filter(|n| !n.trim().is_empty())
            .or_else(|| existing_manifest.as_ref().map(|m| m.name.clone()))
            .unwrap_or_else(|| {
                proj_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Projeto")
                    .to_string()
            });

        let preset_str = match self.scene_preset {
            ScenePreset::World1_1 => Some("World1_1".to_string()),
            ScenePreset::PrismaticCourtyard => Some("PrismaticCourtyard".to_string()),
            ScenePreset::DeadSpaceStation => Some("DeadSpaceStation".to_string()),
            ScenePreset::Empty => None,
        };

        let mut saved_rc = self.render_config.clone();
        saved_rc.viewport_mode = ViewportRenderMode::Raster;

        let manifest = ProjectManifest {
            name: proj_name,
            version: existing_manifest
                .as_ref()
                .map(|m| m.version.clone())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| "0.1.0".to_string()),
            default_preset: preset_str,
            default_scene: Some(rel_scene),
            description: existing_manifest
                .and_then(|m| m.description)
                .or_else(|| Some("Projeto salvo no PathGame Studio".to_string())),
            render_config: Some(saved_rc),
            editor_camera: Some(self.editor_camera.clone()),
        };

        let json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("Falha ao serializar project.json: {e}"))?;
        std::fs::write(&manifest_path, json)
            .map_err(|e| format!("Falha ao salvar project.json: {e}"))?;

        self.console.info(
            "Projeto",
            format!("Projeto salvo em '{}'.", scene_path.display()),
        );
        Ok(scene_path)
    }

    /// Closes the current project and returns the editor to a blank empty state.
    pub fn close_project(&mut self) {
        crate::asset_manager::set_active_project_dir(None);
        self.project_dir = None;
        self.project_name = None;
        self.active_scene_path = None;
        self.camera_culled_entities.clear();
        self.load_preset(ScenePreset::Empty);
        self.console
            .info("Projeto", "Projeto fechado; editor em branco.");
    }

    /// Selects an entity in the Object Tree and loads its script source into `script_edit_buf`.
    pub fn select_entity(&mut self, entity: Option<EntityId>) {
        self.selected_entity = entity;
        self.script_edit_buf = entity
            .and_then(|id| self.scene.get(id))
            .and_then(|n| n.script.as_ref())
            .map(|s| s.source.clone())
            .unwrap_or_default();
    }

    /// Returns all effectively enabled entity IDs with a `CharacterComp`, sorted deterministically.
    pub fn character_entities(&self) -> Vec<EntityId> {
        let mut ids: Vec<EntityId> = self
            .scene
            .nodes()
            .iter()
            .filter_map(|(&id, node)| {
                if node.character.is_some() && self.scene.is_effectively_enabled(id) {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Switches the active playable character to `target`, plays `"char_switch"` 2D SFX,
    /// and resets the third-person camera target cleanly onto `target`.
    pub fn switch_active_character(&mut self, target: EntityId) -> bool {
        let is_valid_char = self
            .scene
            .get(target)
            .is_some_and(|n| n.character.is_some() && self.scene.is_effectively_enabled(target));
        if !is_valid_char {
            return false;
        }

        let mut all_ids: Vec<EntityId> = self.scene.nodes().keys().copied().collect();
        all_ids.sort_unstable();
        for id in all_ids {
            if let Some(ch) = self.scene.get_mut(id).and_then(|n| n.character.as_mut()) {
                ch.active = id == target;
            }
        }

        self.active_character = target;
        self.audio.play_2d("char_switch", 0.75, 1.0, false);
        self.snap_third_person_camera();

        let display_name = self
            .scene
            .get(target)
            .and_then(|n| n.character.as_ref())
            .map(|c| c.display_name.clone())
            .unwrap_or_else(|| format!("Entity {:?}", target));
        self.console
            .info("Personagem", format!("Personagem ativo: {display_name}"));
        true
    }

    /// Cycles to the next playable character in the scene (`Tab`).
    pub fn cycle_active_character(&mut self) {
        let chars = self.character_entities();
        if chars.len() < 2 {
            if let Some(&only) = chars.first() {
                self.switch_active_character(only);
            }
            return;
        }
        let next_idx = chars
            .iter()
            .position(|&id| id == self.active_character)
            .map(|idx| (idx + 1) % chars.len())
            .unwrap_or(0);
        self.switch_active_character(chars[next_idx]);
    }

    fn character_foot_pivot(&self, char_id: EntityId) -> Vec3 {
        let world_pos = self.scene.world_position(char_id);
        let offset = character_capsule_bottom_offset(&self.scene, char_id);
        world_pos - Vec3::Y * offset
    }

    fn snap_third_person_camera(&mut self) {
        if self.scene.get(self.active_character).is_none() {
            return;
        }
        let prev_yaw = self.third_person_camera.yaw;
        let prev_pitch = self.third_person_camera.pitch;
        let prev_dist = self.third_person_camera.distance;
        let mut cam = ThirdPersonCamera::new();
        cam.yaw = prev_yaw;
        cam.pitch = prev_pitch;
        cam.distance = prev_dist;
        cam.aspect = self.viewport_aspect;

        let pivot = self.character_foot_pivot(self.active_character);
        let active = self.active_character;
        let empty_input = InputState::new();
        let _ = cam.update(pivot, &empty_input, 0.0, |p, d| {
            self.physics
                .raycast_camera_spring_arm(p, d, Some(active), 0.18)
        });
        self.third_person_camera = cam;
    }

    /// Returns the main effectively enabled camera entity, preferring `is_main == true`.
    pub fn main_camera_entity(&self) -> Option<EntityId> {
        let mut ids: Vec<EntityId> = self.scene.nodes().keys().copied().collect();
        ids.sort_unstable();
        let mut fallback = None;
        for id in ids {
            if !self.scene.is_effectively_enabled(id) {
                continue;
            }
            if let Some(cam) = self.scene.get(id).and_then(|n| n.camera.as_ref()) {
                if cam.is_main {
                    return Some(id);
                }
                if fallback.is_none() {
                    fallback = Some(id);
                }
            }
        }
        fallback
    }

    /// Marks `target` as the sole main camera across all camera nodes.
    pub fn set_main_camera(&mut self, target: EntityId) {
        let ids: Vec<EntityId> = self.scene.nodes().keys().copied().collect();
        for id in ids {
            if let Some(cam) = self.scene.get_mut(id).and_then(|n| n.camera.as_mut()) {
                cam.is_main = id == target;
            }
        }
    }

    /// Returns horizontal `(forward_xz, right_xz)` movement basis from the active play camera.
    pub fn play_camera_movement_basis(&self) -> (Vec3, Vec3) {
        if let Some(cam_id) = self.main_camera_entity() {
            if let Some(node) = self.scene.get(cam_id) {
                let pos = node.world_matrix.w_axis.truncate();
                let fwd = node
                    .camera
                    .as_ref()
                    .and_then(|c| c.look_target)
                    .map(Vec3::from)
                    .map(|t| t - pos)
                    .filter(|d| d.length_squared() > 1e-6)
                    .unwrap_or_else(|| node.world_matrix.transform_vector3(Vec3::NEG_Z));
                let fwd_xz = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or(Vec3::NEG_Z);
                let right_xz = fwd_xz.cross(Vec3::Y).normalize_or(Vec3::X);
                return (fwd_xz, right_xz);
            }
        }
        self.third_person_camera.movement_basis()
    }

    /// Hides meshes close to the Play camera lens or blocking the sightline to the active character.
    pub fn update_camera_occlusion_culling(&mut self) {
        if !self.play_mode {
            self.camera_culled_entities.clear();
            return;
        }
        let Some(cam_id) = self.main_camera_entity() else {
            self.camera_culled_entities.clear();
            return;
        };
        let Some(cam_comp) = self
            .scene
            .get(cam_id)
            .and_then(|n| n.camera.as_ref())
            .cloned()
        else {
            self.camera_culled_entities.clear();
            return;
        };
        if !cam_comp.occluder_culling {
            self.camera_culled_entities.clear();
            return;
        }

        let mut excluded: HashSet<EntityId> = HashSet::new();
        let has_active_char = self.scene.get(self.active_character).is_some();
        if has_active_char {
            excluded.insert(self.active_character);
            for desc in self.scene.descendants(self.active_character) {
                excluded.insert(desc);
            }
            let extra_fur: Vec<EntityId> = excluded
                .iter()
                .filter_map(|&id| {
                    self.scene
                        .get(id)
                        .and_then(|n| n.fur.as_ref())
                        .and_then(|f| f.fur_child_entity)
                })
                .collect();
            excluded.extend(extra_fur);
        }

        let cam_state = self.current_camera_state();
        let cam_pos = cam_state.position;
        let cam_fwd = cam_state.forward();
        let cam_right = cam_state.right();
        let cam_up = cam_state.up_vec();

        let (player_foot_pos, player_focus) = if has_active_char {
            let foot = self.character_foot_pivot(self.active_character);
            (foot, foot + Vec3::Y * 1.15)
        } else {
            (cam_state.target - Vec3::Y * 1.15, cam_state.target)
        };
        let ground_y_cutoff = player_foot_pos.y + 0.18;

        let sight_vec = player_focus - cam_pos;
        let seg_len = sight_vec.length();
        let sight_dir = if seg_len > 1e-4 {
            sight_vec / seg_len
        } else {
            cam_fwd
        };
        let max_sight_t = (seg_len - 0.45).max(0.0);
        let r_off = cam_comp.sightline_cull_radius * 0.6;
        let sight_rays = [
            Ray::new(cam_pos, sight_dir),
            Ray::new(cam_pos + cam_right * r_off, sight_dir),
            Ray::new(cam_pos - cam_right * r_off, sight_dir),
            Ray::new(cam_pos + cam_up * r_off, sight_dir),
            Ray::new(cam_pos - cam_up * r_off, sight_dir),
        ];

        let mut next_culled = HashSet::new();
        for (&eid, node) in self.scene.nodes() {
            if excluded.contains(&eid) || !self.scene.is_effectively_enabled(eid) {
                continue;
            }
            let Some(mr) = node.mesh_renderer else {
                continue;
            };
            let mesh_id = mr.dynamic_mesh.unwrap_or(mr.mesh_id);
            let Some(mesh) = self.scene.get_mesh(mesh_id) else {
                continue;
            };
            if !mesh.aabb.is_valid() {
                continue;
            }

            let world_aabb = mesh.aabb.transform(node.world_matrix);
            if !world_aabb.is_valid() || world_aabb.max.y <= ground_y_cutoff {
                continue;
            }

            let was_culled = self.camera_culled_entities.contains(&eid);
            let near_r = cam_comp.near_cull_distance + if was_culled { 0.20 } else { 0.0 };
            let sight_r = cam_comp.sightline_cull_radius + if was_culled { 0.12 } else { 0.0 };

            // Condition A: geometry very close to camera lens.
            let closest = cam_pos.clamp(world_aabb.min, world_aabb.max);
            let dist_to_cam = cam_pos.distance(closest);
            let cond_near = dist_to_cam < near_r && (closest - cam_pos).dot(cam_fwd) > -0.35;

            // Condition B: geometry obstructing sightline between camera and character.
            let mut cond_sight = false;
            if !cond_near && max_sight_t > 0.05 {
                let expanded = Aabb {
                    min: world_aabb.min - Vec3::splat(sight_r),
                    max: world_aabb.max + Vec3::splat(sight_r),
                };
                if ray_aabb_hit(cam_pos, sight_dir, expanded, max_sight_t).is_some() {
                    let inv_world = node.world_matrix.inverse();
                    if inv_world.is_finite() {
                        'ray_loop: for sray in &sight_rays {
                            let local_o = inv_world.transform_point3(sray.origin);
                            let local_d = inv_world.transform_vector3(sray.dir);
                            if ray_aabb_hit(local_o, local_d, mesh.aabb, max_sight_t).is_none() {
                                continue;
                            }
                            for tri in mesh.indices.as_chunks::<3>().0 {
                                let v0 = Vec3::from(mesh.vertices[tri[0] as usize].position);
                                let v1 = Vec3::from(mesh.vertices[tri[1] as usize].position);
                                let v2 = Vec3::from(mesh.vertices[tri[2] as usize].position);
                                if ray_triangle_two_sided(local_o, local_d, v0, v1, v2, max_sight_t)
                                    .is_some()
                                {
                                    cond_sight = true;
                                    break 'ray_loop;
                                }
                            }
                        }
                    }
                }
            }

            if cond_near || cond_sight {
                next_culled.insert(eid);
                if let Some(fur_id) = node.fur.as_ref().and_then(|f| f.fur_child_entity) {
                    next_culled.insert(fur_id);
                }
            }
        }

        self.camera_culled_entities = next_culled;
    }

    /// Universal editor ray picking: tests all enabled mesh triangles (even without physics
    /// colliders), non-mesh helper nodes (cameras, lights, audio emitters), and collider-only bodies.
    pub fn pick_entity_from_ray(
        &self,
        ray: Ray,
        max_dist: f32,
    ) -> Option<(EntityId, Vec3, f32)> {
        let dir_len = ray.dir.length();
        if !dir_len.is_finite() || dir_len <= 1e-6 || max_dist <= 0.0 {
            return None;
        }
        let dir = ray.dir / dir_len;
        let norm_ray = Ray::new(ray.origin, dir);
        let mut best: Option<(EntityId, Vec3, f32)> = None;
        let mut best_t = max_dist;

        // 1. Triangle-accurate picking across all effectively enabled meshes.
        for (&eid, node) in self.scene.nodes() {
            if !self.scene.is_effectively_enabled(eid) {
                continue;
            }
            let Some(mr) = node.mesh_renderer else {
                continue;
            };
            let mesh_id = mr.dynamic_mesh.unwrap_or(mr.mesh_id);
            let Some(mesh) = self.scene.get_mesh(mesh_id) else {
                continue;
            };
            let inv_world = node.world_matrix.inverse();
            if !inv_world.is_finite() {
                continue;
            }
            let local_o = inv_world.transform_point3(norm_ray.origin);
            let local_d = inv_world.transform_vector3(norm_ray.dir);
            if mesh.aabb.is_valid() && ray_aabb_hit(local_o, local_d, mesh.aabb, best_t).is_none() {
                continue;
            }
            let mut local_best = best_t;
            let mut hit_this = false;
            for tri in mesh.indices.as_chunks::<3>().0 {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= mesh.vertices.len() || i1 >= mesh.vertices.len() || i2 >= mesh.vertices.len()
                {
                    continue;
                }
                let v0 = Vec3::from(mesh.vertices[i0].position);
                let v1 = Vec3::from(mesh.vertices[i1].position);
                let v2 = Vec3::from(mesh.vertices[i2].position);
                if let Some(t) = ray_triangle_two_sided(local_o, local_d, v0, v1, v2, local_best) {
                    local_best = t;
                    hit_this = true;
                }
            }
            if hit_this && local_best < best_t {
                best_t = local_best;
                best = Some((eid, norm_ray.origin + dir * best_t, best_t));
            }
        }

        // 2. Adaptive pick spheres for non-mesh helper objects (cameras, lights, audio emitters).
        for (&eid, node) in self.scene.nodes() {
            if !self.scene.is_effectively_enabled(eid) || node.mesh_renderer.is_some() {
                continue;
            }
            if node.camera.is_none() && node.light.is_none() && node.audio.is_none() {
                continue;
            }
            let center = node.world_matrix.w_axis.truncate();
            let radius = (center.distance(norm_ray.origin) * 0.038).clamp(0.28, 1.15);
            if let Some(t) = ray_sphere_hit(norm_ray.origin, dir, center, radius, best_t) {
                best_t = t;
                best = Some((eid, norm_ray.origin + dir * best_t, best_t));
            }
        }

        // 3. Physics fallback for collider-only entities (no MeshRenderer).
        if let Some((eid, hit_p, dist)) = self.physics.raycast_pick_entity(norm_ray, best_t) {
            if dist < best_t
                && self
                    .scene
                    .get(eid)
                    .is_some_and(|n| n.mesh_renderer.is_none())
            {
                best = Some((eid, hit_p, dist));
            }
        }

        best
    }

    /// Enters Play Mode, snapshotting the Editor scene for clean restoration on Stop.
    pub fn enter_play_mode(&mut self) {
        if self.play_mode {
            return;
        }
        self.editor_viewport_mode_backup = self.render_config.viewport_mode;
        self.render_config.viewport_mode = ViewportRenderMode::PathTracer;
        self.fur_runtime.clear();
        self.camera_culled_entities.clear();
        self.saved_editor_snapshot = self.scene.to_json_string().ok();
        self.saved_platformer_backup = self.platformer.clone();
        self.play_mode = true;
        self.paused = false;
        self.time_sec = 0.0;
        self.scripts.reset();
        self.anim_controllers.clear();
        self.last_collision_sfx_time.clear();
        self.script_hud_line1 = None;
        self.script_hud_line2 = None;
        self.script_banner = None;
        self.script_projectiles.clear();
        self.spawn_counter = 0;
        self.physics = PhysicsWorld::new();
        self.physics.sync_from_scene(&self.scene);
        self.was_character_grounded = true;
        if self.main_camera_entity().is_some() {
            let active_id = self.active_character;
            let (cam_fwd_xz, cam_right_xz) = self.play_camera_movement_basis();
            let foot_pos = (self.scene.get(active_id).is_some())
                .then(|| self.character_foot_pivot(active_id));
            let cam_ctx = ScriptFrameContext {
                active_character: (self.scene.get(active_id).is_some()).then_some(active_id),
                cam_fwd_xz,
                cam_right_xz,
                player_foot_pos: foot_pos,
                player_vel_y: 0.0,
                player_grounded: true,
            };
            let empty_input = InputState::new();
            let cam_cmds = self.scripts.tick_filtered(
                &self.scene,
                &empty_input,
                0.0,
                0.0,
                &cam_ctx,
                &mut self.console,
                |n| n.camera.is_some(),
            );
            let _ = ScriptRuntime::apply_scene_commands(&cam_cmds, &mut self.scene, &mut self.console);
            self.scene.propagate_transforms();
            self.update_camera_occlusion_culling();
        } else {
            self.snap_third_person_camera();
        }
        self.cursor_grab_requested = true;
        self.console.info("Engine", "Modo Play iniciado (Path Tracer ativo).");
    }

    /// Stops Play Mode and restores the pre-Play editor snapshot.
    pub fn exit_play_mode(&mut self) {
        if !self.play_mode {
            return;
        }
        self.play_mode = false;
        self.paused = false;
        self.cursor_grab_requested = false;
        self.input.set_cursor_locked(false);
        self.render_config.viewport_mode = ViewportRenderMode::Raster;
        self.fur_runtime.clear();
        self.camera_culled_entities.clear();

        if let Some(snapshot) = self.saved_editor_snapshot.take() {
            if let Ok(restored) = SceneGraph::from_json_string(&snapshot) {
                self.scene = restored;
                self.scene.propagate_transforms();
                self.scene.sync_prev_transforms();
                if let Some(active) = characters::active_character_entity(&self.scene) {
                    self.active_character = active;
                }
                self.select_entity(self.selected_entity);
            }
        }
        if let Some(backup) = self.saved_platformer_backup.take() {
            self.platformer = Some(backup);
        }

        self.scripts.reset();
        self.anim_controllers.clear();
        self.last_collision_sfx_time.clear();
        self.script_hud_line1 = None;
        self.script_hud_line2 = None;
        self.script_banner = None;
        self.script_projectiles.clear();
        self.spawn_counter = 0;
        self.physics = PhysicsWorld::new();
        self.physics.sync_from_scene(&self.scene);
        self.audio.stop_all();
        self.scene_needs_full_rebuild = true;
        self.console
            .info("Engine", "Modo Play encerrado; cena do editor restaurada.");
    }

    /// Toggles between Editor Mode and Play Mode (`F5`).
    pub fn toggle_play_mode(&mut self) {
        if self.play_mode {
            self.exit_play_mode();
        } else {
            self.enter_play_mode();
        }
    }

    /// Toggles viewport rendering between fast Editor Rasterization and full Path Tracer (`F6`).
    pub fn toggle_viewport_mode(&mut self) {
        self.render_config.viewport_mode = match self.render_config.viewport_mode {
            ViewportRenderMode::Raster => ViewportRenderMode::PathTracer,
            ViewportRenderMode::PathTracer => ViewportRenderMode::Raster,
        };
        if !self.play_mode {
            self.editor_viewport_mode_backup = self.render_config.viewport_mode;
        }
        self.console.info(
            "Render",
            format!(
                "Modo de viewport alterado para: {}",
                self.render_config.viewport_mode.display_name()
            ),
        );
    }

    /// Marks `mesh_id` dirty for incremental GPU BLAS refit & vertex upload.
    pub fn mark_mesh_dirty(&mut self, mesh_id: MeshId) {
        if !self.dirty_meshes.contains(&mesh_id) {
            self.dirty_meshes.push(mesh_id);
        }
    }

    fn mark_subtree_dynamic_meshes_dirty(&mut self, root: EntityId) {
        let mut ids = vec![root];
        ids.extend(self.scene.descendants(root));
        for id in ids {
            if let Some(dyn_id) = self
                .scene
                .get(id)
                .and_then(|n| n.mesh_renderer)
                .and_then(|mr| mr.dynamic_mesh)
            {
                self.mark_mesh_dirty(dyn_id);
            }
        }
    }

    /// Advances one frame of simulation (Play Mode) or editor interaction (Editor Mode).
    pub fn step_simulation(&mut self, dt: f32) {
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.05)
        } else {
            0.0
        };

        if self.play_mode {
            if self.input.is_key_just_pressed(KeyCode::Escape) {
                self.cursor_grab_requested = false;
                self.input.set_cursor_locked(false);
            }
            if !self.paused {
                self.step_play_mode(dt);
            } else {
                let cam = self.current_camera_state();
                self.audio.set_listener(ListenerState::from_camera(&cam));
            }
        } else {
            self.editor_time_sec += dt;
            self.render_config.viewport_mode = ViewportRenderMode::Raster;
            self.step_editor_animations(dt);
            crate::fur::step_fur_system(self, dt);
            self.physics.sync_from_scene(&self.scene);
            let cam = self.current_camera_state();
            self.audio.set_listener(ListenerState::from_camera(&cam));
        }
    }

    fn step_editor_animations(&mut self, dt: f32) {
        let mut anim_entities: Vec<EntityId> = self
            .scene
            .nodes()
            .iter()
            .filter_map(|(&id, n)| {
                if n.animator.as_ref().is_some_and(|a| a.playing)
                    && self.scene.is_effectively_enabled(id)
                {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        anim_entities.sort_unstable();

        for eid in anim_entities {
            if let Some((duration, looping)) = self.scene.get(eid).and_then(|n| {
                let a = n.animator.as_ref()?;
                let cid = *a.clip_ids.get(a.current_clip)?;
                let c = self.scene.get_clip(cid)?;
                Some((c.duration, c.looping))
            }) {
                if let Some(anim) = self.scene.get_mut(eid).and_then(|n| n.animator.as_mut()) {
                    anim.time += dt * anim.speed.max(0.0);
                    if duration > 0.0 {
                        if looping {
                            anim.time = anim.time.rem_euclid(duration);
                        } else if anim.time >= duration {
                            anim.time = duration;
                            anim.playing = false;
                        }
                    }
                }
                evaluate_and_apply_animator(&mut self.scene, eid);
                self.mark_subtree_dynamic_meshes_dirty(eid);
            }
        }
    }

    fn step_play_mode(&mut self, dt: f32) {
        self.time_sec += dt;

        if self.input.is_key_just_pressed(KeyCode::Tab) {
            self.cycle_active_character();
        }

        self.physics.sync_from_scene(&self.scene);

        let active_id = self.active_character;
        let (cam_fwd_xz, cam_right_xz) = self.play_camera_movement_basis();
        let foot_pos_pre = self.character_foot_pivot(active_id);
        let active_vy = self
            .physics
            .character_states
            .get(&active_id)
            .map(|s| s.vertical_velocity)
            .unwrap_or(0.0);
        let active_grounded = self
            .physics
            .character_states
            .get(&active_id)
            .map(|s| s.grounded)
            .unwrap_or(self.was_character_grounded);

        // Step rigid bodies and collect collisions.
        let pairs = self.physics.step(&mut self.scene, dt);
        let mut script_cmds: Vec<ScriptCommand> = Vec::new();
        for pair in pairs {
            if pair.impulse <= 1.5 {
                continue;
            }
            let key = if pair.entity_a <= pair.entity_b {
                (pair.entity_a, pair.entity_b)
            } else {
                (pair.entity_b, pair.entity_a)
            };
            let last_t = self.last_collision_sfx_time.get(&key).copied().unwrap_or(-10.0);
            if self.time_sec - last_t < 0.35 {
                continue;
            }
            self.last_collision_sfx_time.insert(key, self.time_sec);

            let pos_a = self.scene.world_position(pair.entity_a);
            let pos_b = self.scene.world_position(pair.entity_b);
            let hit_pos = 0.5 * (pos_a + pos_b);
            let hit_vol = (pair.impulse / 18.0).clamp(0.2, 0.85);
            self.audio
                .play_3d("physics_hit", hit_pos, hit_vol, 1.0, false, 1.5, 28.0);

            let name_a = self
                .scene
                .get(pair.entity_a)
                .map(|n| n.name.clone())
                .unwrap_or_default();
            let name_b = self
                .scene
                .get(pair.entity_b)
                .map(|n| n.name.clone())
                .unwrap_or_default();

            if self
                .scene
                .get(pair.entity_a)
                .and_then(|n| n.script.as_ref())
                .is_some_and(|s| s.enabled)
            {
                script_cmds.extend(self.scripts.dispatch_collision(
                    pair.entity_a,
                    &name_b,
                    pair.impulse,
                    &mut self.console,
                ));
            }
            if self
                .scene
                .get(pair.entity_b)
                .and_then(|n| n.script.as_ref())
                .is_some_and(|s| s.enabled)
            {
                script_cmds.extend(self.scripts.dispatch_collision(
                    pair.entity_b,
                    &name_a,
                    pair.impulse,
                    &mut self.console,
                ));
            }
        }

        // Pass 1: execute all non-camera Rhai scripts (100% script-driven gameplay).
        let frame_ctx = ScriptFrameContext {
            active_character: Some(active_id),
            cam_fwd_xz,
            cam_right_xz,
            player_foot_pos: Some(foot_pos_pre),
            player_vel_y: active_vy,
            player_grounded: active_grounded,
        };
        script_cmds.extend(self.scripts.tick_filtered(
            &self.scene,
            &self.input,
            self.time_sec,
            dt,
            &frame_ctx,
            &mut self.console,
            |n| n.camera.is_none(),
        ));

        let fx = ScriptRuntime::apply_scene_commands(&script_cmds, &mut self.scene, &mut self.console);
        if fx.reload_scene {
            self.exit_play_mode();
            self.enter_play_mode();
            return;
        }
        if fx.needs_full_rebuild {
            self.scene_needs_full_rebuild = true;
        }
        if let Some((l1, l2)) = fx.hud_text {
            self.script_hud_line1 = Some(l1);
            self.script_hud_line2 = Some(l2);
        }
        if let Some(banner_opt) = fx.banner {
            self.script_banner = banner_opt;
        }
        for (eid, vy) in fx.force_vertical_vels {
            if let Some(st) = self.physics.character_states.get_mut(&eid) {
                st.vertical_velocity = vy;
            }
        }
        for (eid, pos) in fx.teleports {
            if let Some(n) = self.scene.get_mut(eid) {
                n.local_transform.position = pos;
            }
            self.scene.propagate_transforms();
            self.physics.sync_from_scene(&self.scene);
        }
        for req in fx.spawns {
            self.spawn_counter += 1;
            let mat_id = self.scene.add_material(DisneyMaterial {
                name: format!("Mat_{}_{}", req.kind, self.spawn_counter),
                base_color: req.color,
                roughness: 0.25,
                metallic: if req.kind.contains("cat") { 0.7 } else { 0.1 },
                emission: req.color,
                emission_strength: if req.kind.starts_with("fireball") { 7.5 } else { 2.8 },
                ..Default::default()
            });
            let mesh_id = self.scene.add_mesh(create_uv_sphere(req.radius.max(0.08), 14, 10));
            let node_name = if req.kind.starts_with("powerup_") {
                format!("PowerUp_{}_{}", req.kind, self.spawn_counter)
            } else {
                format!("Projetil_{}_{}", req.kind, self.spawn_counter)
            };
            let eid = self.scene.create_node(node_name, None);
            if let Some(n) = self.scene.get_mut(eid) {
                n.local_transform = Transform::from_position(req.pos);
                n.mesh_renderer = Some(MeshRendererComp {
                    mesh_id,
                    material_id: mat_id,
                    cast_shadows: true,
                    dynamic_mesh: None,
                });
                if req.kind.starts_with("powerup_") {
                    n.script = Some(scene::ScriptComp {
                        name: "powerup_pickup".to_string(),
                        source: include_str!("../../../examples/ColinaDoSino/assets/scripts/powerup_pickup.rhai")
                            .to_string(),
                        enabled: true,
                    });
                }
            }
            if !req.kind.starts_with("powerup_") {
                self.script_projectiles.push(ScriptProjectile {
                    entity_id: eid,
                    pos: req.pos,
                    vel: req.vel,
                    radius: req.radius.max(0.08),
                    ttl: req.ttl.max(0.2),
                });
            }
            self.scene_needs_full_rebuild = true;
        }

        // Advance generic script-spawned ballistic projectiles.
        for proj in &mut self.script_projectiles {
            proj.ttl -= dt;
            if proj.ttl <= 0.0 {
                if let Some(n) = self.scene.get_mut(proj.entity_id) {
                    if n.enabled {
                        n.enabled = false;
                        self.scene_needs_full_rebuild = true;
                    }
                }
                continue;
            }
            proj.vel.y -= 18.0 * dt;
            proj.pos += proj.vel * dt;
            if let Some((_eid, hit_p, _dist)) = self.physics.raycast_pick_entity(
                engine_core::Ray::new(proj.pos + Vec3::Y * 0.25, Vec3::NEG_Y),
                proj.radius + 0.35,
            ) {
                if proj.pos.y - proj.radius <= hit_p.y && proj.vel.y < 0.0 {
                    proj.pos.y = hit_p.y + proj.radius;
                    proj.vel.y = 6.2;
                }
            } else if proj.pos.y - proj.radius < 0.0 && proj.vel.y < 0.0 {
                proj.pos.y = proj.radius;
                proj.vel.y = 6.2;
            }
            if let Some(n) = self.scene.get_mut(proj.entity_id) {
                n.local_transform.position = proj.pos;
            }
        }
        self.script_projectiles.retain(|p| p.ttl > 0.0);

        // Apply character motions requested by character scripts.
        let mut driven_entities: HashSet<EntityId> = HashSet::new();
        for motion in fx.char_motions {
            driven_entities.insert(motion.entity);
            let prev_grounded = self
                .physics
                .character_states
                .get(&motion.entity)
                .map(|s| s.grounded)
                .unwrap_or(self.was_character_grounded);

            let move_res = self.physics.move_character(
                &mut self.scene,
                motion.entity,
                motion.vel_xz,
                motion.jump,
                dt,
            );

            if motion.face_move && motion.vel_xz.length_squared() > 1e-4 {
                let dir = motion.vel_xz.normalize();
                let target_yaw = (-dir.x).atan2(-dir.z);
                let target_rot = Quat::from_rotation_y(target_yaw);
                let turn_t = 1.0 - (-12.0 * dt).exp();
                if let Some(node) = self.scene.get_mut(motion.entity) {
                    node.local_transform.rotation = node
                        .local_transform
                        .rotation
                        .slerp(target_rot, turn_t)
                        .normalize();
                }
            }

            let foot_pos = self.character_foot_pivot(motion.entity);
            if prev_grounded && !move_res.grounded && motion.jump {
                self.audio
                    .play_3d("jump", foot_pos, 0.72, 1.0, false, 1.5, 25.0);
            }
            if move_res.landed_impact > 1.5 {
                let land_vol = (move_res.landed_impact / 10.0).clamp(0.25, 0.9);
                self.audio
                    .play_3d("land", foot_pos, land_vol, 1.0, false, 1.5, 25.0);
            }
            if motion.entity == active_id {
                self.was_character_grounded = move_res.grounded;
            }

            let vertical_vel = self
                .physics
                .character_states
                .get(&motion.entity)
                .map(|s| s.vertical_velocity)
                .unwrap_or(0.0);

            let mut ctrl = self
                .anim_controllers
                .remove(&motion.entity)
                .unwrap_or_default();
            let footstep = update_character_animation(
                &mut self.scene,
                motion.entity,
                move_res.speed,
                move_res.grounded,
                vertical_vel,
                &mut ctrl,
                dt,
            );
            self.anim_controllers.insert(motion.entity, ctrl);

            if footstep {
                let is_aegis = self
                    .scene
                    .get(motion.entity)
                    .and_then(|n| n.character.as_ref())
                    .is_some_and(|c| c.character_id == "aegis");
                let clip = if is_aegis {
                    "footstep_metal"
                } else {
                    "footstep_stone"
                };
                let pitch = 0.94 + ((self.time_sec * 17.3).sin().abs()) * 0.12;
                self.audio
                    .play_3d(clip, foot_pos, 0.58, pitch, false, 1.2, 22.0);
            }

            self.mark_subtree_dynamic_meshes_dirty(motion.entity);
        }

        // Advance idle/ambient animations on all other animated entities not driven by a character motion this frame.
        let mut other_animated: Vec<EntityId> = self
            .scene
            .nodes()
            .iter()
            .filter_map(|(&id, node)| {
                if !driven_entities.contains(&id)
                    && node.animator.is_some()
                    && self.scene.is_effectively_enabled(id)
                {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        other_animated.sort_unstable();

        for eid in other_animated {
            if let Some(clip_info) = self.scene.get(eid).and_then(|n| {
                let a = n.animator.as_ref()?;
                let cid = *a.clip_ids.get(a.current_clip)?;
                let c = self.scene.get_clip(cid)?;
                Some((c.duration, c.looping))
            }) {
                if let Some(anim) = self.scene.get_mut(eid).and_then(|n| n.animator.as_mut()) {
                    if anim.playing {
                        anim.time += dt * anim.speed.max(0.0);
                        if clip_info.0 > 0.0 {
                            anim.time = if clip_info.1 {
                                anim.time.rem_euclid(clip_info.0)
                            } else {
                                anim.time.clamp(0.0, clip_info.0)
                            };
                        }
                    }
                }
            }
            evaluate_and_apply_animator(&mut self.scene, eid);
            self.mark_subtree_dynamic_meshes_dirty(eid);
        }

        for (eid, imp) in fx.impulses {
            self.physics.apply_impulse(eid, imp);
        }
        for (eid, clip, vol, spatial) in fx.sounds {
            if spatial {
                let pos = self.scene.world_position(eid);
                self.audio
                    .play_3d(&clip, pos, vol, 1.0, false, 1.5, 30.0);
            } else {
                self.audio.play_2d(&clip, vol, 1.0, false);
            }
        }

        crate::fur::step_fur_system(self, dt);
        self.scene.propagate_transforms();

        // Pass 2: execute camera scripts using post-movement player position, then occlusion culling.
        if self.main_camera_entity().is_some() {
            let post_foot = (self.scene.get(active_id).is_some())
                .then(|| self.character_foot_pivot(active_id));
            let post_vy = self
                .physics
                .character_states
                .get(&active_id)
                .map(|s| s.vertical_velocity)
                .unwrap_or(0.0);
            let post_grounded = self
                .physics
                .character_states
                .get(&active_id)
                .map(|s| s.grounded)
                .unwrap_or(self.was_character_grounded);
            let (cur_fwd_xz, cur_right_xz) = self.play_camera_movement_basis();
            let cam_ctx = ScriptFrameContext {
                active_character: (self.scene.get(active_id).is_some()).then_some(active_id),
                cam_fwd_xz: cur_fwd_xz,
                cam_right_xz: cur_right_xz,
                player_foot_pos: post_foot,
                player_vel_y: post_vy,
                player_grounded: post_grounded,
            };
            let cam_cmds = self.scripts.tick_filtered(
                &self.scene,
                &self.input,
                self.time_sec,
                dt,
                &cam_ctx,
                &mut self.console,
                |n| n.camera.is_some(),
            );
            let _ = ScriptRuntime::apply_scene_commands(&cam_cmds, &mut self.scene, &mut self.console);
            self.scene.propagate_transforms();
            self.update_camera_occlusion_culling();
        } else {
            let pivot = self.character_foot_pivot(active_id);
            self.third_person_camera.aspect = self.viewport_aspect;
            let _ = self.third_person_camera.update(
                pivot,
                &self.input,
                dt,
                |p, d| self.physics.raycast_camera_spring_arm(p, d, Some(active_id), 0.18),
            );
            self.camera_culled_entities.clear();
        }

        let cam_state = self.current_camera_state();
        self.audio
            .set_listener(ListenerState::from_camera(&cam_state));
        self.audio.sync_scene(&self.scene);
    }

    /// Returns the active [`CameraState`] for rendering based on `play_mode`.
    pub fn current_camera_state(&self) -> CameraState {
        if self.play_mode {
            if let Some(cam_id) = self.main_camera_entity() {
                if let Some(node) = self.scene.get(cam_id) {
                    if let Some(cam) = node.camera.as_ref() {
                        let pos = node.world_matrix.w_axis.truncate();
                        let fwd = node
                            .world_matrix
                            .transform_vector3(Vec3::NEG_Z)
                            .normalize_or(Vec3::NEG_Z);
                        let target = cam
                            .look_target
                            .map(Vec3::from)
                            .filter(|t| (*t - pos).length_squared() > 1e-6)
                            .unwrap_or_else(|| pos + fwd * 5.0);
                        let near = cam.near.max(1e-5);
                        return CameraState {
                            position: pos,
                            target,
                            up: Vec3::Y,
                            fov_y_rad: cam.fov_y_deg.clamp(15.0, 120.0).to_radians(),
                            aspect: self.viewport_aspect.max(1e-4),
                            near,
                            far: cam.far.max(near + 1.0),
                        };
                    }
                }
            }
            if self.scene.get(self.active_character).is_some() {
                return CameraState {
                    position: self.third_person_camera.current_pos,
                    target: self.third_person_camera.current_target,
                    up: Vec3::Y,
                    fov_y_rad: self.third_person_camera.current_fov_deg.to_radians(),
                    aspect: self.viewport_aspect.max(1e-4),
                    near: self.third_person_camera.near.max(1e-5),
                    far: self
                        .third_person_camera
                        .far
                        .max(self.third_person_camera.near + 1.0),
                };
            }
        }
        self.editor_camera.to_camera_state(self.viewport_aspect)
    }

    /// Spawns a new primitive or light entity in front of the editor camera and selects it.
    pub fn spawn_primitive(&mut self, kind: SpawnPrimitiveKind) -> EntityId {
        let forward = self.editor_camera.forward();
        let spawn_pos = self.editor_camera.position + forward * 3.5;

        let (name, id) = match kind {
            SpawnPrimitiveKind::Cube => {
                let mesh_id = self.scene.add_mesh(create_cube(1.0));
                let mat_id = self
                    .scene
                    .add_material(DisneyMaterial::clearcoat_paint([0.22, 0.56, 0.88]));
                let id = self.scene.create_node("Novo_Cubo", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(spawn_pos);
                    n.mesh_renderer = Some(MeshRendererComp {
                        mesh_id,
                        material_id: mat_id,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                    n.physics = Some(PhysicsComp {
                        body_kind: BodyKind::Dynamic,
                        shape: ColliderShape::Box {
                            half_extents: [0.5, 0.5, 0.5],
                        },
                        mass: 2.0,
                        friction: 0.5,
                        restitution: 0.2,
                    });
                }
                ("Novo_Cubo", id)
            }
            SpawnPrimitiveKind::Sphere => {
                let mesh_id = self.scene.add_mesh(create_uv_sphere(0.5, 28, 20));
                let mat_id = self.scene.add_material(DisneyMaterial::gold());
                let id = self.scene.create_node("Nova_Esfera", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(spawn_pos);
                    n.mesh_renderer = Some(MeshRendererComp {
                        mesh_id,
                        material_id: mat_id,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                    n.physics = Some(PhysicsComp {
                        body_kind: BodyKind::Dynamic,
                        shape: ColliderShape::Sphere { radius: 0.5 },
                        mass: 2.0,
                        friction: 0.4,
                        restitution: 0.4,
                    });
                }
                ("Nova_Esfera", id)
            }
            SpawnPrimitiveKind::Capsule => {
                let mesh_id = self.scene.add_mesh(create_capsule(0.35, 0.5, 24, 10));
                let mat_id = self.scene.add_material(DisneyMaterial::subsurface_jade());
                let id = self.scene.create_node("Nova_Capsula", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(spawn_pos);
                    n.mesh_renderer = Some(MeshRendererComp {
                        mesh_id,
                        material_id: mat_id,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                    n.physics = Some(PhysicsComp {
                        body_kind: BodyKind::Dynamic,
                        shape: ColliderShape::Capsule {
                            half_height: 0.5,
                            radius: 0.35,
                        },
                        mass: 2.0,
                        friction: 0.5,
                        restitution: 0.1,
                    });
                }
                ("Nova_Capsula", id)
            }
            SpawnPrimitiveKind::Plane => {
                let mesh_id = self.scene.add_mesh(create_plane(4.0, 4.0, 4));
                let mat_id = self.scene.add_material(DisneyMaterial::stone_marble());
                let id = self.scene.create_node("Novo_Plano", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(Vec3::new(spawn_pos.x, 0.01, spawn_pos.z));
                    n.mesh_renderer = Some(MeshRendererComp {
                        mesh_id,
                        material_id: mat_id,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                    n.physics = Some(PhysicsComp {
                        body_kind: BodyKind::Static,
                        shape: ColliderShape::Box {
                            half_extents: [2.0, 0.05, 2.0],
                        },
                        ..Default::default()
                    });
                }
                ("Novo_Plano", id)
            }
            SpawnPrimitiveKind::PointLight => {
                let id = self.scene.create_node("Nova_Luz_Pontual", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(spawn_pos);
                    n.light = Some(LightData {
                        kind: LightKind::Point,
                        color: [1.0, 0.92, 0.80],
                        intensity: 12.0,
                        range: 18.0,
                        inner_cone: 0.3,
                        outer_cone: 0.6,
                    });
                }
                ("Nova_Luz_Pontual", id)
            }
            SpawnPrimitiveKind::AreaLight => {
                let id = self.scene.create_node("Nova_Luz_Area", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_trs(
                        spawn_pos,
                        Quat::from_rotation_x(-0.8),
                        Vec3::ONE,
                    );
                    n.light = Some(LightData {
                        kind: LightKind::AreaQuad {
                            width: 2.0,
                            height: 2.0,
                        },
                        color: [0.95, 0.97, 1.0],
                        intensity: 14.0,
                        range: 24.0,
                        inner_cone: 0.3,
                        outer_cone: 0.6,
                    });
                }
                ("Nova_Luz_Area", id)
            }
            SpawnPrimitiveKind::DirectionalLight => {
                let id = self.scene.create_node("Nova_Luz_Direcional", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_trs(
                        spawn_pos,
                        Quat::from_euler(glam::EulerRot::YXZ, 0.5, -0.8, 0.0),
                        Vec3::ONE,
                    );
                    n.light = Some(LightData {
                        kind: LightKind::Directional,
                        color: [1.0, 0.96, 0.90],
                        intensity: 3.5,
                        range: 100.0,
                        inner_cone: 0.3,
                        outer_cone: 0.6,
                    });
                }
                ("Nova_Luz_Direcional", id)
            }
            SpawnPrimitiveKind::AudioEmitter => {
                let id = self.scene.create_node("Novo_Emissor_Audio", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(spawn_pos);
                    n.audio = Some(AudioComp {
                        clip_name: "chime".to_string(),
                        volume: 0.7,
                        pitch: 1.0,
                        looping: false,
                        spatial_3d: true,
                        min_distance: 1.5,
                        max_distance: 25.0,
                        playing: true,
                    });
                }
                ("Novo_Emissor_Audio", id)
            }
            SpawnPrimitiveKind::Camera => {
                let has_main = self.main_camera_entity().is_some();
                let cam_name = if has_main {
                    "Nova_Camera"
                } else {
                    "Camera_Principal"
                };
                let id = self.scene.create_node(cam_name, None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(spawn_pos);
                    n.camera = Some(CameraComp {
                        is_main: !has_main,
                        ..Default::default()
                    });
                    n.script = Some(scene::ScriptComp {
                        name: "third_person_camera".to_string(),
                        source: include_str!(
                            "../../../examples/ColinaDoSino/assets/scripts/third_person_camera.rhai"
                        )
                        .to_string(),
                        enabled: true,
                    });
                }
                (cam_name, id)
            }
            SpawnPrimitiveKind::Empty => {
                let id = self.scene.create_node("Objeto_Vazio", None);
                if let Some(n) = self.scene.get_mut(id) {
                    n.local_transform = Transform::from_position(spawn_pos);
                }
                ("Objeto_Vazio", id)
            }
        };

        self.scene.propagate_transforms();
        self.scene.sync_prev_transforms();
        self.physics.sync_from_scene(&self.scene);
        self.scene_needs_full_rebuild = true;
        self.select_entity(Some(id));
        self.console.info("Cena", format!("Criado '{name}' ({id:?})."));
        id
    }

    /// Imports a `.fbx`, `.glb`, or `.gltf` 3D model (with skeletons & animations) into the
    /// scene in front of the camera and selects it.
    pub fn import_model_file(&mut self, path: &Path) -> Result<EntityId, String> {
        let is_fbx = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("fbx"));
        let root_id = if is_fbx {
            import_fbx_into_scene(path, &mut self.scene)?
        } else {
            import_gltf_into_scene(path, &mut self.scene, None)?
        };
        let spawn_pos = self.editor_camera.position + self.editor_camera.forward() * 3.5;
        if let Some(node) = self.scene.get_mut(root_id) {
            node.local_transform.position = Vec3::new(spawn_pos.x, spawn_pos.y.max(0.2), spawn_pos.z);
        }

        // Ensure any skinned submesh has a writable dynamic_mesh and evaluate initial pose immediately.
        let mut subtree = vec![root_id];
        subtree.extend(self.scene.descendants(root_id));
        for eid in subtree {
            if let Some(mr) = self.scene.get(eid).and_then(|n| n.mesh_renderer) {
                if mr.dynamic_mesh.is_none() {
                    if let Some(clone_m) = self
                        .scene
                        .get_mesh(mr.mesh_id)
                        .filter(|m| m.skin.is_some())
                        .cloned()
                    {
                        let dyn_id = self.scene.add_mesh(clone_m);
                        if let Some(m_mut) = self
                            .scene
                            .get_mut(eid)
                            .and_then(|n| n.mesh_renderer.as_mut())
                        {
                            m_mut.dynamic_mesh = Some(dyn_id);
                        }
                    }
                }
            }
            if self.scene.get(eid).is_some_and(|n| n.animator.is_some()) {
                evaluate_and_apply_animator(&mut self.scene, eid);
            }
        }

        self.scene.propagate_transforms();
        self.scene.sync_prev_transforms();
        self.physics.sync_from_scene(&self.scene);
        self.scene_needs_full_rebuild = true;
        self.select_entity(Some(root_id));
        self.console.info(
            if is_fbx { "FBX" } else { "glTF" },
            format!("Modelo importado com sucesso: {}", path.display()),
        );
        Ok(root_id)
    }

    /// Backwards-compatible alias for [`Self::import_model_file`].
    pub fn import_gltf_file(&mut self, path: &Path) -> Result<EntityId, String> {
        self.import_model_file(path)
    }

    /// Saves `entity` (and its subtree) into `dir/<Name>.prefab.json` as a reusable Prefab asset.
    pub fn save_entity_as_prefab(
        &mut self,
        entity: EntityId,
        dir: &Path,
    ) -> Result<PathBuf, String> {
        let raw_name = self
            .scene
            .get(entity)
            .map(|n| n.name.clone())
            .ok_or_else(|| "Objeto não encontrado para criar Prefab.".to_string())?;
        let sanitized: String = raw_name
            .trim()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let stem = if sanitized.is_empty() {
            "Prefab".to_string()
        } else {
            sanitized
        };
        let path = dir.join(format!("{stem}.prefab.json"));
        save_prefab_json(&mut self.scene, entity, &path)?;
        self.console.info(
            "Prefab",
            format!("Prefab '{raw_name}' salvo em '{}'.", path.display()),
        );
        Ok(path)
    }

    /// Loads a `.prefab.json` from `path` and instantiates it under `parent` at `pos` (or in front of camera).
    pub fn instantiate_prefab_file(
        &mut self,
        path: &Path,
        parent: Option<EntityId>,
        pos: Option<Vec3>,
    ) -> Result<EntityId, String> {
        let prefab = load_prefab_json(path)?;
        let spawn_pos = pos.unwrap_or_else(|| {
            if parent.is_some() {
                Vec3::ZERO
            } else {
                let p = self.editor_camera.position + self.editor_camera.forward() * 3.8;
                Vec3::new(p.x, p.y.max(0.2), p.z)
            }
        });
        let source_str = path.to_string_lossy().replace('\\', "/");
        let root_id = instantiate_prefab(
            &mut self.scene,
            &prefab,
            Some(source_str),
            parent,
            spawn_pos,
        )?;
        self.physics.sync_from_scene(&self.scene);
        self.scene_needs_full_rebuild = true;
        self.select_entity(Some(root_id));
        self.console.info(
            "Prefab",
            format!("Prefab '{}' instanciado ({:?}).", prefab.name, root_id),
        );
        Ok(root_id)
    }

    /// Smoothly frames the Editor camera onto `entity` (`F` key in Viewport / Hierarchy).
    pub fn focus_camera_on_entity(&mut self, entity: EntityId) {
        if self.scene.get(entity).is_none() {
            return;
        }
        let target_pos = self.scene.world_position(entity);
        let radius = self
            .scene
            .get(entity)
            .and_then(|n| n.mesh_renderer)
            .and_then(|mr| self.scene.get_mesh(mr.mesh_id))
            .map(|m| (m.aabb.max - m.aabb.min).length() * 0.5)
            .unwrap_or(1.5)
            .clamp(0.8, 12.0);
        let dist = (radius * 2.8).clamp(2.5, 22.0);
        let fwd = self.editor_camera.forward();
        self.editor_camera.orbit_distance = dist;
        self.editor_camera.position = target_pos - fwd * dist;
    }

    /// Saves the current [`SceneGraph`] as JSON.
    pub fn save_scene_file(&mut self, path: &Path) -> Result<(), String> {
        save_scene_json(&self.scene, path)?;
        self.active_scene_path = Some(path.to_path_buf());
        Ok(())
    }

    /// Loads a [`SceneGraph`] from JSON, resetting simulation/physics/scripts cleanly.
    pub fn load_scene_file(&mut self, path: &Path) -> Result<(), String> {
        let mut loaded = load_scene_json(path)?;
        loaded.propagate_transforms();
        loaded.sync_prev_transforms();
        characters::update_all_character_meshes(&mut loaded);

        self.play_mode = false;
        self.paused = false;
        self.cursor_grab_requested = false;
        self.saved_editor_snapshot = None;
        self.saved_platformer_backup = None;
        self.platformer = None;
        self.scene = loaded;
        self.scripts.reset();
        self.anim_controllers.clear();
        self.last_collision_sfx_time.clear();
        self.script_hud_line1 = None;
        self.script_hud_line2 = None;
        self.script_banner = None;
        self.script_projectiles.clear();
        self.spawn_counter = 0;
        self.physics = PhysicsWorld::new();
        self.physics.sync_from_scene(&self.scene);
        self.audio.stop_all();

        self.active_character = characters::active_character_entity(&self.scene)
            .or_else(|| self.character_entities().into_iter().next())
            .unwrap_or(EntityId(1));

        let first_root = self.scene.roots().first().copied();
        self.select_entity(first_root);
        self.active_scene_path = Some(path.to_path_buf());
        self.camera_culled_entities.clear();
        self.scene_needs_full_rebuild = true;
        self.console.info(
            "Cena",
            format!("Cena carregada de '{}'.", path.display()),
        );
        Ok(())
    }

    /// Loads a built-in [`ScenePreset`] (`World1_1` or `PrismaticCourtyard`).
    pub fn load_preset(&mut self, preset: ScenePreset) {
        self.play_mode = false;
        self.paused = false;
        self.cursor_grab_requested = false;
        self.saved_editor_snapshot = None;
        self.saved_platformer_backup = None;
        self.input.set_cursor_locked(false);
        self.scene_preset = preset;
        self.render_config.viewport_mode = ViewportRenderMode::Raster;

        self.scripts.reset();
        self.fur_runtime.clear();
        self.anim_controllers.clear();
        self.last_collision_sfx_time.clear();
        self.script_hud_line1 = None;
        self.script_hud_line2 = None;
        self.script_banner = None;
        self.script_projectiles.clear();
        self.spawn_counter = 0;
        self.active_scene_path = None;
        self.camera_culled_entities.clear();
        self.audio.stop_all();

        match preset {
            ScenePreset::Empty => {
                self.scene = SceneGraph::new();
                self.platformer = None;
                self.active_character = EntityId(0);
                self.select_entity(None);
                self.editor_camera.position = Vec3::new(0.0, 2.5, 7.0);
                self.editor_camera.yaw = 0.0;
                self.editor_camera.pitch = (-15.0_f32).to_radians();
            }
            ScenePreset::World1_1 => {
                let info = build_world_1_1_scene(&mut self.console);
                let plat = PlatformerState::from_world_info(&info);
                self.scene = info.scene;
                self.platformer = Some(plat.clone());
                self.saved_platformer_backup = Some(plat);
                self.active_character = info.marco_id;
                self.select_entity(Some(info.marco_id));
                self.editor_camera.position = Vec3::new(1.5, 4.1, 18.6);
                self.editor_camera.yaw = 0.08;
                self.editor_camera.pitch = (-14.0_f32).to_radians();
            }
            ScenePreset::PrismaticCourtyard => {
                let info = build_showcase_scene(&mut self.console);
                self.scene = info.scene;
                self.platformer = None;
                self.active_character = info.aegis_id;
                self.select_entity(Some(info.relic_id));
                self.editor_camera.position = Vec3::new(0.4, 2.6, 6.6);
                self.editor_camera.yaw = 0.04;
                self.editor_camera.pitch = (-13.0_f32).to_radians();
            }
            ScenePreset::DeadSpaceStation => {
                let info = crate::deadspace::build_deadspace_scene(&mut self.console);
                self.scene = info.scene;
                self.platformer = None;
                self.active_character = info.aegis_id;
                self.select_entity(Some(info.reactor_core_id));
                self.editor_camera.position = Vec3::new(0.42, 2.20, 9.40);
                self.editor_camera.yaw = 0.025;
                self.editor_camera.pitch = (-3.0_f32).to_radians();
                self.editor_camera.orbit_distance = 12.0;
            }
        }
        preset.recommended_render_lighting(&mut self.render_config);

        self.physics = PhysicsWorld::new();
        self.physics.sync_from_scene(&self.scene);
        self.snap_third_person_camera();
        self.scene_needs_full_rebuild = true;
    }

    /// Resets the current scene preset back to its initial state.
    pub fn reset_to_showcase(&mut self) {
        self.load_preset(self.scene_preset);
    }
}

/// Collects valid parent candidates for `entity` (excluding `entity` and its descendants).
pub fn valid_parent_candidates(scene: &SceneGraph, entity: EntityId) -> Vec<(EntityId, String)> {
    let excluded: HashSet<EntityId> = std::iter::once(entity)
        .chain(scene.descendants(entity))
        .collect();
    let mut out: Vec<(EntityId, String)> = scene
        .nodes()
        .iter()
        .filter_map(|(&id, node)| {
            if !excluded.contains(&id) {
                Some((id, node.name.clone()))
            } else {
                None
            }
        })
        .collect();
    out.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Slab-method ray vs AABB intersection without normalizing `dir` so `t` stays in ray units.
fn ray_aabb_hit(origin: Vec3, dir: Vec3, aabb: Aabb, max_t: f32) -> Option<f32> {
    let mut tmin = 0.0_f32;
    let mut tmax = max_t;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let mn = aabb.min[axis];
        let mx = aabb.max[axis];
        if d.abs() < 1e-8 {
            if o < mn || o > mx {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (mn - o) * inv_d;
            let mut t2 = (mx - o) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Two-sided Möller–Trumbore ray vs triangle intersection without normalizing `dir`.
fn ray_triangle_two_sided(
    origin: Vec3,
    dir: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    max_t: f32,
) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-8 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-4 && t < max_t {
        Some(t)
    } else {
        None
    }
}

/// Analytic ray vs sphere intersection assuming `dir` is normalized.
fn ray_sphere_hit(origin: Vec3, dir: Vec3, center: Vec3, radius: f32, max_t: f32) -> Option<f32> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let t0 = -b - sq;
    if t0 > 1e-4 && t0 < max_t {
        return Some(t0);
    }
    let t1 = -b + sq;
    if t1 > 1e-4 && t1 < max_t {
        return Some(t1);
    }
    None
}
