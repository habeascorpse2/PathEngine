//! Unity-Style Two-Pane Project File Manager & Asset Registry
//! (Folders on left, Icon Grid / List File Browser on right, Drag Hierarchy Entity -> Assets to create Prefabs).

use std::path::{Path, PathBuf};
use std::sync::RwLock;

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, ScrollArea,
    Sense, Slider, Stroke, TextEdit, Ui, Vec2,
};
use engine_core::{DisneyMaterial, EntityId, MaterialId, MeshId, TextureData, TextureId, Transform};
use glam::Vec3;
use scene::{MeshRendererComp, SceneGraph};

use crate::anim_editor::AnimationEditorState;
use crate::dnd::StudioDragPayload;
use crate::engine_state::EngineState;
use crate::material_editor::load_material_json;
use crate::script_editor::{attach_script_to_entity, ScriptEditorState};

static ACTIVE_PROJECT_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Sets (or clears) the currently open project root directory (`None` = blank editor).
pub fn set_active_project_dir(dir: Option<PathBuf>) {
    if let Ok(mut guard) = ACTIVE_PROJECT_DIR.write() {
        *guard = dir.map(|p| std::fs::canonicalize(&p).unwrap_or(p));
    }
}

/// Returns the currently open project root directory, or `None` when no project is open.
pub fn active_project_dir() -> Option<PathBuf> {
    ACTIVE_PROJECT_DIR.read().ok().and_then(|g| g.clone())
}

/// Returns the active project's `assets/` directory, or `None` when no project is open.
pub fn active_assets_dir() -> Option<PathBuf> {
    active_project_dir().map(|d| d.join("assets"))
}

/// Locates a bundled example project directory under `examples/<folder_name>`.
pub fn find_example_project_dir(folder_name: &str) -> Option<PathBuf> {
    let rel = format!("examples/{folder_name}");
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(&rel));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join(&rel));
            candidates.push(exe_dir.join("../../").join(&rel));
            candidates.push(exe_dir.join("../../../").join(&rel));
        }
    }
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../").join(&rel));

    for cand in candidates {
        if cand.join("assets").is_dir() {
            return Some(std::fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

/// Locates the bundled `examples/ColinaDoSino` sample project directory on disk, if present.
pub fn default_example_project_dir() -> Option<PathBuf> {
    find_example_project_dir("ColinaDoSino")
}

/// Locates the bundled `examples/EstacaoAcheron` (Dead Space sci-fi) sample project directory.
pub fn deadspace_example_project_dir() -> Option<PathBuf> {
    find_example_project_dir("EstacaoAcheron")
}

/// Returns the canonical absolute path to the active project's `assets/` folder.
pub fn project_assets_abs_dir() -> Option<PathBuf> {
    active_assets_dir().map(|dir| std::fs::canonicalize(&dir).unwrap_or(dir))
}

/// Opens `dir` in the desktop OS file explorer (e.g. `xdg-open` on Linux).
pub fn open_folder_in_file_manager(dir: &Path) {
    #[cfg(target_os = "linux")]
    let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer").arg(dir).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(dir).spawn();
}

/// Ensures standard Unity-style project subfolders exist inside `assets_root`.
pub fn ensure_project_folders_in(assets_root: &Path) {
    let _ = std::fs::create_dir_all(assets_root);
    for sub in [
        "Prefabs",
        "models",
        "Materials",
        "Textures",
        "scripts",
        "Audio",
        "Scenes",
    ] {
        let _ = std::fs::create_dir_all(assets_root.join(sub));
    }
}

/// Ensures project subfolders exist for the currently open project (no-op when blank).
pub fn ensure_project_folders() {
    if let Some(assets_root) = active_assets_dir() {
        ensure_project_folders_in(&assets_root);
    }
}

/// Asset browser category filter (also used by headless/API callers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AssetCategory {
    #[default]
    All,
    Models,
    Materials,
    Textures,
    Scripts,
    Audio,
    Skeletons,
    Scenes,
}

impl AssetCategory {
    pub fn label(&self) -> &'static str {
        match self {
            Self::All => "Todos",
            Self::Models => "Modelos",
            Self::Materials => "Materiais",
            Self::Textures => "Texturas",
            Self::Scripts => "Scripts",
            Self::Audio => "Áudio",
            Self::Skeletons => "Esqueletos",
            Self::Scenes => "Cenas",
        }
    }

    pub fn all() -> &'static [AssetCategory] {
        &[
            Self::All,
            Self::Models,
            Self::Materials,
            Self::Textures,
            Self::Scripts,
            Self::Audio,
            Self::Skeletons,
            Self::Scenes,
        ]
    }
}

/// On-disk asset classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskAssetKind {
    Prefab,
    Model,
    Material,
    Script,
    Texture,
    Audio,
    Scene,
}

impl DiskAssetKind {
    /// Classifies an asset path by filename/extension (supporting `.prefab.json` & `.mat.json`).
    pub fn from_path(path: &Path) -> Option<Self> {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())?;
        if fname.ends_with(".prefab.json") {
            return Some(Self::Prefab);
        }
        if fname.ends_with(".mat.json") {
            return Some(Self::Material);
        }
        let ext = path.extension().and_then(|e| e.to_str())?.to_ascii_lowercase();
        match ext.as_str() {
            "glb" | "gltf" | "fbx" => Some(Self::Model),
            "rhai" => Some(Self::Script),
            "png" | "jpg" | "jpeg" | "tga" | "bmp" => Some(Self::Texture),
            "wav" => Some(Self::Audio),
            "json" => Some(Self::Scene),
            _ => None,
        }
    }

    fn badge_and_color(&self) -> (&'static str, Color32) {
        match self {
            Self::Prefab => ("PREFAB", Color32::from_rgb(95, 195, 255)),
            Self::Model => ("3D GLB", Color32::from_rgb(135, 225, 185)),
            Self::Material => ("MAT", Color32::from_rgb(245, 175, 105)),
            Self::Script => ("RHAI", Color32::from_rgb(185, 165, 255)),
            Self::Texture => ("IMG", Color32::from_rgb(240, 210, 110)),
            Self::Audio => ("WAV", Color32::from_rgb(140, 230, 130)),
            Self::Scene => ("CENA", Color32::from_rgb(230, 145, 170)),
        }
    }

    fn glyph(&self) -> &'static str {
        match self {
            Self::Prefab => "◆",
            Self::Model => "▣",
            Self::Material => "●",
            Self::Script => "◈",
            Self::Texture => "⊞",
            Self::Audio => "♪",
            Self::Scene => "▤",
        }
    }
}

/// Discovered asset file inside `assets/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskAssetEntry {
    pub path: PathBuf,
    pub name: String,
    pub kind: DiskAssetKind,
    pub size_bytes: u64,
}

/// Target material texture channel for 1-click texture assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSlot {
    BaseColor,
    Normal,
    MetallicRoughness,
    Emissive,
}

/// Cross-window navigation request emitted by the Unity-style File Browser.
#[derive(Debug, Clone)]
pub enum AssetAction {
    OpenScriptFile(PathBuf),
    OpenMaterialFile(PathBuf),
    OpenAudioFile(String),
    OpenAnimationEntity(EntityId),
    OpenProjectDialog,
    NewProjectDialog,
    OpenExampleProject,
}

/// Persistent UI state for the Unity-Style Project File Browser.
#[derive(Debug, Clone)]
pub struct AssetManagerState {
    pub category: AssetCategory,
    pub search: String,
    pub disk_assets: Vec<DiskAssetEntry>,
    pub current_dir: PathBuf,
    pub selected_path: Option<PathBuf>,
    pub tile_size: f32,
    pub new_folder_name: String,
    pub new_mat_preset_idx: usize,
    pub status_message: Option<String>,
}

impl Default for AssetManagerState {
    fn default() -> Self {
        let assets_root = active_assets_dir();
        if let Some(ref root) = assets_root {
            ensure_project_folders_in(root);
        }
        Self {
            category: AssetCategory::All,
            search: String::new(),
            disk_assets: assets_root
                .as_ref()
                .map(|r| scan_assets_dir(r))
                .unwrap_or_default(),
            current_dir: assets_root.unwrap_or_default(),
            selected_path: None,
            tile_size: 76.0,
            new_folder_name: String::new(),
            new_mat_preset_idx: 0,
            status_message: None,
        }
    }
}

impl AssetManagerState {
    pub fn refresh_disk_assets(&mut self) {
        if let Some(root) = active_assets_dir() {
            ensure_project_folders_in(&root);
            self.disk_assets = scan_assets_dir(&root);
            if !self.current_dir.starts_with(&root) || !self.current_dir.exists() {
                self.current_dir = root;
            }
        } else {
            self.disk_assets.clear();
            self.current_dir = PathBuf::new();
            self.selected_path = None;
        }
    }
}

/// Recursively scans `root` for supported engine assets.
pub fn scan_assets_dir(root: &Path) -> Vec<DiskAssetEntry> {
    let mut entries = Vec::new();
    collect_disk_assets(root, &mut entries);
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    entries
}

fn collect_disk_assets(dir: &Path, out: &mut Vec<DiskAssetEntry>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_disk_assets(&path, out);
            continue;
        }
        let Some(kind) = DiskAssetKind::from_path(&path) else {
            continue;
        };
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_string();
        let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        out.push(DiskAssetEntry {
            path,
            name,
            kind,
            size_bytes,
        });
    }
}

/// Collects immediate child directories of `dir` sorted alphabetically.
fn immediate_subdirs(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs
}

/// Decodes an image file (`.png`, `.jpg`, etc.) into RGBA8 and registers it in `scene.textures`.
pub fn import_texture_file(
    path: &Path,
    scene: &mut SceneGraph,
    srgb: bool,
) -> Result<TextureId, String> {
    let img = image::open(path)
        .map_err(|e| format!("Falha ao decodificar imagem '{}': {e}", path.display()))?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Textura")
        .to_string();
    let tex_id = scene.add_texture(TextureData {
        name,
        width,
        height,
        rgba8: rgba.into_raw(),
        srgb,
    });
    Ok(tex_id)
}

/// Imports any supported asset (`.prefab.json`, `.glb/.gltf`, `.mat.json`, `.png/.jpg`, `.wav`, `.rhai`, `.json`).
pub fn import_any_asset(path: &Path, state: &mut EngineState) -> Result<String, String> {
    match DiskAssetKind::from_path(path) {
        Some(DiskAssetKind::Prefab) => {
            let id = state.instantiate_prefab_file(path, None, None)?;
            Ok(format!("Prefab instanciado ({id:?})."))
        }
        Some(DiskAssetKind::Model) => {
            let id = state.import_model_file(path)?;
            Ok(format!("Modelo 3D importado ({id:?})."))
        }
        Some(DiskAssetKind::Material) => {
            let mat = load_material_json(path)?;
            let name = mat.name.clone();
            let mid = state.scene.add_material(mat);
            if state.selected_entity.is_some() {
                let _ = apply_material_to_selected(state, mid);
            }
            state.scene_needs_full_rebuild = true;
            Ok(format!("Material '{name}' carregado ({mid:?})."))
        }
        Some(DiskAssetKind::Texture) => {
            let tex_id = import_texture_file(path, &mut state.scene, true)?;
            state.scene_needs_full_rebuild = true;
            state.console.info(
                "Assets",
                format!("Textura '{}' importada ({tex_id:?}).", path.display()),
            );
            Ok(format!("Textura {tex_id:?} carregada."))
        }
        Some(DiskAssetKind::Audio) => {
            let clip_name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("wav_clip")
                .to_string();
            let clip = audio::load_wav(path, &clip_name)?;
            state.audio.register_clip(clip);
            state
                .console
                .info("Assets", format!("Áudio WAV '{clip_name}' carregado."));
            Ok(format!("Áudio '{clip_name}' pronto para uso."))
        }
        Some(DiskAssetKind::Script) => {
            let src = std::fs::read_to_string(path)
                .map_err(|e| format!("Falha ao ler '{}': {e}", path.display()))?;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("script")
                .to_string();
            if let Some(sel) = state.selected_entity {
                attach_script_to_entity(state, sel, stem.clone(), src);
                Ok(format!("Script '{stem}' anexado ao selecionado."))
            } else {
                Err("Selecione um objeto para anexar o script.".to_string())
            }
        }
        Some(DiskAssetKind::Scene) => {
            state.load_scene_file(path)?;
            Ok(format!("Cena '{}' carregada.", path.display()))
        }
        None => Err(format!("Tipo de arquivo '{}' não suportado.", path.display())),
    }
}

/// Instantiates a new scene node using `mesh_id` in front of the editor camera.
pub fn instantiate_mesh_asset(state: &mut EngineState, mesh_id: MeshId) -> EntityId {
    let base_name = state
        .scene
        .get_mesh(mesh_id)
        .map(|m| m.name.clone())
        .unwrap_or_else(|| format!("Malha_{}", mesh_id.0));
    let mat_id = if state.scene.materials.is_empty() {
        state.scene.add_material(DisneyMaterial::default())
    } else {
        MaterialId(0)
    };
    let forward = state.editor_camera.to_camera_state(1.0).forward();
    let spawn_pos = state.editor_camera.position + forward * 4.0;
    let id = state.scene.create_node(base_name, None);
    if let Some(n) = state.scene.get_mut(id) {
        n.local_transform = Transform::from_position(Vec3::new(
            spawn_pos.x,
            spawn_pos.y.max(0.6),
            spawn_pos.z,
        ));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id,
            material_id: mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }
    state.scene.propagate_transforms();
    state.scene.sync_prev_transforms();
    state.physics.sync_from_scene(&state.scene);
    state.select_entity(Some(id));
    state.scene_needs_full_rebuild = true;
    id
}

/// Assigns `mat_id` to the currently selected entity's [`MeshRendererComp`] (if any).
pub fn apply_material_to_selected(state: &mut EngineState, mat_id: MaterialId) -> bool {
    let Some(sel) = state.selected_entity else {
        return false;
    };
    let Some(mr) = state
        .scene
        .get_mut(sel)
        .and_then(|n| n.mesh_renderer.as_mut())
    else {
        return false;
    };
    mr.material_id = mat_id;
    state.scene_needs_full_rebuild = true;
    true
}

/// Assigns `tex_id` to the specified texture channel of the selected entity's Disney PBR material.
pub fn assign_texture_to_selected_material(
    state: &mut EngineState,
    tex_id: TextureId,
    slot: TextureSlot,
) -> bool {
    let Some(mat_id) = state
        .selected_entity
        .and_then(|id| state.scene.get(id))
        .and_then(|n| n.mesh_renderer)
        .map(|mr| mr.material_id)
    else {
        return false;
    };
    let Some(mat) = state.scene.get_material_mut(mat_id) else {
        return false;
    };
    match slot {
        TextureSlot::BaseColor => mat.base_color_tex = Some(tex_id),
        TextureSlot::Normal => mat.normal_tex = Some(tex_id),
        TextureSlot::MetallicRoughness => mat.metallic_roughness_tex = Some(tex_id),
        TextureSlot::Emissive => mat.emissive_tex = Some(tex_id),
    }
    state.scene_needs_full_rebuild = true;
    true
}

/// Preset names offered by [`create_material_from_preset`].
pub const MATERIAL_PRESET_NAMES: [&str; 8] = [
    "Ouro",
    "Aço Escovado",
    "Pintura Clearcoat",
    "Vidro Cristal",
    "Veludo",
    "Jade Subsurface",
    "Mármore",
    "Lanterna Emissiva",
];

/// Creates a new [`DisneyMaterial`] from a named preset and registers it in `state.scene.materials`.
pub fn create_material_from_preset(state: &mut EngineState, preset_name: &str) -> MaterialId {
    let mat = match preset_name {
        "Ouro" => DisneyMaterial::gold(),
        "Aço Escovado" => DisneyMaterial::brushed_steel(),
        "Pintura Clearcoat" => DisneyMaterial::clearcoat_paint([0.62, 0.05, 0.06]),
        "Vidro Cristal" => DisneyMaterial::crystal_glass(),
        "Veludo" => DisneyMaterial::velvet_cloth([0.36, 0.08, 0.48]),
        "Jade Subsurface" => DisneyMaterial::subsurface_jade(),
        "Mármore" => DisneyMaterial::stone_marble(),
        "Lanterna Emissiva" => DisneyMaterial::emissive_lantern([1.0, 0.62, 0.22], 6.0),
        _ => DisneyMaterial::default(),
    };
    let id = state.scene.add_material(mat);
    state.scene_needs_full_rebuild = true;
    id
}

fn open_or_instantiate_disk_asset(
    path: &Path,
    kind: DiskAssetKind,
    state: &mut EngineState,
    asset_state: &mut AssetManagerState,
    script_state: &mut ScriptEditorState,
) -> Option<AssetAction> {
    match kind {
        DiskAssetKind::Prefab => match state.instantiate_prefab_file(path, None, None) {
            Ok(id) => {
                asset_state.status_message = Some(format!("Prefab instanciado ({id:?})."));
            }
            Err(err) => asset_state.status_message = Some(err),
        },
        DiskAssetKind::Model => match state.import_model_file(path) {
            Ok(id) => {
                asset_state.status_message = Some(format!("Modelo instanciado ({id:?})."));
            }
            Err(err) => asset_state.status_message = Some(err),
        },
        DiskAssetKind::Script => {
            if let Ok(()) = script_state.open_file(path) {
                return Some(AssetAction::OpenScriptFile(path.to_path_buf()));
            }
        }
        DiskAssetKind::Material => {
            return Some(AssetAction::OpenMaterialFile(path.to_path_buf()));
        }
        DiskAssetKind::Audio => {
            let clip_name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("wav")
                .to_string();
            match audio::load_wav(path, &clip_name) {
                Ok(clip) => {
                    state.audio.register_clip(clip);
                    state.audio.play_2d(&clip_name, 0.75, 1.0, false);
                    return Some(AssetAction::OpenAudioFile(clip_name));
                }
                Err(err) => asset_state.status_message = Some(err),
            }
        }
        DiskAssetKind::Texture => match import_texture_file(path, &mut state.scene, true) {
            Ok(tid) => {
                state.scene_needs_full_rebuild = true;
                asset_state.status_message =
                    Some(format!("Textura carregada ({tid:?}). Arraste em um objeto para aplicar."));
            }
            Err(err) => asset_state.status_message = Some(err),
        },
        DiskAssetKind::Scene => match state.load_scene_file(path) {
            Ok(()) => {
                asset_state.status_message = Some(format!("Cena '{}' carregada.", path.display()));
            }
            Err(err) => asset_state.status_message = Some(err),
        },
    }
    None
}

/// Renders the Unity-Style Two-Pane Project File Manager inside the bottom Studio dock.
pub fn draw_asset_manager(
    ui: &mut Ui,
    state: &mut EngineState,
    asset_state: &mut AssetManagerState,
    script_state: &mut ScriptEditorState,
    _anim_state: &mut AnimationEditorState,
) -> Option<AssetAction> {
    let Some(assets_root) = active_assets_dir() else {
        let mut action = None;
        ui.vertical_centered(|ui| {
            ui.add_space(16.0);
            ui.label(
                RichText::new("Nenhum projeto aberto.")
                    .strong()
                    .size(14.0)
                    .color(Color32::from_rgb(160, 210, 245)),
            );
            ui.label(
                RichText::new("O editor inicia em branco. Abra um projeto existente, crie um novo ou carregue o projeto de exemplo em examples/ColinaDoSino.")
                    .size(12.0)
                    .color(Color32::LIGHT_GRAY),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Abrir Projeto...").clicked() {
                    action = Some(AssetAction::OpenProjectDialog);
                }
                if ui.button("Novo Projeto...").clicked() {
                    action = Some(AssetAction::NewProjectDialog);
                }
                if default_example_project_dir().is_some()
                    && ui
                        .button(
                            RichText::new("Abrir Projeto de Exemplo (Colina do Sino)")
                                .color(Color32::from_rgb(120, 235, 165)),
                        )
                        .clicked()
                {
                    action = Some(AssetAction::OpenExampleProject);
                }
            });
        });
        return action;
    };

    if !asset_state.current_dir.starts_with(&assets_root) || !asset_state.current_dir.exists() {
        asset_state.current_dir = assets_root.clone();
    }

    let mut action: Option<AssetAction> = None;
    let total_w = ui.available_width();
    let total_h = ui.available_height().max(110.0);
    let left_w = (total_w * 0.20).clamp(165.0, 235.0);
    let right_w = (total_w - left_w - 16.0).max(260.0);

    ui.horizontal_top(|ui| {
        // ---------------------------------------------------------------------
        // LEFT PANE: Unity Folder Tree (Assets/...)
        // ---------------------------------------------------------------------
        ui.allocate_ui_with_layout(
            Vec2::new(left_w, total_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Pastas").strong());
                    if ui.small_button("Atualizar").clicked() {
                        asset_state.refresh_disk_assets();
                    }
                });
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut asset_state.new_folder_name)
                            .desired_width(92.0)
                            .hint_text("Nova pasta"),
                    );
                    if ui.small_button("+ Pasta").clicked() {
                        let clean: String = asset_state
                            .new_folder_name
                            .trim()
                            .chars()
                            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                            .collect();
                        if !clean.is_empty() {
                            let new_dir = asset_state.current_dir.join(clean);
                            let _ = std::fs::create_dir_all(&new_dir);
                            asset_state.new_folder_name.clear();
                            asset_state.current_dir = new_dir;
                            asset_state.refresh_disk_assets();
                        }
                    }
                });
                ui.separator();

                ScrollArea::vertical()
                    .id_salt("unity_project_folder_tree")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_folder_tree(
                            ui,
                            &assets_root,
                            &mut asset_state.current_dir,
                            0,
                        );
                    });
            },
        );

        ui.separator();

        // ---------------------------------------------------------------------
        // RIGHT PANE: File Browser (Breadcrumb + Search + Drop Zone for Prefabs)
        // ---------------------------------------------------------------------
        ui.allocate_ui_with_layout(
            Vec2::new(right_w, total_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                // Clear Project Folder Location Banner
                let abs_assets = project_assets_abs_dir().unwrap_or_else(|| assets_root.clone());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("Pasta do Projeto: {}", abs_assets.display()))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(130, 218, 255)),
                    );
                    if ui.small_button("Abrir no Explorador").clicked() {
                        open_folder_in_file_manager(&abs_assets);
                    }
                    if ui.small_button("Copiar Caminho").clicked() {
                        ui.ctx().copy_text(abs_assets.display().to_string());
                        asset_state.status_message =
                            Some(format!("Caminho copiado: {}", abs_assets.display()));
                    }
                });
                ui.separator();

                // Toolbar: Breadcrumb + Search + Prefab button + Import + Size slider
                ui.horizontal_wrapped(|ui| {
                    let rel_comps: Vec<String> = asset_state
                        .current_dir
                        .strip_prefix(&assets_root)
                        .unwrap_or(Path::new(""))
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().to_string())
                        .collect();
                    if ui.small_button(RichText::new("assets").strong()).clicked() {
                        asset_state.current_dir = assets_root.clone();
                    }
                    let mut accum = assets_root.clone();
                    for label in rel_comps {
                        accum.push(&label);
                        ui.label(">");
                        if ui.small_button(RichText::new(label).strong()).clicked() {
                            asset_state.current_dir = accum.clone();
                        }
                    }

                    ui.separator();
                    ui.add(
                        TextEdit::singleline(&mut asset_state.search)
                            .desired_width(135.0)
                            .hint_text("Buscar em Assets..."),
                    );
                    if !asset_state.search.is_empty() && ui.small_button("×").clicked() {
                        asset_state.search.clear();
                    }

                    if let Some(sel) = state.selected_entity {
                        if ui
                            .small_button(
                                RichText::new("◆ + Prefab do Selecionado")
                                    .color(Color32::from_rgb(105, 198, 255)),
                            )
                            .clicked()
                        {
                            let target_dir = if asset_state.current_dir == assets_root {
                                assets_root.join("Prefabs")
                            } else {
                                asset_state.current_dir.clone()
                            };
                            match state.save_entity_as_prefab(sel, &target_dir) {
                                Ok(p) => {
                                    asset_state.refresh_disk_assets();
                                    asset_state.status_message = Some(format!(
                                        "Prefab salvo em '{}'.",
                                        p.display()
                                    ));
                                }
                                Err(err) => asset_state.status_message = Some(err),
                            }
                        }
                    }

                    if ui.small_button("+ Importar...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter(
                                "Assets PathGame",
                                &["fbx", "glb", "gltf", "png", "jpg", "jpeg", "wav", "rhai", "json"],
                            )
                            .pick_file()
                        {
                            if let Some(fname) = path.file_name() {
                                let dest = asset_state.current_dir.join(fname);
                                let _ = std::fs::copy(&path, &dest);
                            }
                            match import_any_asset(&path, state) {
                                Ok(msg) => {
                                    asset_state.status_message = Some(msg);
                                    asset_state.refresh_disk_assets();
                                }
                                Err(err) => {
                                    asset_state.status_message = Some(err.clone());
                                    state.console.error("Assets", err);
                                }
                            }
                        }
                    }

                    ui.add(
                        Slider::new(&mut asset_state.tile_size, 32.0..=104.0)
                            .show_value(false)
                            .text("Zoom"),
                    );
                });

                if let Some(msg) = &asset_state.status_message {
                    ui.label(
                        RichText::new(msg)
                            .size(11.0)
                            .color(Color32::from_rgb(145, 225, 195)),
                    );
                }

                // Unity Drag-and-Drop Zone: drop SceneEntity here to create reusable Prefab!
                let dragging_entity = egui::DragAndDrop::payload::<StudioDragPayload>(ui.ctx())
                    .is_some_and(|p| matches!(&*p, StudioDragPayload::SceneEntity { .. }));

                let drop_frame = Frame::NONE
                    .fill(Color32::from_rgb(18, 20, 26))
                    .inner_margin(Margin::same(6))
                    .stroke(Stroke::new(
                        if dragging_entity { 1.8 } else { 1.0 },
                        if dragging_entity {
                            Color32::from_rgb(95, 205, 255)
                        } else {
                            Color32::from_rgb(38, 44, 58)
                        },
                    ));

                let (_drop_resp, dropped_payload) = ui.dnd_drop_zone::<StudioDragPayload, ()>(drop_frame, |ui| {
                    if dragging_entity {
                        ui.label(
                            RichText::new("◆ Solte o objeto aqui para criar um Prefab reutilizável (.prefab.json)")
                                .size(11.5)
                                .color(Color32::from_rgb(105, 210, 255)),
                        );
                    }

                    ScrollArea::vertical()
                        .id_salt("unity_project_browser_grid")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let filter = asset_state.search.trim().to_ascii_lowercase();
                            let subdirs = if filter.is_empty() {
                                immediate_subdirs(&asset_state.current_dir)
                            } else {
                                Vec::new()
                            };
                            let files: Vec<DiskAssetEntry> = if filter.is_empty() {
                                asset_state
                                    .disk_assets
                                    .iter()
                                    .filter(|e| e.path.parent() == Some(asset_state.current_dir.as_path()))
                                    .cloned()
                                    .collect()
                            } else {
                                asset_state
                                    .disk_assets
                                    .iter()
                                    .filter(|e| e.name.to_ascii_lowercase().contains(&filter))
                                    .cloned()
                                    .collect()
                            };

                            if subdirs.is_empty() && files.is_empty() {
                                ui.label(
                                    RichText::new("Pasta vazia — arraste um objeto da Hierarquia aqui para criar um Prefab, ou clique em + Importar.")
                                        .color(Color32::GRAY),
                                );
                                return;
                            }

                            if asset_state.tile_size < 44.0 {
                                // Compact List View
                                for dir in subdirs {
                                    let dname = dir.file_name().and_then(|s| s.to_str()).unwrap_or("Pasta");
                                    let resp = ui.selectable_label(false, format!("[Pasta] {dname}/"));
                                    if resp.double_clicked() || resp.clicked() {
                                        asset_state.current_dir = dir;
                                    }
                                }
                                for entry in files {
                                    let (badge, col) = entry.kind.badge_and_color();
                                    let is_sel = asset_state.selected_path.as_ref() == Some(&entry.path);
                                    let resp = ui
                                        .horizontal(|ui| {
                                            ui.label(RichText::new(format!("[{badge}]")).color(col).monospace().size(11.0));
                                            ui.add(
                                                egui::Button::selectable(is_sel, &entry.name)
                                                    .sense(Sense::click_and_drag()),
                                            )
                                        })
                                        .inner;
                                    if resp.clicked() {
                                        asset_state.selected_path = Some(entry.path.clone());
                                    }
                                    if resp.double_clicked() {
                                        if let Some(act) = open_or_instantiate_disk_asset(
                                            &entry.path,
                                            entry.kind,
                                            state,
                                            asset_state,
                                            script_state,
                                        ) {
                                            action = Some(act);
                                        }
                                    }
                                    if resp.drag_started() {
                                        egui::DragAndDrop::set_payload(
                                            ui.ctx(),
                                            StudioDragPayload::AssetFile {
                                                path: entry.path.clone(),
                                                label: entry.name.clone(),
                                            },
                                        );
                                    }
                                }
                            } else {
                                // Unity Icon Grid View
                                let tile_w = asset_state.tile_size + 16.0;
                                let tile_h = asset_state.tile_size + 22.0;
                                let cols = ((ui.available_width() / (tile_w + 8.0)).floor() as usize).max(1);

                                let mut items: Vec<(bool, PathBuf, String, Option<DiskAssetKind>)> = Vec::new();
                                for d in subdirs {
                                    let dname = d.file_name().and_then(|s| s.to_str()).unwrap_or("Pasta").to_string();
                                    items.push((true, d, dname, None));
                                }
                                for f in files {
                                    items.push((false, f.path, f.name, Some(f.kind)));
                                }

                                let mut delete_target: Option<PathBuf> = None;

                                for chunk in items.chunks(cols) {
                                    ui.horizontal(|ui| {
                                        for (is_dir, path, label, kind_opt) in chunk {
                                            let is_sel = asset_state.selected_path.as_ref() == Some(path);
                                            let (rect, resp) = ui.allocate_exact_size(
                                                Vec2::new(tile_w, tile_h),
                                                Sense::click_and_drag(),
                                            );

                                            let bg = if is_sel {
                                                Color32::from_rgb(36, 72, 108)
                                            } else if resp.hovered() {
                                                Color32::from_rgb(30, 36, 48)
                                            } else {
                                                Color32::from_rgb(24, 27, 35)
                                            };
                                            let border_col = if is_sel {
                                                Color32::from_rgb(100, 210, 255)
                                            } else {
                                                Color32::from_rgb(46, 52, 68)
                                            };

                                            let painter = ui.painter_at(rect);
                                            painter.rect_filled(rect, CornerRadius::same(6), bg);
                                            painter.rect_stroke(
                                                rect,
                                                CornerRadius::same(6),
                                                Stroke::new(1.0, border_col),
                                                egui::StrokeKind::Outside,
                                            );

                                            if *is_dir {
                                                let center = Pos2::new(rect.center().x, rect.min.y + tile_h * 0.36);
                                                let fw = tile_w * 0.46;
                                                let fh = fw * 0.68;
                                                let tab = Rect::from_min_size(
                                                    Pos2::new(center.x - fw * 0.5, center.y - fh * 0.5 - 5.0),
                                                    Vec2::new(fw * 0.42, 6.0),
                                                );
                                                let body = Rect::from_center_size(center, Vec2::new(fw, fh));
                                                painter.rect_filled(tab, CornerRadius::same(2), Color32::from_rgb(218, 172, 82));
                                                painter.rect_filled(body, CornerRadius::same(4), Color32::from_rgb(235, 190, 96));
                                                if resp.clicked() {
                                                    asset_state.selected_path = Some(path.clone());
                                                }
                                                if resp.double_clicked() {
                                                    asset_state.current_dir = path.clone();
                                                }
                                            } else if let Some(kind) = *kind_opt {
                                                let (badge, accent) = kind.badge_and_color();
                                                let center = Pos2::new(rect.center().x, rect.min.y + tile_h * 0.34);
                                                let icon_box = Rect::from_center_size(
                                                    center,
                                                    Vec2::new(tile_w * 0.46, tile_w * 0.40),
                                                );
                                                painter.rect_filled(
                                                    icon_box,
                                                    CornerRadius::same(6),
                                                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 38),
                                                );
                                                painter.rect_stroke(
                                                    icon_box,
                                                    CornerRadius::same(6),
                                                    Stroke::new(1.4, accent),
                                                    egui::StrokeKind::Outside,
                                                );
                                                painter.text(
                                                    center - Vec2::new(0.0, 4.0),
                                                    Align2::CENTER_CENTER,
                                                    kind.glyph(),
                                                    FontId::proportional(19.0),
                                                    accent,
                                                );
                                                painter.text(
                                                    Pos2::new(center.x, icon_box.max.y - 7.0),
                                                    Align2::CENTER_CENTER,
                                                    badge,
                                                    FontId::monospace(8.5),
                                                    accent,
                                                );

                                                if resp.clicked() {
                                                    asset_state.selected_path = Some(path.clone());
                                                }
                                                if resp.double_clicked() {
                                                    if let Some(act) = open_or_instantiate_disk_asset(
                                                        path,
                                                        kind,
                                                        state,
                                                        asset_state,
                                                        script_state,
                                                    ) {
                                                        action = Some(act);
                                                    }
                                                }
                                                if resp.drag_started() {
                                                    egui::DragAndDrop::set_payload(
                                                        ui.ctx(),
                                                        StudioDragPayload::AssetFile {
                                                            path: path.clone(),
                                                            label: label.clone(),
                                                        },
                                                    );
                                                }
                                                resp.context_menu(|ui| {
                                                    if ui.button("Abrir / Instanciar").clicked() {
                                                        if let Some(act) = open_or_instantiate_disk_asset(
                                                            path,
                                                            kind,
                                                            state,
                                                            asset_state,
                                                            script_state,
                                                        ) {
                                                            action = Some(act);
                                                        }
                                                        ui.close();
                                                    }
                                                    if ui
                                                        .button(
                                                            RichText::new("Excluir Arquivo")
                                                                .color(Color32::from_rgb(255, 115, 110)),
                                                        )
                                                        .clicked()
                                                    {
                                                        delete_target = Some(path.clone());
                                                        ui.close();
                                                    }
                                                });
                                            }

                                            let short: String = if label.chars().count() > 14 {
                                                let s: String = label.chars().take(12).collect();
                                                format!("{s}…")
                                            } else {
                                                label.clone()
                                            };
                                            painter.text(
                                                Pos2::new(rect.center().x, rect.max.y - 11.0),
                                                Align2::CENTER_CENTER,
                                                short,
                                                FontId::proportional(10.5),
                                                Color32::from_rgb(225, 232, 240),
                                            );
                                        }
                                    });
                                }

                                if let Some(del_path) = delete_target {
                                    if std::fs::remove_file(&del_path).is_ok() {
                                        asset_state.refresh_disk_assets();
                                        asset_state.status_message =
                                            Some(format!("Arquivo '{}' removido.", del_path.display()));
                                    }
                                }
                            }
                        });
                });

                if let Some(payload) = dropped_payload {
                    if let StudioDragPayload::SceneEntity { id, .. } = &*payload {
                        let target_dir = if asset_state.current_dir == assets_root {
                            assets_root.join("Prefabs")
                        } else {
                            asset_state.current_dir.clone()
                        };
                        match state.save_entity_as_prefab(*id, &target_dir) {
                            Ok(saved) => {
                                asset_state.refresh_disk_assets();
                                asset_state.current_dir = target_dir;
                                asset_state.status_message =
                                    Some(format!("Prefab criado em '{}'.", saved.display()));
                            }
                            Err(err) => asset_state.status_message = Some(err),
                        }
                    }
                }
            },
        );
    });

    action
}

fn draw_folder_tree(ui: &mut Ui, dir: &Path, current_dir: &mut PathBuf, depth: usize) {
    let base_name = if depth == 0 {
        "Assets (Projeto)"
    } else {
        dir.file_name().and_then(|s| s.to_str()).unwrap_or("Pasta")
    };
    let file_count = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().is_file())
                .count()
        })
        .unwrap_or(0);
    let label = if depth > 0 && file_count > 0 {
        format!("{base_name} ({file_count})")
    } else {
        base_name.to_string()
    };
    let is_curr = *current_dir == dir;
    let subdirs = immediate_subdirs(dir);
    ui.horizontal(|ui| {
        if depth > 0 {
            ui.add_space(depth as f32 * 12.0);
        }
        let prefix = if subdirs.is_empty() { "  ▸ " } else { "▾ " };
        let text = if is_curr {
            RichText::new(format!("{prefix}{label}"))
                .strong()
                .color(Color32::from_rgb(105, 210, 255))
        } else {
            RichText::new(format!("{prefix}{label}"))
        };
        if ui.selectable_label(is_curr, text).clicked() {
            *current_dir = dir.to_path_buf();
        }
    });
    for sub in subdirs {
        draw_folder_tree(ui, &sub, current_dir, depth + 1);
    }
}
