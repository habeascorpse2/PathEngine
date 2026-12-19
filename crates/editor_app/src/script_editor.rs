//! Dedicated Rhai Script Editor with templates, disk file management, syntax validation,
//! live hot-reload, line numbers, and clickable API reference snippets.

use std::path::{Path, PathBuf};

use egui::{Color32, ComboBox, RichText, ScrollArea, TextEdit, Ui, Vec2};
use engine_core::EntityId;
use scene::{SceneGraph, ScriptComp};

use crate::asset_manager::active_assets_dir;
use crate::engine_state::EngineState;

fn active_scripts_dir() -> Option<PathBuf> {
    active_assets_dir().map(|d| d.join("scripts"))
}

/// Active edit target in the Script Editor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptTarget {
    Entity(EntityId),
    File(PathBuf),
}

/// Persistent UI state for the Rhai Script Editor.
#[derive(Debug, Clone)]
pub struct ScriptEditorState {
    pub target: Option<ScriptTarget>,
    pub code_buffer: String,
    pub script_name: String,
    pub new_script_name: String,
    pub selected_template: usize,
    pub compile_feedback: Option<Result<String, String>>,
    pub dirty: bool,
    pub show_api_ref: bool,
    pub disk_scripts: Vec<PathBuf>,
}

impl Default for ScriptEditorState {
    fn default() -> Self {
        let disk_scripts = active_scripts_dir()
            .map(|r| scan_disk_scripts(&r))
            .unwrap_or_default();
        let mut s = Self {
            target: None,
            code_buffer: String::new(),
            script_name: String::new(),
            new_script_name: "novo_script".to_string(),
            selected_template: 1,
            compile_feedback: None,
            dirty: false,
            show_api_ref: true,
            disk_scripts,
        };
        if let Some(first_file) = s.disk_scripts.first().cloned() {
            let _ = s.open_file(&first_file);
        }
        s
    }
}

impl ScriptEditorState {
    /// Refreshes the list of `.rhai` files in the active project's `assets/scripts`.
    pub fn refresh_disk_scripts(&mut self) {
        self.disk_scripts = active_scripts_dir()
            .map(|r| scan_disk_scripts(&r))
            .unwrap_or_default();
    }

    /// Loads `entity`'s [`ScriptComp`] into the editor buffer.
    pub fn open_entity(&mut self, scene: &SceneGraph, entity: EntityId) -> bool {
        let Some(node) = scene.get(entity) else {
            return false;
        };
        let Some(sc) = node.script.as_ref() else {
            return false;
        };
        self.target = Some(ScriptTarget::Entity(entity));
        self.script_name = sc.name.clone();
        self.code_buffer = sc.source.clone();
        self.dirty = false;
        self.compile_feedback = None;
        true
    }

    /// Loads a `.rhai` file from disk into the editor buffer.
    pub fn open_file(&mut self, path: &Path) -> Result<(), String> {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("Falha ao ler '{}': {e}", path.display()))?;
        self.target = Some(ScriptTarget::File(path.to_path_buf()));
        self.script_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("script")
            .to_string();
        self.code_buffer = src;
        self.dirty = false;
        self.compile_feedback = None;
        Ok(())
    }
}

/// Scans `root` recursively for `.rhai` script files, sorted deterministically.
pub fn scan_disk_scripts(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_rhai_files(root, &mut out);
    out.sort();
    out
}

fn collect_rhai_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rhai_files(&path, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("rhai"))
        {
            out.push(path);
        }
    }
}

/// Built-in Rhai script templates offered by the Script Editor.
pub fn script_templates() -> &'static [(&'static str, &'static str)] {
    &[
        (
            "Vazio",
            "fn on_start(ctx) {\n    log(\"Script iniciado em \" + ctx.entity_name);\n}\n\nfn on_update(ctx) {\n}\n",
        ),
        (
            "Flutuação & Rotação",
            "let base_y = 0.0;\n\nfn on_start(ctx) {\n    base_y = ctx.pos_y;\n}\n\nfn on_update(ctx) {\n    let y = base_y + sin(ctx.time * 2.2) * 0.2;\n    set_pos(ctx.pos_x, y, ctx.pos_z);\n    rotate_y(1.2 * ctx.dt);\n}\n",
        ),
        (
            "Pulso Emissivo",
            "fn on_update(ctx) {\n    let pulse = 0.5 + 0.5 * sin(ctx.time * 3.0);\n    set_emission(0.2, 0.85, 1.0, 2.0 + pulse * 8.0);\n}\n",
        ),
        (
            "Interação com Jogador (E)",
            "let ativo = false;\n\nfn on_update(ctx) {\n    if ctx.distance_to_player < 2.8 && is_key_just_pressed(\"E\") {\n        ativo = !ativo;\n        if ativo {\n            set_color(0.2, 1.0, 0.55);\n            set_emission(0.2, 1.0, 0.55, 6.0);\n        } else {\n            set_color(0.95, 0.45, 0.2);\n            set_emission(0.95, 0.45, 0.2, 3.0);\n        }\n        play_sound(\"chime\", 0.9);\n    }\n}\n",
        ),
        (
            "Impulso Físico",
            "fn on_collision(other_name, impact_speed) {\n    if impact_speed > 0.3 {\n        apply_impulse(0.0, 5.0, 0.0);\n        play_sound(\"physics_hit\", 0.8);\n    }\n}\n",
        ),
        (
            "Câmera em 3ª Pessoa",
            include_str!("../../../examples/ColinaDoSino/assets/scripts/third_person_camera.rhai"),
        ),
    ]
}

/// Creates a new `.rhai` file inside `root` from `template_idx` and returns its path.
pub fn create_script_file(
    root: &Path,
    name: &str,
    template_idx: usize,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(root)
        .map_err(|e| format!("Falha ao criar pasta '{}': {e}", root.display()))?;
    let clean = name
        .trim()
        .trim_end_matches(".rhai")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();
    let stem = if clean.is_empty() {
        "novo_script".to_string()
    } else {
        clean
    };
    let path = root.join(format!("{stem}.rhai"));
    let templates = script_templates();
    let (_, src) = templates[template_idx.min(templates.len() - 1)];
    std::fs::write(&path, src)
        .map_err(|e| format!("Falha ao escrever '{}': {e}", path.display()))?;
    Ok(path)
}

/// Attaches (or replaces) a Rhai script on `entity` and compiles it immediately via `ScriptRuntime`.
pub fn attach_script_to_entity(
    state: &mut EngineState,
    entity: EntityId,
    name: String,
    source: String,
) -> bool {
    let clean_name = if name.trim().is_empty() {
        "script".to_string()
    } else {
        name.trim().to_string()
    };
    let Some(node) = state.scene.get_mut(entity) else {
        return false;
    };
    node.script = Some(ScriptComp {
        name: clean_name.clone(),
        source: source.clone(),
        enabled: true,
    });
    let ok = state
        .scripts
        .reload_script(entity, &clean_name, &source, &mut state.console);
    state.select_entity(Some(entity));
    ok
}

fn scripted_entities(scene: &SceneGraph) -> Vec<(EntityId, String, String, bool)> {
    let mut list = Vec::new();
    for (&id, node) in scene.nodes() {
        if let Some(sc) = node.script.as_ref() {
            list.push((id, node.name.clone(), sc.name.clone(), sc.enabled));
        }
    }
    list.sort_by_key(|(id, _, _, _)| *id);
    list
}

/// Renders the Rhai Script Editor inside a dedicated floating Studio window.
pub fn draw_script_editor_window(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut EngineState,
    script_state: &mut ScriptEditorState,
) {
    if !*open {
        return;
    }
    let screen_max = ctx.content_rect().size() - Vec2::splat(24.0);
    egui::Window::new("Editor de Scripts (Rhai)")
        .id(egui::Id::unique("studio_win_scripts"))
        .open(open)
        .default_size([880.0, 520.0])
        .min_size([560.0, 320.0])
        .max_size(screen_max)
        .vscroll(false)
        .hscroll(false)
        .resizable(true)
        .collapsible(true)
        .show(ctx, |ui| {
            draw_script_editor(ui, state, script_state);
        });
}

/// Renders the dedicated Rhai Script Editor workspace.
pub fn draw_script_editor(
    ui: &mut Ui,
    state: &mut EngineState,
    script_state: &mut ScriptEditorState,
) {
    if script_state.target.is_none() {
        if let Some(sel) = state.selected_entity {
            if !script_state.open_entity(&state.scene, sel) {
                if let Some((eid, _, _, _)) = scripted_entities(&state.scene).first() {
                    script_state.open_entity(&state.scene, *eid);
                }
            }
        }
    }

    let max_rect = ui.available_rect_before_wrap();
    let total_w = max_rect.width().max(320.0);
    let total_h = max_rect.height().max(120.0);
    let left_w = (total_w * 0.24).clamp(180.0, 270.0);
    let sep_w = 10.0;
    let ref_w = if script_state.show_api_ref {
        (total_w * 0.24).clamp(170.0, 260.0)
    } else {
        0.0
    };
    let mid_w = (total_w
        - left_w
        - sep_w
        - if script_state.show_api_ref { ref_w + sep_w } else { 0.0 })
        .max(120.0);

    let left_rect = egui::Rect::from_min_size(max_rect.min, Vec2::new(left_w, total_h));
    let mid_x = max_rect.min.x + left_w + sep_w;
    let mid_rect = egui::Rect::from_min_size(egui::pos2(mid_x, max_rect.min.y), Vec2::new(mid_w, total_h));
    ui.painter().vline(
        max_rect.min.x + left_w + sep_w * 0.5,
        max_rect.y_range(),
        egui::Stroke::new(1.0, Color32::from_rgb(44, 50, 62)),
    );

    // 1. LEFT COLUMN: Scripted Entities + Disk Scripts + Template Creator
    ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
        ui.set_clip_rect(left_rect.intersect(ui.clip_rect()));
        draw_script_sidebar(ui, state, script_state);
    });

    // 2. CENTER COLUMN: Toolbar + Feedback Banner + Line-numbered Code Editor
    ui.scope_builder(egui::UiBuilder::new().max_rect(mid_rect), |ui| {
        ui.set_clip_rect(mid_rect.intersect(ui.clip_rect()));
        draw_script_code_pane(ui, state, script_state);
    });

    // 3. OPTIONAL RIGHT COLUMN: API Reference Snippets
    if script_state.show_api_ref {
        let ref_x = mid_x + mid_w + sep_w;
        let ref_rect = egui::Rect::from_min_size(egui::pos2(ref_x, max_rect.min.y), Vec2::new(ref_w, total_h));
        ui.painter().vline(
            mid_x + mid_w + sep_w * 0.5,
            max_rect.y_range(),
            egui::Stroke::new(1.0, Color32::from_rgb(44, 50, 62)),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(ref_rect), |ui| {
            ui.set_clip_rect(ref_rect.intersect(ui.clip_rect()));
            draw_script_api_reference(ui, script_state);
        });
    }

    ui.allocate_space(Vec2::new(total_w, total_h));
}

fn draw_script_sidebar(
    ui: &mut Ui,
    state: &mut EngineState,
    script_state: &mut ScriptEditorState,
) {
    ScrollArea::vertical()
        .id_salt("script_sidebar_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Entidades com Script").strong());
                if let Some(sel) = state.selected_entity {
                    let has_script = state.scene.get(sel).is_some_and(|n| n.script.is_some());
                    if !has_script && ui.small_button("+ No Selecionado").clicked() {
                        let (_, tmpl) = script_templates()[script_state.selected_template];
                        attach_script_to_entity(
                            state,
                            sel,
                            "custom_script".to_string(),
                            tmpl.to_string(),
                        );
                        script_state.open_entity(&state.scene, sel);
                    }
                }
            });

            for (eid, ename, sname, enabled) in scripted_entities(&state.scene) {
                let is_open = script_state.target == Some(ScriptTarget::Entity(eid));
                let has_err = state
                    .scripts
                    .scripts()
                    .get(&eid)
                    .is_some_and(|c| c.last_error.is_some());
                let badge = if has_err {
                    "!"
                } else if enabled {
                    "●"
                } else {
                    "○"
                };
                let label = format!("{badge} {ename} ({sname})");
                let rt = if has_err {
                    RichText::new(label).color(Color32::from_rgb(255, 115, 105))
                } else {
                    RichText::new(label)
                };
                if ui.selectable_label(is_open, rt).clicked() {
                    script_state.open_entity(&state.scene, eid);
                    state.select_entity(Some(eid));
                }
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Arquivos .rhai").strong());
                if ui.small_button("Atualizar").clicked() {
                    script_state.refresh_disk_scripts();
                }
            });

            let disk_paths = script_state.disk_scripts.clone();
            for path in &disk_paths {
                let fname = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("script.rhai");
                let is_open = script_state
                    .target
                    .as_ref()
                    .is_some_and(|t| matches!(t, ScriptTarget::File(p) if p == path));
                ui.horizontal(|ui| {
                    if ui.selectable_label(is_open, fname).clicked() {
                        if let Err(err) = script_state.open_file(path) {
                            script_state.compile_feedback = Some(Err(err));
                        }
                    }
                    if let Some(sel) = state.selected_entity {
                        if ui
                            .small_button("Anexar")
                            .on_hover_text("Anexar ao objeto selecionado")
                            .clicked()
                        {
                            if let Ok(src) = std::fs::read_to_string(path) {
                                let stem = path
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("script")
                                    .to_string();
                                let ok = attach_script_to_entity(state, sel, stem, src);
                                script_state.open_entity(&state.scene, sel);
                                script_state.compile_feedback = Some(if ok {
                                    Ok("Script anexado e compilado.".to_string())
                                } else {
                                    Err("Erro ao compilar script anexado.".to_string())
                                });
                            }
                        }
                    }
                });
            }

            ui.separator();
            ui.label(RichText::new("Criar Novo .rhai").strong());
            ui.add(
                TextEdit::singleline(&mut script_state.new_script_name)
                    .desired_width(175.0)
                    .hint_text("nome_do_script"),
            );
            let templates = script_templates();
            let cur_tmpl_name = templates
                .get(script_state.selected_template)
                .map(|t| t.0)
                .unwrap_or("Vazio");
            ComboBox::from_id_salt("script_tmpl_combo")
                .selected_text(cur_tmpl_name)
                .width(175.0)
                .show_ui(ui, |ui| {
                    for (idx, (tname, _)) in templates.iter().enumerate() {
                        ui.selectable_value(&mut script_state.selected_template, idx, *tname);
                    }
                });
            if ui.button("+ Criar Arquivo .rhai").clicked() {
                if let Some(scripts_dir) = active_scripts_dir() {
                    match create_script_file(
                        &scripts_dir,
                        &script_state.new_script_name,
                        script_state.selected_template,
                    ) {
                        Ok(path) => {
                            script_state.refresh_disk_scripts();
                            let _ = script_state.open_file(&path);
                            state.console.info(
                                "Script",
                                format!("Criado {}", path.display()),
                            );
                        }
                        Err(err) => {
                            script_state.compile_feedback = Some(Err(err));
                        }
                    }
                } else {
                    script_state.compile_feedback = Some(Err(
                        "Abra ou crie um projeto antes de salvar scripts em disco.".to_string(),
                    ));
                }
            }
        });
}

fn draw_script_code_pane(
    ui: &mut Ui,
    state: &mut EngineState,
    script_state: &mut ScriptEditorState,
) {
    ui.horizontal_wrapped(|ui| {
        let target_label = match &script_state.target {
            Some(ScriptTarget::Entity(eid)) => {
                let ename = state
                    .scene
                    .get(*eid)
                    .map(|n| n.name.as_str())
                    .unwrap_or("Entidade");
                format!("Entidade: {ename} · {}", script_state.script_name)
            }
            Some(ScriptTarget::File(p)) => format!("Arquivo: {}", p.display()),
            None => "Nenhum script selecionado".to_string(),
        };
        ui.label(
            RichText::new(target_label)
                .strong()
                .color(Color32::from_rgb(120, 215, 255)),
        );
        if script_state.dirty {
            ui.label(RichText::new("(não salvo)").color(Color32::from_rgb(245, 200, 90)));
        }

        ui.separator();

        if ui.button("Validar Sintaxe").clicked() {
            match state.scripts.check_syntax(&script_state.code_buffer) {
                Ok(()) => {
                    script_state.compile_feedback =
                        Some(Ok("Sintaxe Rhai válida!".to_string()));
                }
                Err(err) => {
                    script_state.compile_feedback = Some(Err(err));
                }
            }
        }

        if let Some(ScriptTarget::Entity(eid)) = script_state.target {
            if ui
                .button(
                    RichText::new("Aplicar & Hot-Reload")
                        .color(Color32::from_rgb(115, 235, 145)),
                )
                .clicked()
            {
                let ok = attach_script_to_entity(
                    state,
                    eid,
                    script_state.script_name.clone(),
                    script_state.code_buffer.clone(),
                );
                script_state.dirty = false;
                if ok {
                    script_state.compile_feedback =
                        Some(Ok("Hot-Reload aplicado com sucesso.".to_string()));
                } else {
                    let err = state
                        .scripts
                        .scripts()
                        .get(&eid)
                        .and_then(|c| c.last_error.clone())
                        .unwrap_or_else(|| "Erro ao compilar.".to_string());
                    script_state.compile_feedback = Some(Err(err));
                }
            }

            if let Some(mut enabled) = state
                .scene
                .get(eid)
                .and_then(|n| n.script.as_ref().map(|s| s.enabled))
            {
                if ui.checkbox(&mut enabled, "Ativo").changed() {
                    if let Some(sc) = state.scene.get_mut(eid).and_then(|n| n.script.as_mut()) {
                        sc.enabled = enabled;
                    }
                }
            }

            if ui
                .small_button(RichText::new("Remover").color(Color32::from_rgb(255, 125, 115)))
                .clicked()
            {
                if let Some(node) = state.scene.get_mut(eid) {
                    node.script = None;
                }
                script_state.target = None;
                script_state.code_buffer.clear();
            }
        } else if let Some(sel) = state.selected_entity {
            if ui.button("Anexar ao Selecionado").clicked() {
                let ok = attach_script_to_entity(
                    state,
                    sel,
                    script_state.script_name.clone(),
                    script_state.code_buffer.clone(),
                );
                script_state.open_entity(&state.scene, sel);
                script_state.compile_feedback = Some(if ok {
                    Ok("Anexado ao objeto selecionado.".to_string())
                } else {
                    Err("Erro de compilação ao anexar.".to_string())
                });
            }
        }

        if ui.button("Salvar .rhai").clicked() {
            let save_path_opt = match &script_state.target {
                Some(ScriptTarget::File(p)) => Some(p.clone()),
                _ => active_scripts_dir().map(|dir| {
                    let stem = if script_state.script_name.trim().is_empty() {
                        "script"
                    } else {
                        script_state.script_name.trim()
                    };
                    dir.join(format!("{stem}.rhai"))
                }),
            };
            if let Some(save_path) = save_path_opt {
                if let Some(parent) = save_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match std::fs::write(&save_path, &script_state.code_buffer) {
                    Ok(()) => {
                        script_state.dirty = false;
                        script_state.refresh_disk_scripts();
                        script_state.compile_feedback =
                            Some(Ok(format!("Salvo em {}", save_path.display())));
                        state
                            .console
                            .info("Script", format!("Arquivo salvo: {}", save_path.display()));
                    }
                    Err(err) => {
                        script_state.compile_feedback = Some(Err(format!("Falha ao salvar: {err}")));
                    }
                }
            } else {
                script_state.compile_feedback = Some(Err(
                    "Abra ou crie um projeto antes de salvar scripts em disco.".to_string(),
                ));
            }
        }

        ui.toggle_value(&mut script_state.show_api_ref, "API");
    });

    if let Some(feedback) = &script_state.compile_feedback {
        let (msg, col) = match feedback {
            Ok(s) => (s.as_str(), Color32::from_rgb(115, 235, 145)),
            Err(e) => (e.as_str(), Color32::from_rgb(255, 115, 105)),
        };
        ui.label(RichText::new(msg).monospace().size(11.5).color(col));
    }

    // Line numbers + monospace Rhai code editor
    let line_count = script_state.code_buffer.lines().count().max(1);
    let line_nums: String = (1..=line_count)
        .map(|n| format!("{n:>3}"))
        .collect::<Vec<_>>()
        .join("\n");

    let code_h = ui.available_height().max(80.0);
    ScrollArea::vertical()
        .id_salt("script_editor_code_scroll")
        .max_height(code_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.horizontal_top(|ui| {
                ui.add_enabled(
                    false,
                    TextEdit::multiline(&mut line_nums.as_str())
                        .desired_width(30.0)
                        .font(egui::TextStyle::Monospace)
                        .frame(egui::Frame::NONE),
                );
                let resp = ui.add(
                    TextEdit::multiline(&mut script_state.code_buffer)
                        .code_editor()
                        .desired_width(f32::INFINITY)
                        .desired_rows(12),
                );
                if resp.changed() {
                    script_state.dirty = true;
                }
            });
        });
}

fn draw_script_api_reference(ui: &mut Ui, script_state: &mut ScriptEditorState) {
    ui.label(RichText::new("Referência API Rhai").strong());
    ui.label(
        RichText::new("Clique para inserir no código:")
            .size(11.0)
            .color(Color32::LIGHT_GRAY),
    );
    ui.separator();

    let snippets: &[(&str, &str)] = &[
        ("fn on_start(ctx)", "\nfn on_start(ctx) {\n    \n}\n"),
        ("fn on_update(ctx)", "\nfn on_update(ctx) {\n    \n}\n"),
        (
            "fn on_collision(other, spd)",
            "\nfn on_collision(other_name, impact_speed) {\n    \n}\n",
        ),
        ("move_character(vx, vz, jump, face)", "\n    move_character(vx, vz, jump, true);\n"),
        ("set_player_vy(vy)", "\n    set_player_vy(12.0);\n"),
        ("teleport_player(x, y, z)", "\n    teleport_player(0.0, 1.0, 0.0);\n"),
        ("spawn_object(...)", "\n    spawn_object(\"fireball\", x, y, z, vx, vy, vz, 1.0, 0.3, 0.0, 0.16, 2.2);\n"),
        ("set_hud(line1, line2)", "\n    set_hud(\"Linha 1\", \"Linha 2\");\n"),
        ("set_banner(t, sub)", "\n    set_banner(\"VITÓRIA\", \"Fase Concluída\");\n"),
        ("get_global / add_global", "\n    add_global(\"coins\", 1.0);\n"),
        ("set_child_color(pref, r,g,b)", "\n    set_child_color(\"Marco_Cap\", 1.0, 0.85, 0.1);\n"),
        ("set_enabled(false)", "\n    set_enabled(false);\n"),
        ("translate(x, y, z)", "\n    translate(0.0, 1.0 * ctx.dt, 0.0);\n"),
        ("set_pos(x, y, z)", "\n    set_pos(ctx.pos_x, ctx.pos_y, ctx.pos_z);\n"),
        ("rotate_y(rad)", "\n    rotate_y(1.0 * ctx.dt);\n"),
        ("set_emission(r,g,b,str)", "\n    set_emission(0.2, 0.8, 1.0, 5.0);\n"),
        ("set_color(r, g, b)", "\n    set_color(0.9, 0.3, 0.2);\n"),
        ("apply_impulse(x, y, z)", "\n    apply_impulse(0.0, 5.0, 0.0);\n"),
        ("play_sound(clip, vol)", "\n    play_sound(\"chime\", 0.9);\n"),
        ("is_key_down(\"E\")", "is_key_down(\"E\")"),
        ("is_key_just_pressed(\"E\")", "is_key_just_pressed(\"E\")"),
        ("mouse_delta_x()", "mouse_delta_x()"),
        ("mouse_delta_y()", "mouse_delta_y()"),
        ("scroll_delta()", "scroll_delta()"),
        ("is_cursor_locked()", "is_cursor_locked()"),
        ("set_look_at(x, y, z)", "\n    set_look_at(ctx.player_pos_x, ctx.player_pos_y + 1.5, ctx.player_pos_z);\n"),
        ("set_camera_fov(deg)", "\n    set_camera_fov(58.0);\n"),
    ];

    let ref_h = ui.available_height().max(60.0);
    ScrollArea::vertical()
        .id_salt("script_api_ref_scroll")
        .max_height(ref_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for &(label, snippet) in snippets {
                if ui.small_button(label).clicked() {
                    script_state.code_buffer.push_str(snippet);
                    script_state.dirty = true;
                }
            }
            ui.separator();
            ui.label(
                RichText::new(
                    "Campos de ctx:\nentity_name, time, dt,\npos_x/y/z, player_pos_x/y/z,\ndistance_to_player,\nis_active_character,\nplayer_vy, player_grounded,\ncam_fwd_x/z, cam_right_x/z,\nmove_speed, sprint_speed",
                )
                .monospace()
                .size(10.5)
                .color(Color32::from_rgb(175, 200, 220)),
            );
        });
}
