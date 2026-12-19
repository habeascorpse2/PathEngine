//! Command-line argument parsing for PathGame Studio and headless screenshot mode.

use std::path::PathBuf;

use engine_core::{DenoiserMode, IntegratorMode, ToneMapMode, ViewportRenderMode};

/// Target playable hero to highlight in headless or initial framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CliCharacter {
    #[default]
    Marco,
    Aegis,
    Lyra,
}

/// Target built-in scene for headless screenshot verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CliScene {
    #[default]
    World1_1,
    Courtyard,
    DeadSpace,
}

/// Parsed command-line options for `pathgame_engine`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliArgs {
    pub screenshot: Option<PathBuf>,
    pub scene: CliScene,
    pub viewport_mode: ViewportRenderMode,
    pub integrator: IntegratorMode,
    pub frames: u32,
    pub width: u32,
    pub height: u32,
    pub character: CliCharacter,
    pub denoiser: bool,
    pub denoiser_mode: DenoiserMode,
    pub tonemap: ToneMapMode,
    pub export_example: Option<PathBuf>,
    pub export_deadspace: Option<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            screenshot: None,
            scene: CliScene::World1_1,
            viewport_mode: ViewportRenderMode::PathTracer,
            integrator: IntegratorMode::ReStirPT,
            frames: 16,
            width: 1280,
            height: 720,
            character: CliCharacter::Marco,
            denoiser: true,
            denoiser_mode: DenoiserMode::Svgf,
            tonemap: ToneMapMode::AgX,
            export_example: None,
            export_deadspace: None,
        }
    }
}

/// Parses CLI arguments (excluding argv[0]).
pub fn parse_cli_args(args: &[String]) -> Result<CliArgs, String> {
    let mut out = CliArgs::default();
    let mut i = 0;

    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: usize, name: &str| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("Missing value for {name}"))
        };

        match flag {
            "--screenshot" => {
                let v = next_val(i, "--screenshot")?;
                out.screenshot = Some(PathBuf::from(v));
                i += 2;
            }
            "--scene" => {
                let v = next_val(i, "--scene")?;
                out.scene = match v.to_ascii_lowercase().as_str() {
                    "world1-1" | "world1_1" | "1-1" | "mario" => CliScene::World1_1,
                    "courtyard" | "patio" | "showcase" => CliScene::Courtyard,
                    "deadspace" | "acheron" | "scifi" | "sci-fi" => CliScene::DeadSpace,
                    other => {
                        return Err(format!(
                            "Invalid --scene '{other}' (expected world1-1|courtyard|deadspace)"
                        ));
                    }
                };
                i += 2;
            }
            "--mode" => {
                let v = next_val(i, "--mode")?;
                out.viewport_mode = match v.to_ascii_lowercase().as_str() {
                    "raster" | "rasterization" => ViewportRenderMode::Raster,
                    "pathtracer" | "path-tracer" | "pt" => ViewportRenderMode::PathTracer,
                    other => {
                        return Err(format!(
                            "Invalid --mode '{other}' (expected raster|pathtracer)"
                        ));
                    }
                };
                i += 2;
            }
            "--integrator" => {
                let v = next_val(i, "--integrator")?;
                out.integrator = match v.to_ascii_lowercase().as_str() {
                    "restir-pt" | "restir_pt" => IntegratorMode::ReStirPT,
                    "restir-pt-enhanced" | "restir_pt_enhanced" | "restir-enhanced" => IntegratorMode::ReStirPTEnhanced,
                    "restir-di" | "restir_di" => IntegratorMode::ReStirDI,
                    "pt-nee" | "pt_nee" | "nee" => IntegratorMode::PathTracingNEE,
                    "pt-pure" | "pt_pure" | "pure" => IntegratorMode::PurePathTracing,
                    other => {
                        return Err(format!(
                            "Invalid --integrator '{other}' (expected restir-pt|restir-pt-enhanced|restir-di|pt-nee|pt-pure)"
                        ));
                    }
                };
                i += 2;
            }
            "--frames" => {
                let v = next_val(i, "--frames")?;
                let parsed: u32 = v
                    .parse()
                    .map_err(|e| format!("Invalid --frames '{v}': {e}"))?;
                if parsed == 0 {
                    return Err("--frames must be >= 1".to_string());
                }
                out.frames = parsed;
                i += 2;
            }
            "--width" => {
                let v = next_val(i, "--width")?;
                let parsed: u32 = v
                    .parse()
                    .map_err(|e| format!("Invalid --width '{v}': {e}"))?;
                if parsed < 16 {
                    return Err("--width must be >= 16".to_string());
                }
                out.width = parsed;
                i += 2;
            }
            "--height" => {
                let v = next_val(i, "--height")?;
                let parsed: u32 = v
                    .parse()
                    .map_err(|e| format!("Invalid --height '{v}': {e}"))?;
                if parsed < 16 {
                    return Err("--height must be >= 16".to_string());
                }
                out.height = parsed;
                i += 2;
            }
            "--character" => {
                let v = next_val(i, "--character")?;
                out.character = match v.to_ascii_lowercase().as_str() {
                    "marco" => CliCharacter::Marco,
                    "aegis" => CliCharacter::Aegis,
                    "lyra" => CliCharacter::Lyra,
                    other => {
                        return Err(format!(
                            "Invalid --character '{other}' (expected marco|aegis|lyra)"
                        ));
                    }
                };
                i += 2;
            }
            "--denoiser" => {
                let v = next_val(i, "--denoiser")?;
                match v.to_ascii_lowercase().as_str() {
                    "on" | "true" | "1" | "svgf" => {
                        out.denoiser = true;
                        out.denoiser_mode = DenoiserMode::Svgf;
                    }
                    "optix" | "optix-ai" | "optix_ai" | "ai" => {
                        out.denoiser = true;
                        out.denoiser_mode = DenoiserMode::OptixAi;
                    }
                    "reblur" | "reblur-wgsl" => {
                        out.denoiser = true;
                        out.denoiser_mode = DenoiserMode::Reblur;
                    }
                    "off" | "false" | "0" => {
                        out.denoiser = false;
                        out.denoiser_mode = DenoiserMode::Off;
                    }
                    other => {
                        return Err(format!(
                            "Invalid --denoiser '{other}' (expected on|off|svgf|optix|reblur)"
                        ));
                    }
                }
                i += 2;
            }
            "--tonemap" => {
                let v = next_val(i, "--tonemap")?;
                out.tonemap = match v.to_ascii_lowercase().as_str() {
                    "agx" => ToneMapMode::AgX,
                    "aces" | "aces-filmic" => ToneMapMode::AcesFilmic,
                    "reinhard" => ToneMapMode::Reinhard,
                    other => {
                        return Err(format!(
                            "Invalid --tonemap '{other}' (expected agx|aces|reinhard)"
                        ));
                    }
                };
                i += 2;
            }
            "--export-example" => {
                let v = next_val(i, "--export-example")?;
                out.export_example = Some(PathBuf::from(v));
                i += 2;
            }
            "--export-deadspace" => {
                let v = next_val(i, "--export-deadspace")?;
                out.export_deadspace = Some(PathBuf::from(v));
                i += 2;
            }
            "--help" | "-h" => {
                return Err(help_text());
            }
            unknown => {
                return Err(format!("Unknown argument '{unknown}'\n\n{}", help_text()));
            }
        }
    }

    Ok(out)
}

pub fn help_text() -> String {
    [
        "PathGame Engine — Pátio Prismático (ReSTIR-PT)",
        "Usage: pathgame_engine [OPTIONS]",
        "  --screenshot <path>        Render headless and save PNG without opening a window",
        "  --scene <world1-1|courtyard|deadspace> Built-in scene preset (default: world1-1)",
        "  --mode <raster|pathtracer> Viewport pipeline mode for screenshot (default: pathtracer)",
        "  --integrator <mode>        restir-pt | restir-pt-enhanced | restir-di | pt-nee | pt-pure (default: restir-pt)",
        "  --frames <N>               Number of accumulation frames (default: 16)",
        "  --width <W>                Render width in pixels (default: 1280)",
        "  --height <H>               Render height in pixels (default: 720)",
        "  --character <marco|aegis|lyra> Target character & framing (default: marco)",
        "  --denoiser <mode>          on | off | svgf | optix | reblur (default: svgf)",
        "  --tonemap <mode>           agx | aces | reinhard (default: agx)",
        "  --export-example <dir>     Exporta projeto de exemplo completo para <dir>",
        "  --export-deadspace <dir>   Exporta cena sci-fi USG Acheron para <dir>",
    ]
    .join("\n")
}
