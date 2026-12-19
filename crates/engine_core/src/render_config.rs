//! Path-tracer integrator, denoiser, sky, and tone-mapping configuration.

use serde::{Deserialize, Serialize};

/// Viewport rendering pipeline mode (fast hardware rasterization for editing vs full GPU path tracer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ViewportRenderMode {
    Raster,
    #[default]
    PathTracer,
}

impl ViewportRenderMode {
    /// Human-readable UI label for this viewport mode.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Raster => "Rasterização",
            Self::PathTracer => "Path Tracer",
        }
    }

    /// Slice of all available viewport modes in display order.
    pub fn all() -> &'static [ViewportRenderMode] {
        &[Self::Raster, Self::PathTracer]
    }
}

/// Path tracing light transport integrator algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IntegratorMode {
    ReStirPT,
    ReStirPTEnhanced,
    ReStirDI,
    PathTracingNEE,
    PurePathTracing,
}

impl IntegratorMode {
    /// Human-readable UI label for this integrator mode.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::ReStirPT => "ReSTIR PT",
            Self::ReStirPTEnhanced => "ReSTIR PT Enhanced",
            Self::ReStirDI => "ReSTIR DI",
            Self::PathTracingNEE => "Path Tracing + NEE",
            Self::PurePathTracing => "Pure Path Tracing (MIS)",
        }
    }

    /// Slice of all available integrator modes in display order.
    pub fn all() -> &'static [IntegratorMode] {
        &[
            Self::ReStirPT,
            Self::ReStirPTEnhanced,
            Self::ReStirDI,
            Self::PathTracingNEE,
            Self::PurePathTracing,
        ]
    }
}

/// Denoising backend for the GPU path tracer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DenoiserMode {
    Off,
    #[default]
    Svgf,
    OptixAi,
    Reblur,
}

impl DenoiserMode {
    /// Human-readable UI label for this denoiser mode.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Off => "Desligado",
            Self::Svgf => "NRD ReLAX / SVGF",
            Self::OptixAi => "NVIDIA OptiX AI",
            Self::Reblur => "REBLUR-inspired (WGSL)",
        }
    }

    /// Slice of all available denoiser modes in display order.
    pub fn all() -> &'static [DenoiserMode] {
        &[Self::Off, Self::Svgf, Self::OptixAi, Self::Reblur]
    }
}

/// HDR-to-LDR display tone-mapping operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ToneMapMode {
    AgX,
    AcesFilmic,
    Reinhard,
}

impl ToneMapMode {
    /// Human-readable UI label for this tone-mapping operator.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::AgX => "AgX",
            Self::AcesFilmic => "ACES Filmic",
            Self::Reinhard => "Reinhard",
        }
    }

    /// Slice of all available tone-mapping modes in display order.
    pub fn all() -> &'static [ToneMapMode] {
        &[Self::AgX, Self::AcesFilmic, Self::Reinhard]
    }
}

fn default_play_mode_use_pathtracer() -> bool {
    true
}

fn default_play_window_width() -> u32 {
    888
}

fn default_play_window_height() -> u32 {
    500
}

/// Runtime-tunable configuration for the GPU path tracer and post-processing pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderConfig {
    #[serde(default)]
    pub viewport_mode: ViewportRenderMode,
    #[serde(default = "default_play_mode_use_pathtracer")]
    pub play_mode_use_pathtracer: bool,
    #[serde(default = "default_play_window_width")]
    pub play_window_width: u32,
    #[serde(default = "default_play_window_height")]
    pub play_window_height: u32,
    pub integrator: IntegratorMode,
    pub max_bounces: u32,
    pub spp_per_frame: u32,
    pub resolution_scale: f32,
    pub restir_temporal: bool,
    pub restir_spatial: bool,
    pub restir_m_cap: u32,
    pub restir_spatial_taps: u32,
    pub restir_spatial_radius: f32,
    pub enable_denoiser: bool,
    #[serde(default)]
    pub denoiser_mode: DenoiserMode,
    pub denoise_iterations: u32,
    pub progressive_accumulate: bool,
    pub russian_roulette: bool,
    pub firefly_clamp: f32,
    pub exposure: f32,
    pub tonemap: ToneMapMode,
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    pub sun_intensity: f32,
    pub sky_intensity: f32,
    pub dof_aperture: f32,
    pub dof_focus_dist: f32,
}

impl Default for RenderConfig {
    fn default() -> Self {
        // Canonical ReSTIR DI (Bitterli et al. 2020) + ReSTIR PT (Lin et al. 2022) defaults.
        Self {
            viewport_mode: ViewportRenderMode::PathTracer,
            play_mode_use_pathtracer: true,
            play_window_width: 888,
            play_window_height: 500,
            integrator: IntegratorMode::ReStirPT,
            max_bounces: 4,
            spp_per_frame: 1,
            resolution_scale: 1.0,
            restir_temporal: true,
            restir_spatial: true,
            restir_m_cap: 20,
            restir_spatial_taps: 5,
            restir_spatial_radius: 30.0,
            enable_denoiser: true,
            denoiser_mode: DenoiserMode::Svgf,
            denoise_iterations: 4,
            progressive_accumulate: true,
            russian_roulette: true,
            firefly_clamp: 20.0,
            exposure: 1.0,
            tonemap: ToneMapMode::AgX,
            sun_elevation_deg: 38.0,
            sun_azimuth_deg: 132.0,
            sun_intensity: 5.5,
            sky_intensity: 0.75,
            dof_aperture: 0.0,
            dof_focus_dist: 6.0,
        }
    }
}

impl RenderConfig {
    /// Effective denoiser backend honoring legacy `enable_denoiser` flag.
    pub fn effective_denoiser(&self) -> DenoiserMode {
        if !self.enable_denoiser {
            DenoiserMode::Off
        } else {
            self.denoiser_mode
        }
    }

    /// Restores the canonical ReSTIR paper parameters (M-cap = 20, 5 spatial taps,
    /// 30 px radius, 4 bounces, SVGF enabled), preserving `viewport_mode`,
    /// `play_mode_use_pathtracer`, `play_window_*`, and `denoiser_mode`.
    pub fn apply_restir_paper_defaults(&mut self) {
        let vm = self.viewport_mode;
        let pm = self.play_mode_use_pathtracer;
        let pw = self.play_window_width;
        let ph = self.play_window_height;
        let dm = self.denoiser_mode;
        *self = Self {
            viewport_mode: vm,
            play_mode_use_pathtracer: pm,
            play_window_width: pw,
            play_window_height: ph,
            denoiser_mode: dm,
            ..Self::default()
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_config_defaults_and_enum_lists() {
        let cfg = RenderConfig::default();
        assert_eq!(cfg.integrator, IntegratorMode::ReStirPT);
        assert_eq!(cfg.max_bounces, 4);
        assert_eq!(cfg.restir_m_cap, 20);
        assert_eq!(cfg.restir_spatial_taps, 5);
        assert!((cfg.restir_spatial_radius - 30.0).abs() < 1e-4);
        assert_eq!(cfg.tonemap, ToneMapMode::AgX);
        assert!(cfg.play_mode_use_pathtracer);
        assert_eq!(cfg.play_window_width, 888);
        assert_eq!(cfg.play_window_height, 500);
        assert!(cfg.restir_temporal);
        assert!(cfg.restir_spatial);
        assert!(cfg.enable_denoiser);
        assert_eq!(cfg.effective_denoiser(), DenoiserMode::Svgf);

        assert_eq!(IntegratorMode::all().len(), 5);
        assert_eq!(DenoiserMode::all().len(), 4);
        assert_eq!(ToneMapMode::all().len(), 3);
        for mode in IntegratorMode::all() {
            assert!(!mode.display_name().is_empty());
        }
        for dm in DenoiserMode::all() {
            assert!(!dm.display_name().is_empty());
        }
        for tm in ToneMapMode::all() {
            assert!(!tm.display_name().is_empty());
        }

        let mut optix_cfg = cfg.clone();
        optix_cfg.denoiser_mode = DenoiserMode::OptixAi;
        assert_eq!(optix_cfg.effective_denoiser(), DenoiserMode::OptixAi);
        optix_cfg.enable_denoiser = false;
        assert_eq!(optix_cfg.effective_denoiser(), DenoiserMode::Off);

        // Legacy JSON missing `denoiser_mode` defaults cleanly to `Svgf`.
        let mut json_val = serde_json::to_value(&cfg).unwrap();
        json_val.as_object_mut().unwrap().remove("denoiser_mode");
        let parsed: RenderConfig = serde_json::from_value(json_val).unwrap();
        assert_eq!(parsed.denoiser_mode, DenoiserMode::Svgf);
    }
}
