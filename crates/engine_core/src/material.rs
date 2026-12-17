//! Principled Disney BSDF (Burley 2012 / 2015) material definition and presets.

use serde::{Deserialize, Serialize};

use crate::id::TextureId;

/// Full Disney Principled BSDF material parameters (Burley 2012/2015) with texture slots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisneyMaterial {
    pub name: String,
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub subsurface: f32,
    pub specular: f32,
    pub specular_tint: f32,
    pub anisotropic: f32,
    pub sheen: f32,
    pub sheen_tint: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub ior: f32,
    pub transmission: f32,
    pub emission: [f32; 3],
    pub emission_strength: f32,
    pub normal_scale: f32,
    pub base_color_tex: Option<TextureId>,
    pub normal_tex: Option<TextureId>,
    pub metallic_roughness_tex: Option<TextureId>,
    pub emissive_tex: Option<TextureId>,
}

impl Default for DisneyMaterial {
    fn default() -> Self {
        Self {
            name: "Default".to_string(),
            base_color: [0.8, 0.8, 0.8],
            metallic: 0.0,
            roughness: 0.5,
            subsurface: 0.0,
            specular: 0.5,
            specular_tint: 0.0,
            anisotropic: 0.0,
            sheen: 0.0,
            sheen_tint: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.03,
            ior: 1.5,
            transmission: 0.0,
            emission: [0.0, 0.0, 0.0],
            emission_strength: 0.0,
            normal_scale: 1.0,
            base_color_tex: None,
            normal_tex: None,
            metallic_roughness_tex: None,
            emissive_tex: None,
        }
    }
}

impl DisneyMaterial {
    /// Polished 24k gold conductor preset.
    pub fn gold() -> Self {
        Self {
            name: "Gold".to_string(),
            base_color: [1.0, 0.78, 0.34],
            metallic: 1.0,
            roughness: 0.18,
            ..Self::default()
        }
    }

    /// Anisotropic brushed stainless steel preset.
    pub fn brushed_steel() -> Self {
        Self {
            name: "Brushed Steel".to_string(),
            base_color: [0.78, 0.80, 0.82],
            metallic: 1.0,
            roughness: 0.32,
            anisotropic: 0.7,
            ..Self::default()
        }
    }

    /// Automotive-style glossy clearcoat paint preset.
    pub fn clearcoat_paint(color: [f32; 3]) -> Self {
        Self {
            name: "Clearcoat Paint".to_string(),
            base_color: color,
            metallic: 0.15,
            roughness: 0.35,
            clearcoat: 1.0,
            clearcoat_roughness: 0.04,
            ..Self::default()
        }
    }

    /// Refractive clear crystal glass preset.
    pub fn crystal_glass() -> Self {
        Self {
            name: "Crystal Glass".to_string(),
            base_color: [0.98, 0.99, 1.0],
            metallic: 0.0,
            roughness: 0.02,
            specular: 0.5,
            ior: 1.52,
            transmission: 1.0,
            ..Self::default()
        }
    }

    /// Soft velvet fabric preset with grazing retro-reflective sheen.
    pub fn velvet_cloth(color: [f32; 3]) -> Self {
        Self {
            name: "Velvet Cloth".to_string(),
            base_color: color,
            metallic: 0.0,
            roughness: 0.85,
            specular: 0.2,
            sheen: 1.0,
            sheen_tint: 0.6,
            ..Self::default()
        }
    }

    /// Translucent subsurface-scattering jade stone preset.
    pub fn subsurface_jade() -> Self {
        Self {
            name: "Subsurface Jade".to_string(),
            base_color: [0.18, 0.62, 0.42],
            metallic: 0.0,
            roughness: 0.28,
            subsurface: 0.85,
            ior: 1.66,
            ..Self::default()
        }
    }

    /// Emissive lantern material preset.
    pub fn emissive_lantern(color: [f32; 3], strength: f32) -> Self {
        Self {
            name: "Emissive Lantern".to_string(),
            base_color: color,
            roughness: 0.4,
            emission: color,
            emission_strength: strength,
            ..Self::default()
        }
    }

    /// Polished marble stone preset with subtle subsurface scattering and clearcoat.
    pub fn stone_marble() -> Self {
        Self {
            name: "Stone Marble".to_string(),
            base_color: [0.88, 0.86, 0.82],
            metallic: 0.0,
            roughness: 0.22,
            subsurface: 0.15,
            clearcoat: 0.25,
            clearcoat_roughness: 0.1,
            ior: 1.49,
            ..Self::default()
        }
    }
}

/// Curated category for built-in Disney Principled PBR material presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaterialPresetCategory {
    #[default]
    All,
    Transparent,
    Metals,
    PaintsDielectrics,
    NaturalFabric,
    Emissive,
}

impl MaterialPresetCategory {
    pub fn label(&self) -> &'static str {
        match self {
            Self::All => "Todos",
            Self::Transparent => "Transparentes",
            Self::Metals => "Metais",
            Self::PaintsDielectrics => "Pinturas / Dielétricos",
            Self::NaturalFabric => "Naturais / Tecidos",
            Self::Emissive => "Emissivos",
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::All,
            Self::Transparent,
            Self::Metals,
            Self::PaintsDielectrics,
            Self::NaturalFabric,
            Self::Emissive,
        ]
    }
}

/// Named built-in Disney PBR preset entry.
#[derive(Debug, Clone, Copy)]
pub struct MaterialPresetEntry {
    pub name: &'static str,
    pub category: MaterialPresetCategory,
    pub build: fn() -> DisneyMaterial,
}

macro_rules! mat_preset {
    ($name:expr, $cat:expr, $fn_name:ident, $body:expr) => {
        fn $fn_name() -> DisneyMaterial {
            let mut m = $body;
            m.name = $name.to_string();
            m
        }
    };
}

mat_preset!("Vidro Claro", MaterialPresetCategory::Transparent, p_glass_clear, DisneyMaterial::crystal_glass());
mat_preset!(
    "Vidro Fosco",
    MaterialPresetCategory::Transparent,
    p_glass_frosted,
    DisneyMaterial {
        base_color: [0.92, 0.96, 0.99],
        roughness: 0.28,
        ior: 1.50,
        transmission: 0.92,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Água Cristalina",
    MaterialPresetCategory::Transparent,
    p_water,
    DisneyMaterial {
        base_color: [0.76, 0.94, 1.0],
        roughness: 0.02,
        ior: 1.333,
        transmission: 0.98,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Cristal / Diamante",
    MaterialPresetCategory::Transparent,
    p_diamond,
    DisneyMaterial {
        base_color: [0.97, 0.99, 1.0],
        roughness: 0.01,
        specular: 0.85,
        ior: 2.417,
        transmission: 0.99,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Vidro Esmeralda",
    MaterialPresetCategory::Transparent,
    p_emerald_glass,
    DisneyMaterial {
        base_color: [0.16, 0.86, 0.45],
        roughness: 0.04,
        ior: 1.57,
        transmission: 0.94,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Vidro Rubi",
    MaterialPresetCategory::Transparent,
    p_ruby_glass,
    DisneyMaterial {
        base_color: [0.92, 0.14, 0.22],
        roughness: 0.04,
        ior: 1.55,
        transmission: 0.92,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Resina Âmbar",
    MaterialPresetCategory::Transparent,
    p_amber_resin,
    DisneyMaterial {
        base_color: [0.96, 0.60, 0.14],
        roughness: 0.12,
        subsurface: 0.22,
        ior: 1.54,
        transmission: 0.86,
        ..DisneyMaterial::default()
    }
);
mat_preset!("Ouro 24k", MaterialPresetCategory::Metals, p_gold, DisneyMaterial::gold());
mat_preset!(
    "Prata Polida",
    MaterialPresetCategory::Metals,
    p_silver,
    DisneyMaterial {
        base_color: [0.96, 0.96, 0.98],
        metallic: 1.0,
        roughness: 0.08,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Cobre",
    MaterialPresetCategory::Metals,
    p_copper,
    DisneyMaterial {
        base_color: [0.95, 0.56, 0.42],
        metallic: 1.0,
        roughness: 0.20,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Bronze",
    MaterialPresetCategory::Metals,
    p_bronze,
    DisneyMaterial {
        base_color: [0.76, 0.52, 0.28],
        metallic: 1.0,
        roughness: 0.28,
        anisotropic: 0.3,
        ..DisneyMaterial::default()
    }
);
mat_preset!("Aço Escovado", MaterialPresetCategory::Metals, p_steel, DisneyMaterial::brushed_steel());
mat_preset!(
    "Cromo Espelhado",
    MaterialPresetCategory::Metals,
    p_chrome,
    DisneyMaterial {
        base_color: [0.94, 0.95, 0.97],
        metallic: 1.0,
        roughness: 0.02,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Alumínio",
    MaterialPresetCategory::Metals,
    p_aluminum,
    DisneyMaterial {
        base_color: [0.85, 0.87, 0.90],
        metallic: 1.0,
        roughness: 0.24,
        anisotropic: 0.45,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Ferro Fundido",
    MaterialPresetCategory::Metals,
    p_cast_iron,
    DisneyMaterial {
        base_color: [0.24, 0.25, 0.27],
        metallic: 0.92,
        roughness: 0.62,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Pintura Automotiva Vermelha",
    MaterialPresetCategory::PaintsDielectrics,
    p_car_red,
    DisneyMaterial::clearcoat_paint([0.68, 0.04, 0.05])
);
mat_preset!(
    "Pintura Metálica Azul",
    MaterialPresetCategory::PaintsDielectrics,
    p_car_blue,
    DisneyMaterial {
        base_color: [0.07, 0.26, 0.78],
        metallic: 0.55,
        roughness: 0.26,
        clearcoat: 1.0,
        clearcoat_roughness: 0.03,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Cerâmica Esmaltada",
    MaterialPresetCategory::PaintsDielectrics,
    p_ceramic,
    DisneyMaterial {
        base_color: [0.94, 0.93, 0.90],
        roughness: 0.14,
        clearcoat: 0.85,
        clearcoat_roughness: 0.04,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Plástico Glossy",
    MaterialPresetCategory::PaintsDielectrics,
    p_plastic,
    DisneyMaterial {
        base_color: [0.16, 0.58, 0.92],
        roughness: 0.24,
        specular: 0.65,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Borracha Fosca",
    MaterialPresetCategory::PaintsDielectrics,
    p_rubber,
    DisneyMaterial {
        base_color: [0.11, 0.12, 0.14],
        roughness: 0.88,
        specular: 0.25,
        ..DisneyMaterial::default()
    }
);
mat_preset!("Mármore Branco", MaterialPresetCategory::NaturalFabric, p_marble, DisneyMaterial::stone_marble());
mat_preset!(
    "Madeira Carvalho",
    MaterialPresetCategory::NaturalFabric,
    p_oak,
    DisneyMaterial {
        base_color: [0.46, 0.28, 0.14],
        roughness: 0.58,
        anisotropic: 0.35,
        clearcoat: 0.15,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Pedra Basalto",
    MaterialPresetCategory::NaturalFabric,
    p_basalt,
    DisneyMaterial {
        base_color: [0.22, 0.23, 0.25],
        roughness: 0.82,
        specular: 0.35,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Veludo Real",
    MaterialPresetCategory::NaturalFabric,
    p_velvet,
    DisneyMaterial::velvet_cloth([0.38, 0.06, 0.48])
);
mat_preset!("Jade Subsurface", MaterialPresetCategory::NaturalFabric, p_jade, DisneyMaterial::subsurface_jade());
mat_preset!(
    "Pele Subsurface",
    MaterialPresetCategory::NaturalFabric,
    p_skin,
    DisneyMaterial {
        base_color: [0.88, 0.64, 0.52],
        roughness: 0.44,
        subsurface: 0.72,
        specular: 0.38,
        ..DisneyMaterial::default()
    }
);
mat_preset!(
    "Neon Ciano",
    MaterialPresetCategory::Emissive,
    p_neon_cyan,
    DisneyMaterial::emissive_lantern([0.15, 0.88, 1.0], 8.5)
);
mat_preset!(
    "Neon Âmbar",
    MaterialPresetCategory::Emissive,
    p_neon_amber,
    DisneyMaterial::emissive_lantern([1.0, 0.60, 0.16], 7.0)
);
mat_preset!(
    "Lava Incandescente",
    MaterialPresetCategory::Emissive,
    p_lava,
    DisneyMaterial {
        base_color: [0.18, 0.05, 0.03],
        roughness: 0.72,
        emission: [1.0, 0.28, 0.04],
        emission_strength: 10.0,
        ..DisneyMaterial::default()
    }
);

pub const MATERIAL_PRESET_CATALOG: &[MaterialPresetEntry] = &[
    MaterialPresetEntry { name: "Vidro Claro", category: MaterialPresetCategory::Transparent, build: p_glass_clear },
    MaterialPresetEntry { name: "Vidro Fosco", category: MaterialPresetCategory::Transparent, build: p_glass_frosted },
    MaterialPresetEntry { name: "Água Cristalina", category: MaterialPresetCategory::Transparent, build: p_water },
    MaterialPresetEntry { name: "Cristal / Diamante", category: MaterialPresetCategory::Transparent, build: p_diamond },
    MaterialPresetEntry { name: "Vidro Esmeralda", category: MaterialPresetCategory::Transparent, build: p_emerald_glass },
    MaterialPresetEntry { name: "Vidro Rubi", category: MaterialPresetCategory::Transparent, build: p_ruby_glass },
    MaterialPresetEntry { name: "Resina Âmbar", category: MaterialPresetCategory::Transparent, build: p_amber_resin },
    MaterialPresetEntry { name: "Ouro 24k", category: MaterialPresetCategory::Metals, build: p_gold },
    MaterialPresetEntry { name: "Prata Polida", category: MaterialPresetCategory::Metals, build: p_silver },
    MaterialPresetEntry { name: "Cobre", category: MaterialPresetCategory::Metals, build: p_copper },
    MaterialPresetEntry { name: "Bronze", category: MaterialPresetCategory::Metals, build: p_bronze },
    MaterialPresetEntry { name: "Aço Escovado", category: MaterialPresetCategory::Metals, build: p_steel },
    MaterialPresetEntry { name: "Cromo Espelhado", category: MaterialPresetCategory::Metals, build: p_chrome },
    MaterialPresetEntry { name: "Alumínio", category: MaterialPresetCategory::Metals, build: p_aluminum },
    MaterialPresetEntry { name: "Ferro Fundido", category: MaterialPresetCategory::Metals, build: p_cast_iron },
    MaterialPresetEntry { name: "Pintura Automotiva Vermelha", category: MaterialPresetCategory::PaintsDielectrics, build: p_car_red },
    MaterialPresetEntry { name: "Pintura Metálica Azul", category: MaterialPresetCategory::PaintsDielectrics, build: p_car_blue },
    MaterialPresetEntry { name: "Cerâmica Esmaltada", category: MaterialPresetCategory::PaintsDielectrics, build: p_ceramic },
    MaterialPresetEntry { name: "Plástico Glossy", category: MaterialPresetCategory::PaintsDielectrics, build: p_plastic },
    MaterialPresetEntry { name: "Borracha Fosca", category: MaterialPresetCategory::PaintsDielectrics, build: p_rubber },
    MaterialPresetEntry { name: "Mármore Branco", category: MaterialPresetCategory::NaturalFabric, build: p_marble },
    MaterialPresetEntry { name: "Madeira Carvalho", category: MaterialPresetCategory::NaturalFabric, build: p_oak },
    MaterialPresetEntry { name: "Pedra Basalto", category: MaterialPresetCategory::NaturalFabric, build: p_basalt },
    MaterialPresetEntry { name: "Veludo Real", category: MaterialPresetCategory::NaturalFabric, build: p_velvet },
    MaterialPresetEntry { name: "Jade Subsurface", category: MaterialPresetCategory::NaturalFabric, build: p_jade },
    MaterialPresetEntry { name: "Pele Subsurface", category: MaterialPresetCategory::NaturalFabric, build: p_skin },
    MaterialPresetEntry { name: "Neon Ciano", category: MaterialPresetCategory::Emissive, build: p_neon_cyan },
    MaterialPresetEntry { name: "Neon Âmbar", category: MaterialPresetCategory::Emissive, build: p_neon_amber },
    MaterialPresetEntry { name: "Lava Incandescente", category: MaterialPresetCategory::Emissive, build: p_lava },
];

impl DisneyMaterial {
    /// Returns the built-in catalog of 29 curated Disney Principled PBR presets (including transparents).
    pub fn preset_catalog() -> &'static [MaterialPresetEntry] {
        MATERIAL_PRESET_CATALOG
    }

    /// Instantiates a curated preset by name (supports both new catalog names and legacy short names).
    pub fn preset_by_name(name: &str) -> Option<Self> {
        if let Some(entry) = MATERIAL_PRESET_CATALOG.iter().find(|e| e.name == name) {
            return Some((entry.build)());
        }
        match name {
            "Ouro" => Some(p_gold()),
            "Pintura Clearcoat" => Some(p_car_red()),
            "Vidro Cristal" => Some(p_glass_clear()),
            "Veludo" => Some(p_velvet()),
            "Mármore" => Some(p_marble()),
            "Lanterna Emissiva" => Some(p_neon_amber()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_material_baseline() {
        let m = DisneyMaterial::default();
        assert_eq!(m.specular, 0.5);
        assert_eq!(m.ior, 1.5);
        assert_eq!(m.normal_scale, 1.0);
        assert_eq!(m.emission_strength, 0.0);
        assert!(m.base_color_tex.is_none());
    }

    #[test]
    fn material_presets_distinct_properties() {
        let gold = DisneyMaterial::gold();
        assert_eq!(gold.metallic, 1.0);
        assert!(gold.base_color[0] > gold.base_color[2]);

        let steel = DisneyMaterial::brushed_steel();
        assert_eq!(steel.metallic, 1.0);
        assert!(steel.anisotropic > 0.5);

        let paint = DisneyMaterial::clearcoat_paint([0.8, 0.1, 0.1]);
        assert_eq!(paint.clearcoat, 1.0);
        assert_eq!(paint.base_color, [0.8, 0.1, 0.1]);

        let glass = DisneyMaterial::crystal_glass();
        assert_eq!(glass.transmission, 1.0);
        assert!(glass.ior > 1.4);
        assert!(glass.roughness < 0.05);

        let velvet = DisneyMaterial::velvet_cloth([0.4, 0.05, 0.2]);
        assert_eq!(velvet.sheen, 1.0);
        assert!(velvet.roughness > 0.7);

        let jade = DisneyMaterial::subsurface_jade();
        assert!(jade.subsurface > 0.5);

        let lantern = DisneyMaterial::emissive_lantern([1.0, 0.6, 0.2], 12.0);
        assert_eq!(lantern.emission, [1.0, 0.6, 0.2]);
        assert_eq!(lantern.emission_strength, 12.0);

        let marble = DisneyMaterial::stone_marble();
        assert!(marble.subsurface > 0.0);
        assert!(marble.clearcoat > 0.0);
    }
}
