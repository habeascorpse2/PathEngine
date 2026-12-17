//! Light source definitions for direct and path-traced illumination.

use serde::{Deserialize, Serialize};

/// Geometric and emission type of a scene light source.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LightKind {
    Directional,
    Point,
    Spot,
    AreaQuad { width: f32, height: f32 },
}

/// Light emission parameters attached to a scene entity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightData {
    pub kind: LightKind,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone: f32,
    pub outer_cone: f32,
}

impl Default for LightData {
    fn default() -> Self {
        Self {
            kind: LightKind::Point,
            color: [1.0, 1.0, 1.0],
            intensity: 10.0,
            range: 20.0,
            inner_cone: 0.3,
            outer_cone: 0.6,
        }
    }
}
