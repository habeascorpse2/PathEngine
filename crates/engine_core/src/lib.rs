//! Core data types, math primitives, materials, geometry, input, and render configuration
//! shared across all PathGame subsystems.

pub mod animation;
pub mod camera;
pub mod id;
pub mod input;
pub mod light;
pub mod material;
pub mod math;
pub mod mesh;
pub mod render_config;

pub use animation::{AnimationClip, Interpolation, Joint, JointChannel, KeyframeTrack, Skeleton};
pub use camera::CameraState;
pub use id::{ClipId, EntityId, MaterialId, MeshId, SkeletonId, TextureId};
pub use input::{InputState, KeyCode, MouseButton};
pub use light::{LightData, LightKind};
pub use material::{DisneyMaterial, MaterialPresetCategory, MaterialPresetEntry};
pub use math::{Aabb, Ray, Transform};
pub use mesh::{MeshData, SkinWeights, TextureData, Vertex};
pub use render_config::{
    DenoiserMode, IntegratorMode, RenderConfig, ToneMapMode, ViewportRenderMode,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat4, Quat, Vec3};

    #[test]
    fn serde_json_roundtrip_core_types() {
        let id = EntityId(42);
        assert_eq!(serde_json::from_str::<EntityId>(&serde_json::to_string(&id).unwrap()).unwrap(), id);

        let mat = DisneyMaterial::clearcoat_paint([0.2, 0.4, 0.8]);
        assert_eq!(
            serde_json::from_str::<DisneyMaterial>(&serde_json::to_string(&mat).unwrap()).unwrap(),
            mat
        );

        let cfg = RenderConfig::default();
        assert_eq!(
            serde_json::from_str::<RenderConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(),
            cfg
        );

        let cam = CameraState::default();
        assert_eq!(
            serde_json::from_str::<CameraState>(&serde_json::to_string(&cam).unwrap()).unwrap(),
            cam
        );

        let light = LightData {
            kind: LightKind::AreaQuad { width: 2.0, height: 1.5 },
            ..Default::default()
        };
        assert_eq!(
            serde_json::from_str::<LightData>(&serde_json::to_string(&light).unwrap()).unwrap(),
            light
        );

        let clip = AnimationClip {
            name: "Idle".to_string(),
            duration: 1.0,
            looping: true,
            channels: vec![JointChannel {
                joint_index: 0,
                translation: Some(KeyframeTrack {
                    times: vec![0.0, 1.0],
                    values: vec![Vec3::ZERO, Vec3::Y],
                    interpolation: Interpolation::Linear,
                }),
                rotation: Some(KeyframeTrack {
                    times: vec![0.0],
                    values: vec![Quat::IDENTITY],
                    interpolation: Interpolation::Step,
                }),
                scale: None,
            }],
        };
        assert_eq!(
            serde_json::from_str::<AnimationClip>(&serde_json::to_string(&clip).unwrap()).unwrap(),
            clip
        );

        let skel = Skeleton {
            name: "Rig".to_string(),
            joints: vec![Joint {
                name: "Root".to_string(),
                parent: None,
                inverse_bind_matrix: Mat4::IDENTITY,
                rest_local: Transform::IDENTITY,
            }],
        };
        assert_eq!(
            serde_json::from_str::<Skeleton>(&serde_json::to_string(&skel).unwrap()).unwrap(),
            skel
        );
    }
}
