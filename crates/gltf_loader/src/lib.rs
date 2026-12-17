//! glTF 2.0 / GLB and Autodesk FBX asset importer and procedural writers for PathGame.

pub mod fbx;
pub mod glb_writer;
pub mod importer;

pub use engine_core;
pub use fbx::{import_fbx_into_scene, write_procedural_animated_fbx};
pub use glb_writer::write_procedural_glb;
pub use importer::import_gltf_into_scene;

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::cast_slice;
    use engine_core::{Aabb, DisneyMaterial, Interpolation, MeshData, Transform, Vertex};
    use glam::{Mat4, Quat, Vec3};
    use scene::SceneGraph;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_asset_path(name: &str, ext: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "pathgame_gltf_test_{}_{}_{}.{}",
            std::process::id(),
            id,
            name,
            ext
        ))
    }

    fn make_octahedron() -> MeshData {
        // 8 triangular faces, split vertices so each face has exact outward flat normals and UVs.
        let p_top = Vec3::new(0.0, 1.5, 0.0);
        let p_bot = Vec3::new(0.0, -1.5, 0.0);
        let ring = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];

        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let mut push_tri = |a: Vec3, b: Vec3, c: Vec3| {
            let n = (b - a).cross(c - a).normalize();
            let base = vertices.len() as u32;
            vertices.push(Vertex {
                position: a.to_array(),
                normal: n.to_array(),
                tangent: [0.0; 4],
                uv: [0.0, 0.0],
            });
            vertices.push(Vertex {
                position: b.to_array(),
                normal: n.to_array(),
                tangent: [0.0; 4],
                uv: [1.0, 0.0],
            });
            vertices.push(Vertex {
                position: c.to_array(),
                normal: n.to_array(),
                tangent: [0.0; 4],
                uv: [0.5, 1.0],
            });
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        };

        for i in 0..4 {
            let next = (i + 1) % 4;
            // Upper hemisphere (CCW viewed from outside)
            push_tri(ring[i], ring[next], p_top);
            // Lower hemisphere (CCW viewed from outside)
            push_tri(ring[next], ring[i], p_bot);
        }

        let mut mesh = MeshData {
            name: "Octahedron".to_string(),
            vertices,
            indices,
            skin: None,
            aabb: Aabb::empty(),
        };
        mesh.recompute_aabb();
        mesh.compute_tangents();
        mesh
    }

    fn assert_vec3_near(a: Vec3, b: Vec3, eps: f32) {
        assert!(
            (a - b).length() < eps,
            "expected {b:?}, got {a:?} (diff={})",
            (a - b).length()
        );
    }

    #[test]
    fn procedural_glb_write_and_import_roundtrip() {
        let mesh = make_octahedron();
        let material = DisneyMaterial {
            name: "Gemstone".to_string(),
            base_color: [0.25, 0.65, 0.9],
            metallic: 0.15,
            roughness: 0.22,
            specular: 0.75,
            specular_tint: 0.4,
            clearcoat: 0.8,
            clearcoat_roughness: 0.05,
            sheen: 0.6,
            sheen_tint: 0.5,
            ior: 1.62,
            transmission: 0.35,
            emission: [0.1, 0.3, 0.5],
            emission_strength: 4.5,
            ..DisneyMaterial::default()
        };

        let glb_path = temp_asset_path("octahedron", "glb");
        write_procedural_glb(&glb_path, &mesh, &material).expect("write_procedural_glb failed");

        // Verify GLB header and chunk alignment directly.
        let bytes = std::fs::read(&glb_path).unwrap();
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(json_len % 4, 0);
        assert_eq!(&bytes[16..20], b"JSON");

        let mut scene = SceneGraph::new();
        let root_id = import_gltf_into_scene(&glb_path, &mut scene, None)
            .expect("import_gltf_into_scene failed");
        let _ = std::fs::remove_file(&glb_path);

        assert_eq!(scene.roots(), &[root_id]);
        let root_node = scene.get(root_id).unwrap();
        assert_eq!(root_node.children.len(), 1);

        let child_id = root_node.children[0];
        let child_node = scene.get(child_id).unwrap();
        assert_eq!(child_node.name, "Octahedron");

        let mr = child_node.mesh_renderer.expect("missing MeshRendererComp");
        assert!(mr.cast_shadows);
        assert!(mr.dynamic_mesh.is_none());

        let imported_mesh = scene.get_mesh(mr.mesh_id).unwrap();
        assert_eq!(imported_mesh.vertices.len(), mesh.vertices.len());
        assert_eq!(imported_mesh.indices.len(), mesh.indices.len());
        assert_vec3_near(imported_mesh.aabb.min, mesh.aabb.min, 1e-5);
        assert_vec3_near(imported_mesh.aabb.max, mesh.aabb.max, 1e-5);

        for (imp_v, orig_v) in imported_mesh.vertices.iter().zip(mesh.vertices.iter()) {
            assert_vec3_near(
                Vec3::from_array(imp_v.position),
                Vec3::from_array(orig_v.position),
                1e-5,
            );
            assert_vec3_near(
                Vec3::from_array(imp_v.normal),
                Vec3::from_array(orig_v.normal),
                1e-5,
            );
            assert!((imp_v.uv[0] - orig_v.uv[0]).abs() < 1e-5);
            assert!((imp_v.uv[1] - orig_v.uv[1]).abs() < 1e-5);
            let t = Vec3::new(imp_v.tangent[0], imp_v.tangent[1], imp_v.tangent[2]);
            assert!((t.length() - 1.0).abs() < 1e-4);
            assert!(Vec3::from_array(imp_v.normal).dot(t).abs() < 1e-4);
        }

        let imported_mat = scene.get_material(mr.material_id).unwrap();
        assert_eq!(imported_mat.name, "Gemstone");
        assert_vec3_near(
            Vec3::from_array(imported_mat.base_color),
            Vec3::from_array(material.base_color),
            1e-5,
        );
        assert!((imported_mat.metallic - material.metallic).abs() < 1e-5);
        assert!((imported_mat.roughness - material.roughness).abs() < 1e-5);
        assert!((imported_mat.specular - material.specular).abs() < 1e-5);
        assert!((imported_mat.specular_tint - material.specular_tint).abs() < 1e-5);
        assert!((imported_mat.clearcoat - material.clearcoat).abs() < 1e-5);
        assert!((imported_mat.clearcoat_roughness - material.clearcoat_roughness).abs() < 1e-5);
        assert!((imported_mat.sheen - material.sheen).abs() < 1e-5);
        assert!((imported_mat.sheen_tint - material.sheen_tint).abs() < 1e-5);
        assert!((imported_mat.ior - material.ior).abs() < 1e-5);
        assert!((imported_mat.transmission - material.transmission).abs() < 1e-5);
        assert_vec3_near(
            Vec3::from_array(imported_mat.emission),
            Vec3::from_array(material.emission),
            1e-5,
        );
        assert!((imported_mat.emission_strength - material.emission_strength).abs() < 1e-5);
    }

    #[test]
    fn import_hierarchy_missing_normals_tangents_and_multi_primitive() {
        // Build a .gltf + .bin file with:
        // - Parent node (TRS) -> Child node (Matrix) with a 2-primitive mesh
        // - Non-indexed triangle with NO NORMAL and NO TANGENT attributes
        // - Shared RGB8 PNG image referenced as baseColor (srgb: true) and normal (srgb: false)
        //   plus a duplicate baseColor reference to test texture deduplication.
        let dir = temp_asset_path("hierarchy_dir", "d");
        std::fs::create_dir_all(&dir).unwrap();

        let bin_path = dir.join("geom.bin");
        let gltf_path = dir.join("scene.gltf");
        let png_path = dir.join("albedo.png");

        // 2x2 RGB8 PNG
        let img = image::RgbImage::from_fn(2, 2, |x, y| {
            image::Rgb([(x * 120) as u8, (y * 120) as u8, 200])
        });
        img.save(&png_path).unwrap();

        // Primitive 0: non-indexed triangle in XY plane (Z=0), normal should compute to +Z.
        let pos0: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let uv0: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

        // Primitive 1: indexed triangle
        let pos1: [[f32; 3]; 3] = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
        let idx1: [u16; 3] = [0, 1, 2];

        let mut bin = Vec::new();
        let pos0_off = bin.len();
        bin.extend_from_slice(cast_slice(&pos0));
        let uv0_off = bin.len();
        bin.extend_from_slice(cast_slice(&uv0));
        let pos1_off = bin.len();
        bin.extend_from_slice(cast_slice(&pos1));
        let idx1_off = bin.len();
        bin.extend_from_slice(cast_slice(&idx1));
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        std::fs::write(&bin_path, &bin).unwrap();

        let child_mat = Transform::from_position(Vec3::new(0.0, 3.0, 0.0)).to_matrix();
        let child_mat_arr = child_mat.to_cols_array();

        let gltf_json = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "name": "TestStage", "nodes": [0] }],
            "nodes": [
                {
                    "name": "ParentRig",
                    "translation": [5.0, 0.0, 0.0],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "scale": [1.0, 1.0, 1.0],
                    "children": [1]
                },
                {
                    "name": "MultiPrimHolder",
                    "matrix": child_mat_arr,
                    "mesh": 0
                }
            ],
            "meshes": [{
                "name": "DualMesh",
                "primitives": [
                    {
                        "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                        "material": 0
                    },
                    {
                        "attributes": { "POSITION": 2 },
                        "indices": 3,
                        "material": 1
                    }
                ]
            }],
            "images": [{ "uri": "albedo.png" }],
            "textures": [
                { "source": 0 },
                { "source": 0 }
            ],
            "materials": [
                {
                    "name": "MatA",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 0 },
                        "metallicFactor": 0.2,
                        "roughnessFactor": 0.6
                    }
                },
                {
                    "name": "MatB",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 1 },
                        "metallicFactor": 0.9,
                        "roughnessFactor": 0.1
                    },
                    "normalTexture": { "index": 0, "scale": 0.75 }
                }
            ],
            "buffers": [{ "uri": "geom.bin", "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos0_off, "byteLength": 36 },
                { "buffer": 0, "byteOffset": uv0_off, "byteLength": 24 },
                { "buffer": 0, "byteOffset": pos1_off, "byteLength": 36 },
                { "buffer": 0, "byteOffset": idx1_off, "byteLength": 6 }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [2.0, 2.0, 0.0]
                },
                {
                    "bufferView": 1,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC2"
                },
                {
                    "bufferView": 2,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 1.0],
                    "max": [1.0, 1.0, 1.0]
                },
                {
                    "bufferView": 3,
                    "componentType": 5123,
                    "count": 3,
                    "type": "SCALAR"
                }
            ]
        });

        std::fs::write(&gltf_path, serde_json::to_vec_pretty(&gltf_json).unwrap()).unwrap();

        let mut scene = SceneGraph::new();
        let parent_root = scene.create_node("World", None);
        let imported_root =
            import_gltf_into_scene(&gltf_path, &mut scene, Some(parent_root)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(scene.get(imported_root).unwrap().name, "TestStage");
        assert_eq!(scene.get(imported_root).unwrap().parent, Some(parent_root));

        let parent_rig = scene.find_by_name("ParentRig").unwrap();
        let holder = scene.find_by_name("MultiPrimHolder").unwrap();
        assert_vec3_near(scene.world_position(holder), Vec3::new(5.0, 3.0, 0.0), 1e-5);

        let holder_node = scene.get(holder).unwrap();
        assert!(holder_node.mesh_renderer.is_none());
        assert_eq!(holder_node.children.len(), 2);

        let prim0_node = scene.get(holder_node.children[0]).unwrap();
        let mr0 = prim0_node.mesh_renderer.unwrap();
        let mesh0 = scene.get_mesh(mr0.mesh_id).unwrap();
        assert_eq!(mesh0.indices, vec![0, 1, 2]);
        for v in &mesh0.vertices {
            assert_vec3_near(Vec3::from_array(v.normal), Vec3::Z, 1e-5);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!((t.length() - 1.0).abs() < 1e-4);
            assert!(Vec3::from_array(v.normal).dot(t).abs() < 1e-4);
        }

        let prim1_node = scene.get(holder_node.children[1]).unwrap();
        let mr1 = prim1_node.mesh_renderer.unwrap();
        let mat0 = scene.get_material(mr0.material_id).unwrap();
        let mat1 = scene.get_material(mr1.material_id).unwrap();

        // Both baseColor slots share the same srgb: true TextureId; normalTexture gets srgb: false.
        assert_eq!(mat0.base_color_tex, mat1.base_color_tex);
        assert_ne!(mat1.base_color_tex, mat1.normal_tex);
        assert_eq!(scene.textures.len(), 2);
        assert!(scene.get_texture(mat0.base_color_tex.unwrap()).unwrap().srgb);
        assert!(!scene.get_texture(mat1.normal_tex.unwrap()).unwrap().srgb);
        assert!((mat1.normal_scale - 0.75).abs() < 1e-5);
        assert_eq!(scene.get_texture(mat0.base_color_tex.unwrap()).unwrap().rgba8.len(), 16);

        let _ = parent_rig;
    }

    #[test]
    fn import_skinned_mesh_skeleton_and_animation() {
        let dir = temp_asset_path("skinned_dir", "d");
        std::fs::create_dir_all(&dir).unwrap();
        let bin_path = dir.join("rig.bin");
        let gltf_path = dir.join("rig.gltf");

        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let indices: [u16; 3] = [0, 1, 2];
        // Unnormalized weights (sum = 2.0) to verify normalization!
        let joints: [[u8; 4]; 3] = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]];
        let weights: [[f32; 4]; 3] = [
            [1.5, 0.5, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let ibms: [[[f32; 4]; 4]; 2] = [
            Mat4::IDENTITY.to_cols_array_2d(),
            Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)).to_cols_array_2d(),
        ];
        let anim_times: [f32; 2] = [0.0, 2.0];
        let anim_trans: [[f32; 3]; 2] = [[0.0, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let anim_rot: [[f32; 4]; 2] = [
            Quat::IDENTITY.to_array(),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
        ];

        let mut bin = Vec::new();
        let pos_off = bin.len();
        bin.extend_from_slice(cast_slice(&positions));
        let idx_off = bin.len();
        bin.extend_from_slice(cast_slice(&indices));
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let jnt_off = bin.len();
        bin.extend_from_slice(cast_slice(&joints));
        let wgt_off = bin.len();
        bin.extend_from_slice(cast_slice(&weights));
        let ibm_off = bin.len();
        bin.extend_from_slice(cast_slice(&ibms));
        let time_off = bin.len();
        bin.extend_from_slice(cast_slice(&anim_times));
        let trans_off = bin.len();
        bin.extend_from_slice(cast_slice(&anim_trans));
        let rot_off = bin.len();
        bin.extend_from_slice(cast_slice(&anim_rot));
        std::fs::write(&bin_path, &bin).unwrap();

        let gltf_json = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "MeshNode", "mesh": 0, "skin": 0 },
                { "name": "RootBone", "children": [2], "translation": [0.0, 0.5, 0.0] },
                { "name": "ChildBone", "translation": [0.0, 1.0, 0.0] }
            ],
            "skins": [{
                "name": "HeroRig",
                "joints": [1, 2],
                "inverseBindMatrices": 4
            }],
            "meshes": [{
                "name": "Body",
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "JOINTS_0": 2,
                        "WEIGHTS_0": 3
                    },
                    "indices": 1
                }]
            }],
            "animations": [{
                "name": "Walk",
                "samplers": [
                    { "input": 5, "output": 6, "interpolation": "LINEAR" },
                    { "input": 5, "output": 7, "interpolation": "STEP" }
                ],
                "channels": [
                    { "sampler": 0, "target": { "node": 1, "path": "translation" } },
                    { "sampler": 1, "target": { "node": 2, "path": "rotation" } }
                ]
            }],
            "buffers": [{ "uri": "rig.bin", "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": 36 },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": 6 },
                { "buffer": 0, "byteOffset": jnt_off, "byteLength": 12 },
                { "buffer": 0, "byteOffset": wgt_off, "byteLength": 48 },
                { "buffer": 0, "byteOffset": ibm_off, "byteLength": 128 },
                { "buffer": 0, "byteOffset": time_off, "byteLength": 8 },
                { "buffer": 0, "byteOffset": trans_off, "byteLength": 24 },
                { "buffer": 0, "byteOffset": rot_off, "byteLength": 32 }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" },
                { "bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 4, "componentType": 5126, "count": 2, "type": "MAT4" },
                { "bufferView": 5, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [2.0] },
                { "bufferView": 6, "componentType": 5126, "count": 2, "type": "VEC3" },
                { "bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC4" }
            ]
        });
        std::fs::write(&gltf_path, serde_json::to_vec_pretty(&gltf_json).unwrap()).unwrap();

        let mut scene = SceneGraph::new();
        let _root = import_gltf_into_scene(&gltf_path, &mut scene, None).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let mesh_entity = scene.find_by_name("MeshNode").unwrap();
        let mesh_node = scene.get(mesh_entity).unwrap();
        let mr = mesh_node.mesh_renderer.unwrap();
        let anim = mesh_node.animator.as_ref().expect("missing AnimatorComp");

        let imported_mesh = scene.get_mesh(mr.mesh_id).unwrap();
        let skin_weights = imported_mesh.skin.as_ref().expect("missing skin weights");
        assert_eq!(skin_weights.len(), 3);
        assert!((skin_weights[0].weights[0] - 0.75).abs() < 1e-5);
        assert!((skin_weights[0].weights[1] - 0.25).abs() < 1e-5);
        assert!((skin_weights[1].weights[0] - 1.0).abs() < 1e-5);
        // Zero weights fall back to [1, 0, 0, 0]
        assert!((skin_weights[2].weights[0] - 1.0).abs() < 1e-5);

        let skel = scene.get_skeleton(anim.skeleton_id).unwrap();
        assert_eq!(skel.name, "HeroRig");
        assert_eq!(skel.joints.len(), 2);
        assert_eq!(skel.joints[0].name, "RootBone");
        assert_eq!(skel.joints[0].parent, None);
        assert_eq!(skel.joints[1].name, "ChildBone");
        assert_eq!(skel.joints[1].parent, Some(0));
        assert_vec3_near(
            skel.joints[1].rest_local.position,
            Vec3::new(0.0, 1.0, 0.0),
            1e-5,
        );
        assert_vec3_near(
            skel.joints[1].inverse_bind_matrix.w_axis.truncate(),
            Vec3::new(0.0, -1.0, 0.0),
            1e-5,
        );

        assert_eq!(anim.clip_ids.len(), 1);
        let clip = scene.get_clip(anim.clip_ids[0]).unwrap();
        assert_eq!(clip.name, "Walk");
        assert!((clip.duration - 2.0).abs() < 1e-5);
        assert_eq!(clip.channels.len(), 2);

        let ch0 = &clip.channels[0];
        assert_eq!(ch0.joint_index, 0);
        let t_track = ch0.translation.as_ref().unwrap();
        assert_eq!(t_track.interpolation, Interpolation::Linear);
        assert_vec3_near(t_track.values[1], Vec3::new(0.0, 1.5, 0.0), 1e-5);

        let ch1 = &clip.channels[1];
        assert_eq!(ch1.joint_index, 1);
        let r_track = ch1.rotation.as_ref().unwrap();
        assert_eq!(r_track.interpolation, Interpolation::Step);
        assert_eq!(r_track.times, vec![0.0, 2.0]);
    }

    #[test]
    fn procedural_animated_fbx_write_and_import_roundtrip() {
        let fbx_path = temp_asset_path("animated_blade", "fbx");
        write_procedural_animated_fbx(&fbx_path).expect("write procedural fbx");

        let mut scene = SceneGraph::new();
        let root_id = import_fbx_into_scene(&fbx_path, &mut scene).expect("import fbx");
        let _ = std::fs::remove_file(&fbx_path);

        let root_node = scene.get(root_id).expect("fbx root");
        let anim = root_node.animator.as_ref().expect("fbx animator");
        assert!(anim.playing, "imported animated FBX must auto-play");
        assert!(!anim.clip_ids.is_empty(), "must import at least 1 AnimationClip");

        let skel = scene.get_skeleton(anim.skeleton_id).expect("fbx skeleton");
        assert_eq!(skel.joints.len(), 2);
        assert_eq!(skel.joints[0].name, "RootBone");
        assert_eq!(skel.joints[1].name, "TipBone");

        let clip = scene.get_clip(anim.clip_ids[0]).expect("clip");
        assert_eq!(clip.name, "Wave");
        assert!((clip.duration - 2.0).abs() < 0.05);
        assert!(!clip.channels.is_empty());

        let child_id = root_node.children[0];
        let mr = scene.get(child_id).unwrap().mesh_renderer.unwrap();
        let dyn_id = mr.dynamic_mesh.expect("skinned FBX mesh must allocate dynamic_mesh");
        let mesh = scene.get_mesh(dyn_id).unwrap();
        assert!(mesh.skin.is_some());
        assert_eq!(mesh.indices.len(), 6);
    }
}
