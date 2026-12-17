//! glTF 2.0 / GLB scene graph importer.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use engine_core::{
    Aabb, AnimationClip, ClipId, DisneyMaterial, EntityId, Interpolation, Joint, JointChannel,
    KeyframeTrack, MaterialId, MeshData, MeshId, Skeleton, SkeletonId, SkinWeights, TextureData,
    TextureId, Transform, Vertex,
};
use glam::{Mat4, Quat, Vec3};
use gltf::animation::util::ReadOutputs;
use gltf::image::{Data as GltfImageData, Format as GltfImageFormat};
use gltf::mesh::Mode as PrimitiveMode;
use log::warn;
use scene::{AnimatorComp, MeshRendererComp, SceneGraph};

/// Imports a `.gltf` or `.glb` asset at `path` into `scene` under `parent`,
/// returning the newly created root [`EntityId`].
pub fn import_gltf_into_scene(
    path: &Path,
    scene: &mut SceneGraph,
    parent: Option<EntityId>,
) -> Result<EntityId, String> {
    let (document, buffers, images) =
        gltf::import(path).map_err(|e| format!("Failed to import glTF '{}': {e}", path.display()))?;

    let default_scene = document.default_scene().or_else(|| document.scenes().next());
    let file_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("glTF");
    let root_name = default_scene
        .as_ref()
        .and_then(|s| s.name())
        .filter(|s| !s.is_empty())
        .unwrap_or(file_stem)
        .to_string();

    let root_id = scene.create_node(root_name, parent);

    let mut ctx = ImportContext {
        scene,
        document: &document,
        buffers: &buffers,
        images: &images,
        texture_cache: HashMap::new(),
        imported_image_indices: HashSet::new(),
        material_cache: HashMap::new(),
        primitive_cache: HashMap::new(),
        skin_skeletons: HashMap::new(),
        skin_clips: HashMap::new(),
    };

    ctx.import_skins_and_animations();

    if let Some(gltf_scene) = default_scene {
        for node in gltf_scene.nodes() {
            ctx.import_node(&node, root_id);
        }
    }

    ctx.import_remaining_images();

    scene.propagate_transforms();
    scene.sync_prev_transforms();

    Ok(root_id)
}

struct SkinInfo {
    skin_index: usize,
    node_to_joint: HashMap<usize, usize>,
}

struct ImportContext<'a> {
    scene: &'a mut SceneGraph,
    document: &'a gltf::Document,
    buffers: &'a [gltf::buffer::Data],
    images: &'a [GltfImageData],
    texture_cache: HashMap<(usize, bool), TextureId>,
    imported_image_indices: HashSet<usize>,
    material_cache: HashMap<Option<usize>, MaterialId>,
    primitive_cache: HashMap<(usize, usize), (MeshId, MaterialId)>,
    skin_skeletons: HashMap<usize, SkeletonId>,
    skin_clips: HashMap<usize, Vec<ClipId>>,
}

impl<'a> ImportContext<'a> {
    fn get_buffer(&self, buffer: gltf::Buffer<'_>) -> Option<&'a [u8]> {
        self.buffers.get(buffer.index()).map(|b| b.0.as_slice())
    }

    fn import_image_with_srgb(&mut self, image_index: usize, name: String, srgb: bool) -> Option<TextureId> {
        if let Some(&tex_id) = self.texture_cache.get(&(image_index, srgb)) {
            return Some(tex_id);
        }
        let img = self.images.get(image_index)?;
        let rgba8 = convert_image_to_rgba8(img);
        let tex_id = self.scene.add_texture(TextureData {
            name,
            width: img.width,
            height: img.height,
            rgba8,
            srgb,
        });
        self.texture_cache.insert((image_index, srgb), tex_id);
        self.imported_image_indices.insert(image_index);
        Some(tex_id)
    }

    fn import_texture(&mut self, gltf_tex: gltf::Texture<'_>, srgb: bool) -> Option<TextureId> {
        let img = gltf_tex.source();
        let name = gltf_tex
            .name()
            .or_else(|| img.name())
            .map(str::to_string)
            .unwrap_or_else(|| format!("Texture_{}", img.index()));
        self.import_image_with_srgb(img.index(), name, srgb)
    }

    fn import_remaining_images(&mut self) {
        for gltf_img in self.document.images() {
            let idx = gltf_img.index();
            if !self.imported_image_indices.contains(&idx) {
                let name = gltf_img
                    .name()
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Image_{idx}"));
                let _ = self.import_image_with_srgb(idx, name, false);
            }
        }
    }

    fn import_material(&mut self, gltf_mat: gltf::Material<'_>) -> MaterialId {
        let cache_key = gltf_mat.index();
        if let Some(&mat_id) = self.material_cache.get(&cache_key) {
            return mat_id;
        }

        let mut mat = DisneyMaterial {
            name: gltf_mat
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| match cache_key {
                    Some(i) => format!("Material_{i}"),
                    None => "Default".to_string(),
                }),
            ..DisneyMaterial::default()
        };

        let pbr = gltf_mat.pbr_metallic_roughness();
        let bcf = pbr.base_color_factor();
        mat.base_color = [bcf[0], bcf[1], bcf[2]];
        mat.metallic = pbr.metallic_factor();
        mat.roughness = pbr.roughness_factor();

        if let Some(info) = pbr.base_color_texture() {
            mat.base_color_tex = self.import_texture(info.texture(), true);
        }
        if let Some(info) = pbr.metallic_roughness_texture() {
            mat.metallic_roughness_tex = self.import_texture(info.texture(), false);
        }
        if let Some(norm) = gltf_mat.normal_texture() {
            mat.normal_tex = self.import_texture(norm.texture(), false);
            mat.normal_scale = norm.scale();
        }
        if let Some(info) = gltf_mat.emissive_texture() {
            mat.emissive_tex = self.import_texture(info.texture(), true);
        }

        let emissive = gltf_mat.emissive_factor();
        mat.emission = emissive;
        if let Some(strength) = gltf_mat.emissive_strength() {
            mat.emission_strength = strength;
        } else if emissive != [0.0, 0.0, 0.0] || mat.emissive_tex.is_some() {
            mat.emission_strength = 1.0;
        }

        if let Some(trans) = gltf_mat.transmission() {
            mat.transmission = trans.transmission_factor();
        }
        if let Some(ior) = gltf_mat.ior() {
            mat.ior = ior;
        }
        if let Some(spec) = gltf_mat.specular() {
            mat.specular = spec.specular_factor();
            let sc = spec.specular_color_factor();
            let max_c = sc[0].max(sc[1]).max(sc[2]);
            let min_c = sc[0].min(sc[1]).min(sc[2]);
            if max_c > 1e-6 {
                mat.specular_tint = (1.0 - min_c / max_c).clamp(0.0, 1.0);
            }
        }

        if let Some(cc) = gltf_mat.extension_value("KHR_materials_clearcoat") {
            if let Some(factor) = cc.get("clearcoatFactor").and_then(|v| v.as_f64()) {
                mat.clearcoat = factor as f32;
            }
            if let Some(roughness) = cc.get("clearcoatRoughnessFactor").and_then(|v| v.as_f64()) {
                mat.clearcoat_roughness = roughness as f32;
            }
        }

        if let Some(sheen_ext) = gltf_mat.extension_value("KHR_materials_sheen") {
            if let Some(arr) = sheen_ext.get("sheenColorFactor").and_then(|v| v.as_array()) {
                if arr.len() >= 3 {
                    let r = arr[0].as_f64().unwrap_or(0.0) as f32;
                    let g = arr[1].as_f64().unwrap_or(0.0) as f32;
                    let b = arr[2].as_f64().unwrap_or(0.0) as f32;
                    let max_c = r.max(g).max(b);
                    let min_c = r.min(g).min(b);
                    mat.sheen = max_c.clamp(0.0, 1.0);
                    mat.sheen_tint = if max_c > 1e-6 {
                        (1.0 - min_c / max_c).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        }

        let mat_id = self.scene.add_material(mat);
        self.material_cache.insert(cache_key, mat_id);
        mat_id
    }

    fn import_skins_and_animations(&mut self) {
        let mut node_parents: HashMap<usize, usize> = HashMap::new();
        for node in self.document.nodes() {
            for child in node.children() {
                node_parents.insert(child.index(), node.index());
            }
        }

        let mut skins_info = Vec::new();
        for skin in self.document.skins() {
            let joint_nodes: Vec<gltf::Node<'_>> = skin.joints().collect();
            let node_to_joint: HashMap<usize, usize> = joint_nodes
                .iter()
                .enumerate()
                .map(|(ji, n)| (n.index(), ji))
                .collect();

            let reader = skin.reader(|b| self.get_buffer(b));
            let ibms: Vec<Mat4> = reader
                .read_inverse_bind_matrices()
                .map(|iter| iter.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_default();

            let joints = joint_nodes
                .iter()
                .enumerate()
                .map(|(ji, jnode)| {
                    let parent = node_parents
                        .get(&jnode.index())
                        .and_then(|p| node_to_joint.get(p).copied());
                    let inverse_bind_matrix = ibms.get(ji).copied().unwrap_or(Mat4::IDENTITY);
                    let rest_local = gltf_transform_to_engine(jnode.transform());
                    let name = jnode
                        .name()
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("Joint_{ji}"));
                    Joint {
                        name,
                        parent,
                        inverse_bind_matrix,
                        rest_local,
                    }
                })
                .collect();

            let skel_name = skin
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("Skeleton_{}", skin.index()));
            let skel_id = self.scene.add_skeleton(Skeleton {
                name: skel_name,
                joints,
            });
            self.skin_skeletons.insert(skin.index(), skel_id);
            self.skin_clips.insert(skin.index(), Vec::new());
            skins_info.push(SkinInfo {
                skin_index: skin.index(),
                node_to_joint,
            });
        }

        if skins_info.is_empty() {
            return;
        }

        for anim in self.document.animations() {
            let anim_name = anim
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("Clip_{}", anim.index()));

            for skin_info in &skins_info {
                let mut channels_by_joint: BTreeMap<usize, JointChannel> = BTreeMap::new();
                let mut max_time: f32 = 0.0;

                for channel in anim.channels() {
                    let target_node_idx = channel.target().node().index();
                    let Some(&joint_index) = skin_info.node_to_joint.get(&target_node_idx) else {
                        continue;
                    };

                    let sampler = channel.sampler();
                    let is_cubic = matches!(
                        sampler.interpolation(),
                        gltf::animation::Interpolation::CubicSpline
                    );
                    let interpolation = match sampler.interpolation() {
                        gltf::animation::Interpolation::Step => Interpolation::Step,
                        gltf::animation::Interpolation::Linear
                        | gltf::animation::Interpolation::CubicSpline => Interpolation::Linear,
                    };

                    let reader = channel.reader(|b| self.get_buffer(b));
                    let Some(times_iter) = reader.read_inputs() else {
                        continue;
                    };
                    let times: Vec<f32> = times_iter.collect();
                    if times.is_empty() {
                        continue;
                    }
                    for &t in &times {
                        if t.is_finite() {
                            max_time = max_time.max(t);
                        }
                    }

                    let Some(outputs) = reader.read_outputs() else {
                        continue;
                    };

                    let entry = channels_by_joint
                        .entry(joint_index)
                        .or_insert_with(|| JointChannel {
                            joint_index,
                            translation: None,
                            rotation: None,
                            scale: None,
                        });

                    match outputs {
                        ReadOutputs::Translations(iter) => {
                            let raw: Vec<Vec3> = iter.map(Vec3::from_array).collect();
                            let values = extract_track_values(raw, times.len(), is_cubic);
                            if values.len() == times.len() {
                                entry.translation = Some(KeyframeTrack {
                                    times,
                                    values,
                                    interpolation,
                                });
                            }
                        }
                        ReadOutputs::Rotations(rots) => {
                            let raw: Vec<Quat> =
                                rots.into_f32().map(quat_from_gltf).collect();
                            let values = extract_track_values(raw, times.len(), is_cubic);
                            if values.len() == times.len() {
                                entry.rotation = Some(KeyframeTrack {
                                    times,
                                    values,
                                    interpolation,
                                });
                            }
                        }
                        ReadOutputs::Scales(iter) => {
                            let raw: Vec<Vec3> = iter.map(Vec3::from_array).collect();
                            let values = extract_track_values(raw, times.len(), is_cubic);
                            if values.len() == times.len() {
                                entry.scale = Some(KeyframeTrack {
                                    times,
                                    values,
                                    interpolation,
                                });
                            }
                        }
                        ReadOutputs::MorphTargetWeights(_) => {}
                    }
                }

                if !channels_by_joint.is_empty() {
                    let clip_id = self.scene.add_clip(AnimationClip {
                        name: anim_name.clone(),
                        duration: max_time,
                        looping: true,
                        channels: channels_by_joint.into_values().collect(),
                    });
                    if let Some(clips) = self.skin_clips.get_mut(&skin_info.skin_index) {
                        clips.push(clip_id);
                    }
                }
            }
        }
    }

    fn import_primitive(
        &mut self,
        mesh_index: usize,
        prim: gltf::Primitive<'_>,
        mesh_name: &str,
    ) -> Option<(MeshId, MaterialId)> {
        let key = (mesh_index, prim.index());
        if let Some(&cached) = self.primitive_cache.get(&key) {
            return Some(cached);
        }

        let reader = prim.reader(|b| self.get_buffer(b));
        let positions: Vec<[f32; 3]> = reader.read_positions()?.collect();
        if positions.is_empty() {
            return None;
        }

        let raw_indices: Vec<u32> = match reader.read_indices() {
            Some(iter) => iter.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };

        let indices = match convert_indices_to_triangles(prim.mode(), &raw_indices) {
            Some(tri) if !tri.is_empty() => tri,
            Some(_) => return None,
            None => {
                warn!(
                    "Skipping primitive {} of mesh '{}': unsupported mode {:?}",
                    prim.index(),
                    mesh_name,
                    prim.mode()
                );
                return None;
            }
        };

        let uvs: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
            Some(tc) => tc.into_f32().collect(),
            None => vec![[0.0, 0.0]; positions.len()],
        };

        let normals: Vec<[f32; 3]> = match reader.read_normals() {
            Some(iter) => iter
                .map(|n| Vec3::from_array(n).normalize_or(Vec3::Y).to_array())
                .collect(),
            None => compute_vertex_normals(&positions, &indices),
        };

        let provided_tangents: Option<Vec<[f32; 4]>> = reader
            .read_tangents()
            .map(|iter| iter.collect())
            .filter(|t: &Vec<[f32; 4]>| t.len() == positions.len());

        let skin = match (reader.read_joints(0), reader.read_weights(0)) {
            (Some(j_iter), Some(w_iter)) => {
                let joints: Vec<[u16; 4]> = j_iter.into_u16().collect();
                let weights: Vec<[f32; 4]> = w_iter.into_f32().collect();
                if joints.len() == positions.len() && weights.len() == positions.len() {
                    let skin_weights = joints
                        .into_iter()
                        .zip(weights)
                        .map(|(j, w)| SkinWeights {
                            joints: j,
                            weights: normalize_skin_weights(w),
                        })
                        .collect();
                    Some(skin_weights)
                } else {
                    None
                }
            }
            _ => None,
        };

        let vertices = (0..positions.len())
            .map(|i| Vertex {
                position: positions[i],
                normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                tangent: provided_tangents
                    .as_ref()
                    .and_then(|t| t.get(i).copied())
                    .unwrap_or([1.0, 0.0, 0.0, 1.0]),
                uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            })
            .collect();

        let mut mesh_data = MeshData {
            name: if prim.index() == 0 {
                mesh_name.to_string()
            } else {
                format!("{mesh_name}_prim_{}", prim.index())
            },
            vertices,
            indices,
            skin,
            aabb: Aabb::empty(),
        };
        mesh_data.recompute_aabb();
        if provided_tangents.is_none() {
            mesh_data.compute_tangents();
        }

        let mesh_id = self.scene.add_mesh(mesh_data);
        let material_id = self.import_material(prim.material());
        self.primitive_cache.insert(key, (mesh_id, material_id));
        Some((mesh_id, material_id))
    }

    fn import_node(&mut self, gltf_node: &gltf::Node<'_>, parent_id: EntityId) {
        let node_name = gltf_node
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("Node_{}", gltf_node.index()));
        let entity_id = self.scene.create_node(node_name.clone(), Some(parent_id));

        if let Some(node) = self.scene.get_mut(entity_id) {
            node.local_transform = gltf_transform_to_engine(gltf_node.transform());
        }

        if let Some(skin) = gltf_node.skin() {
            if let Some(&skeleton_id) = self.skin_skeletons.get(&skin.index()) {
                let clip_ids = self
                    .skin_clips
                    .get(&skin.index())
                    .cloned()
                    .unwrap_or_default();
                if let Some(node) = self.scene.get_mut(entity_id) {
                    node.animator = Some(AnimatorComp {
                        skeleton_id,
                        clip_ids,
                        current_clip: 0,
                        time: 0.0,
                        speed: 1.0,
                        playing: true,
                    });
                }
            }
        }

        if let Some(mesh) = gltf_node.mesh() {
            let mesh_name = mesh
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| node_name.clone());
            let mut imported_prims = Vec::new();
            for prim in mesh.primitives() {
                if let Some(pair) = self.import_primitive(mesh.index(), prim, &mesh_name) {
                    imported_prims.push(pair);
                }
            }

            if imported_prims.len() == 1 {
                let (mesh_id, material_id) = imported_prims[0];
                if let Some(node) = self.scene.get_mut(entity_id) {
                    node.mesh_renderer = Some(MeshRendererComp {
                        mesh_id,
                        material_id,
                        cast_shadows: true,
                        dynamic_mesh: None,
                    });
                }
            } else if imported_prims.len() > 1 {
                for (i, (mesh_id, material_id)) in imported_prims.into_iter().enumerate() {
                    let child_name = format!("{mesh_name}_prim_{i}");
                    let child_id = self.scene.create_node(child_name, Some(entity_id));
                    if let Some(child) = self.scene.get_mut(child_id) {
                        child.mesh_renderer = Some(MeshRendererComp {
                            mesh_id,
                            material_id,
                            cast_shadows: true,
                            dynamic_mesh: None,
                        });
                    }
                }
            }
        }

        for child in gltf_node.children() {
            self.import_node(&child, entity_id);
        }
    }
}

fn gltf_transform_to_engine(transform: gltf::scene::Transform) -> Transform {
    match transform {
        gltf::scene::Transform::Matrix { matrix } => {
            Transform::from_matrix(Mat4::from_cols_array_2d(&matrix))
        }
        gltf::scene::Transform::Decomposed {
            translation,
            rotation,
            scale,
        } => Transform::from_trs(
            Vec3::from_array(translation),
            quat_from_gltf(rotation),
            Vec3::from_array(scale),
        ),
    }
}

fn quat_from_gltf(r: [f32; 4]) -> Quat {
    let q = Quat::from_xyzw(r[0], r[1], r[2], r[3]);
    if q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn normalize_skin_weights(w: [f32; 4]) -> [f32; 4] {
    let sum = w[0] + w[1] + w[2] + w[3];
    if sum > 1e-8 {
        [w[0] / sum, w[1] / sum, w[2] / sum, w[3] / sum]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn extract_track_values<T: Copy>(raw: Vec<T>, keyframe_count: usize, is_cubic: bool) -> Vec<T> {
    if is_cubic && raw.len() == keyframe_count * 3 {
        (0..keyframe_count).map(|i| raw[i * 3 + 1]).collect()
    } else {
        raw
    }
}

fn convert_indices_to_triangles(mode: PrimitiveMode, raw: &[u32]) -> Option<Vec<u32>> {
    match mode {
        PrimitiveMode::Triangles => {
            let tri_count = raw.len() / 3;
            Some(raw[..tri_count * 3].to_vec())
        }
        PrimitiveMode::TriangleStrip => {
            if raw.len() < 3 {
                return Some(Vec::new());
            }
            let mut out = Vec::with_capacity((raw.len() - 2) * 3);
            for i in 0..raw.len() - 2 {
                let (a, b, c) = (raw[i], raw[i + 1], raw[i + 2]);
                if a == b || b == c || a == c {
                    continue;
                }
                if i % 2 == 0 {
                    out.extend_from_slice(&[a, b, c]);
                } else {
                    out.extend_from_slice(&[b, a, c]);
                }
            }
            Some(out)
        }
        PrimitiveMode::TriangleFan => {
            if raw.len() < 3 {
                return Some(Vec::new());
            }
            let mut out = Vec::with_capacity((raw.len() - 2) * 3);
            let root = raw[0];
            for i in 1..raw.len() - 1 {
                let (b, c) = (raw[i], raw[i + 1]);
                if root == b || b == c || root == c {
                    continue;
                }
                out.extend_from_slice(&[root, b, c]);
            }
            Some(out)
        }
        _ => None,
    }
}

fn compute_vertex_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for &tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
            let p0 = Vec3::from_array(positions[i0]);
            let p1 = Vec3::from_array(positions[i1]);
            let p2 = Vec3::from_array(positions[i2]);
            let face_normal = (p1 - p0).cross(p2 - p0);
            accum[i0] += face_normal;
            accum[i1] += face_normal;
            accum[i2] += face_normal;
        }
    }
    accum
        .into_iter()
        .map(|n| n.normalize_or(Vec3::Y).to_array())
        .collect()
}

fn convert_image_to_rgba8(img: &GltfImageData) -> Vec<u8> {
    let pixel_count = (img.width as usize) * (img.height as usize);
    let px = &img.pixels;
    match img.format {
        GltfImageFormat::R8G8B8A8 => px.clone(),
        GltfImageFormat::R8G8B8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &[r, g, b] in px.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        GltfImageFormat::R8G8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &[l, a] in px.as_chunks::<2>().0 {
                out.extend_from_slice(&[l, l, l, a]);
            }
            out
        }
        GltfImageFormat::R8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &l in px {
                out.extend_from_slice(&[l, l, l, 255]);
            }
            out
        }
        GltfImageFormat::R16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &[c0, c1] in px.as_chunks::<2>().0 {
                let l = (u16::from_ne_bytes([c0, c1]) >> 8) as u8;
                out.extend_from_slice(&[l, l, l, 255]);
            }
            out
        }
        GltfImageFormat::R16G16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &c in px.as_chunks::<4>().0 {
                let l = (u16::from_ne_bytes([c[0], c[1]]) >> 8) as u8;
                let a = (u16::from_ne_bytes([c[2], c[3]]) >> 8) as u8;
                out.extend_from_slice(&[l, l, l, a]);
            }
            out
        }
        GltfImageFormat::R16G16B16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &c in px.as_chunks::<6>().0 {
                let r = (u16::from_ne_bytes([c[0], c[1]]) >> 8) as u8;
                let g = (u16::from_ne_bytes([c[2], c[3]]) >> 8) as u8;
                let b = (u16::from_ne_bytes([c[4], c[5]]) >> 8) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        GltfImageFormat::R16G16B16A16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &c in px.as_chunks::<8>().0 {
                let r = (u16::from_ne_bytes([c[0], c[1]]) >> 8) as u8;
                let g = (u16::from_ne_bytes([c[2], c[3]]) >> 8) as u8;
                let b = (u16::from_ne_bytes([c[4], c[5]]) >> 8) as u8;
                let a = (u16::from_ne_bytes([c[6], c[7]]) >> 8) as u8;
                out.extend_from_slice(&[r, g, b, a]);
            }
            out
        }
        GltfImageFormat::R32G32B32FLOAT => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &c in px.as_chunks::<12>().0 {
                let r = f32_to_u8(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
                let g = f32_to_u8(f32::from_ne_bytes([c[4], c[5], c[6], c[7]]));
                let b = f32_to_u8(f32::from_ne_bytes([c[8], c[9], c[10], c[11]]));
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        GltfImageFormat::R32G32B32A32FLOAT => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &c in px.as_chunks::<16>().0 {
                let r = f32_to_u8(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
                let g = f32_to_u8(f32::from_ne_bytes([c[4], c[5], c[6], c[7]]));
                let b = f32_to_u8(f32::from_ne_bytes([c[8], c[9], c[10], c[11]]));
                let a = f32_to_u8(f32::from_ne_bytes([c[12], c[13], c[14], c[15]]));
                out.extend_from_slice(&[r, g, b, a]);
            }
            out
        }
    }
}

fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}
