//! Unity-style reusable Prefab assets (`.prefab.json`): extract subtrees, save to disk,
//! instantiate into any scene, apply overrides back to source, revert, and unpack.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use engine_core::{
    AnimationClip, ClipId, DisneyMaterial, EntityId, MaterialId, MeshData, MeshId, Skeleton,
    SkeletonId, TextureData, TextureId,
};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::graph::{SceneGraph, SceneNode};

pub const PREFAB_EXTENSION: &str = "prefab.json";
const PREFAB_FORMAT_VERSION: u32 = 1;

/// Self-contained reusable Prefab asset bundle storing a node subtree and its referenced
/// meshes, Disney PBR materials, textures, skeletons, and animation clips.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefabAsset {
    pub version: u32,
    pub name: String,
    pub root_index: usize,
    pub nodes: Vec<SceneNode>,
    pub meshes: Vec<MeshData>,
    pub materials: Vec<DisneyMaterial>,
    pub textures: Vec<TextureData>,
    pub skeletons: Vec<Skeleton>,
    pub clips: Vec<AnimationClip>,
}

fn collect_subtree_preorder(scene: &SceneGraph, root: EntityId) -> Result<Vec<EntityId>, String> {
    if scene.get(root).is_none() {
        return Err(format!("Entity {root:?} does not exist"));
    }
    let mut order = Vec::new();
    let mut stack = vec![root];
    let mut visited = HashSet::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        if let Some(node) = scene.get(id) {
            order.push(id);
            for &child in node.children.iter().rev() {
                stack.push(child);
            }
        }
    }
    Ok(order)
}

/// Extracts `root` and all its descendants into a portable [`PrefabAsset`].
///
/// The root node's `parent` is cleared and its `local_transform.position` is normalized to `Vec3::ZERO`
/// so instantiating the prefab places it cleanly at any chosen world or parent-relative position.
pub fn extract_prefab(
    scene: &SceneGraph,
    root: EntityId,
    name: Option<String>,
) -> Result<PrefabAsset, String> {
    let order = collect_subtree_preorder(scene, root)?;
    let root_node = scene
        .get(root)
        .ok_or_else(|| format!("Root entity {root:?} missing"))?;
    let prefab_name = name
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| root_node.name.clone());

    let mut entity_map = HashMap::with_capacity(order.len());
    for (idx, &old_id) in order.iter().enumerate() {
        entity_map.insert(old_id, EntityId((idx + 1) as u64));
    }

    let mut mesh_map: HashMap<MeshId, MeshId> = HashMap::new();
    let mut meshes = Vec::new();
    let mut copy_mesh = |mid: MeshId| -> MeshId {
        if let Some(&mapped) = mesh_map.get(&mid) {
            return mapped;
        }
        let mesh = scene
            .get_mesh(mid)
            .cloned()
            .unwrap_or_else(|| MeshData {
                name: "MissingMesh".to_string(),
                vertices: Vec::new(),
                indices: Vec::new(),
                skin: None,
                aabb: Default::default(),
            });
        let new_id = MeshId(meshes.len() as u32);
        meshes.push(mesh);
        mesh_map.insert(mid, new_id);
        new_id
    };

    let mut tex_map: HashMap<TextureId, TextureId> = HashMap::new();
    let mut textures = Vec::new();
    let mut copy_tex = |tid: TextureId| -> TextureId {
        if let Some(&mapped) = tex_map.get(&tid) {
            return mapped;
        }
        let tex = scene
            .get_texture(tid)
            .cloned()
            .unwrap_or_else(|| TextureData {
                name: "FallbackWhite".to_string(),
                width: 1,
                height: 1,
                rgba8: vec![255, 255, 255, 255],
                srgb: true,
            });
        let new_id = TextureId(textures.len() as u32);
        textures.push(tex);
        tex_map.insert(tid, new_id);
        new_id
    };

    let mut mat_map: HashMap<MaterialId, MaterialId> = HashMap::new();
    let mut materials = Vec::new();
    let mut copy_mat = |mat_id: MaterialId| -> MaterialId {
        if let Some(&mapped) = mat_map.get(&mat_id) {
            return mapped;
        }
        let mut mat = scene
            .get_material(mat_id)
            .cloned()
            .unwrap_or_default();
        mat.base_color_tex = mat.base_color_tex.map(&mut copy_tex);
        mat.normal_tex = mat.normal_tex.map(&mut copy_tex);
        mat.metallic_roughness_tex = mat.metallic_roughness_tex.map(&mut copy_tex);
        mat.emissive_tex = mat.emissive_tex.map(&mut copy_tex);
        let new_id = MaterialId(materials.len() as u32);
        materials.push(mat);
        mat_map.insert(mat_id, new_id);
        new_id
    };

    let mut skel_map: HashMap<SkeletonId, SkeletonId> = HashMap::new();
    let mut skeletons = Vec::new();
    let mut copy_skel = |sid: SkeletonId| -> SkeletonId {
        if let Some(&mapped) = skel_map.get(&sid) {
            return mapped;
        }
        let skel = scene
            .get_skeleton(sid)
            .cloned()
            .unwrap_or_else(|| Skeleton {
                name: "Skeleton".to_string(),
                joints: Vec::new(),
            });
        let new_id = SkeletonId(skeletons.len() as u32);
        skeletons.push(skel);
        skel_map.insert(sid, new_id);
        new_id
    };

    let mut clip_map: HashMap<ClipId, ClipId> = HashMap::new();
    let mut clips = Vec::new();
    let mut copy_clip = |cid: ClipId| -> ClipId {
        if let Some(&mapped) = clip_map.get(&cid) {
            return mapped;
        }
        let clip = scene
            .get_clip(cid)
            .cloned()
            .unwrap_or_else(|| AnimationClip {
                name: "EmptyClip".to_string(),
                duration: 1.0,
                looping: true,
                channels: Vec::new(),
            });
        let new_id = ClipId(clips.len() as u32);
        clips.push(clip);
        clip_map.insert(cid, new_id);
        new_id
    };

    let mut out_nodes = Vec::with_capacity(order.len());
    for &old_id in &order {
        let mut node = scene
            .get(old_id)
            .cloned()
            .ok_or_else(|| format!("Node {old_id:?} disappeared"))?;
        node.id = entity_map[&old_id];
        if old_id == root {
            node.parent = None;
            node.local_transform.position = Vec3::ZERO;
        } else {
            node.parent = node.parent.and_then(|p| entity_map.get(&p).copied());
        }
        node.children = node
            .children
            .iter()
            .filter_map(|c| entity_map.get(c).copied())
            .collect();
        node.world_matrix = Mat4::IDENTITY;
        node.prev_world_matrix = Mat4::IDENTITY;

        if let Some(ref mut mr) = node.mesh_renderer {
            mr.mesh_id = copy_mesh(mr.mesh_id);
            mr.material_id = copy_mat(mr.material_id);
            mr.dynamic_mesh = mr.dynamic_mesh.map(&mut copy_mesh);
        }
        if let Some(ref mut anim) = node.animator {
            anim.skeleton_id = copy_skel(anim.skeleton_id);
            anim.clip_ids = anim.clip_ids.iter().map(|&c| copy_clip(c)).collect();
        }
        if let Some(ref mut ch) = node.character {
            ch.active = false;
        }
        out_nodes.push(node);
    }

    Ok(PrefabAsset {
        version: PREFAB_FORMAT_VERSION,
        name: prefab_name,
        root_index: 0,
        nodes: out_nodes,
        meshes,
        materials,
        textures,
        skeletons,
        clips,
    })
}

/// Saves `root` and its descendants as a `.prefab.json` file at `path` and links `root` to `path`.
pub fn save_prefab_json(
    scene: &mut SceneGraph,
    root: EntityId,
    path: &Path,
) -> Result<PrefabAsset, String> {
    let stem_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.trim_end_matches(".prefab.json").trim_end_matches(".json").to_string());
    let prefab = extract_prefab(scene, root, stem_name)?;
    let json = serde_json::to_string_pretty(&prefab)
        .map_err(|e| format!("Falha ao serializar Prefab: {e}"))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("Falha ao criar pasta '{}': {e}", parent.display())
            })?;
        }
    }
    fs::write(path, json)
        .map_err(|e| format!("Falha ao gravar Prefab '{}': {e}", path.display()))?;

    let normalized = path.to_string_lossy().replace('\\', "/");
    if let Some(node) = scene.get_mut(root) {
        node.prefab_source = Some(normalized);
    }
    Ok(prefab)
}

/// Loads a [`PrefabAsset`] from disk.
pub fn load_prefab_json(path: &Path) -> Result<PrefabAsset, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Falha ao ler Prefab '{}': {e}", path.display()))?;
    let prefab: PrefabAsset = serde_json::from_str(&raw)
        .map_err(|e| format!("Prefab inválido '{}': {e}", path.display()))?;
    if prefab.version != PREFAB_FORMAT_VERSION {
        return Err(format!(
            "Versão de Prefab não suportada ({}, esperado {})",
            prefab.version, PREFAB_FORMAT_VERSION
        ));
    }
    if prefab.nodes.is_empty() {
        return Err("Prefab vazio (sem nós)".to_string());
    }
    Ok(prefab)
}

/// Instantiates a [`PrefabAsset`] into `scene` under `parent` at `spawn_position`, returning the
/// newly spawned root [`EntityId`].
pub fn instantiate_prefab(
    scene: &mut SceneGraph,
    prefab: &PrefabAsset,
    source_path: Option<String>,
    parent: Option<EntityId>,
    spawn_position: Vec3,
) -> Result<EntityId, String> {
    if prefab.nodes.is_empty() {
        return Err("Prefab não possui nós para instanciar".to_string());
    }
    let root_idx = prefab.root_index.min(prefab.nodes.len() - 1);

    // Import referenced textures, materials, meshes, skeletons, clips cleanly.
    let mut tex_remap = Vec::with_capacity(prefab.textures.len());
    for tex in &prefab.textures {
        tex_remap.push(scene.add_texture(tex.clone()));
    }
    let mut mat_remap = Vec::with_capacity(prefab.materials.len());
    for mat in &prefab.materials {
        let mut m = mat.clone();
        m.base_color_tex = m.base_color_tex.and_then(|t| tex_remap.get(t.0 as usize).copied());
        m.normal_tex = m.normal_tex.and_then(|t| tex_remap.get(t.0 as usize).copied());
        m.metallic_roughness_tex = m
            .metallic_roughness_tex
            .and_then(|t| tex_remap.get(t.0 as usize).copied());
        m.emissive_tex = m.emissive_tex.and_then(|t| tex_remap.get(t.0 as usize).copied());
        mat_remap.push(scene.add_material(m));
    }
    let mut mesh_remap = Vec::with_capacity(prefab.meshes.len());
    for mesh in &prefab.meshes {
        mesh_remap.push(scene.add_mesh(mesh.clone()));
    }
    let mut skel_remap = Vec::with_capacity(prefab.skeletons.len());
    for skel in &prefab.skeletons {
        skel_remap.push(scene.add_skeleton(skel.clone()));
    }
    let mut clip_remap = Vec::with_capacity(prefab.clips.len());
    for clip in &prefab.clips {
        clip_remap.push(scene.add_clip(clip.clone()));
    }

    // Allocate scene entities matching the prefab's node structure.
    let valid_parent = parent.filter(|pid| scene.get(*pid).is_some());
    let mut id_map: HashMap<EntityId, EntityId> = HashMap::with_capacity(prefab.nodes.len());
    let root_old_id = prefab.nodes[root_idx].id;

    // First pass: create placeholder nodes for all nodes in the prefab.
    let new_root = scene.create_node(prefab.nodes[root_idx].name.clone(), valid_parent);
    id_map.insert(root_old_id, new_root);

    for (idx, pnode) in prefab.nodes.iter().enumerate() {
        if idx == root_idx {
            continue;
        }
        let nid = scene.create_node(pnode.name.clone(), None);
        id_map.insert(pnode.id, nid);
    }

    // Second pass: copy transforms, components, and wire exact parent/children links.
    let normalized_source = source_path.map(|s| s.replace('\\', "/"));
    for (idx, pnode) in prefab.nodes.iter().enumerate() {
        let new_id = id_map[&pnode.id];
        let is_root = idx == root_idx;
        let new_parent = if is_root {
            valid_parent
        } else {
            pnode.parent.and_then(|p| id_map.get(&p).copied())
        };

        let mut cloned = pnode.clone();
        cloned.id = new_id;
        cloned.parent = new_parent;
        cloned.children = pnode
            .children
            .iter()
            .filter_map(|c| id_map.get(c).copied())
            .collect();
        if is_root {
            cloned.local_transform.position = spawn_position;
            cloned.prefab_source = normalized_source.clone().or(pnode.prefab_source.clone());
        } else {
            cloned.prefab_source = None;
        }
        if let Some(ref mut mr) = cloned.mesh_renderer {
            if let Some(&mapped_mesh) = mesh_remap.get(mr.mesh_id.0 as usize) {
                mr.mesh_id = mapped_mesh;
            }
            if let Some(&mapped_mat) = mat_remap.get(mr.material_id.0 as usize) {
                mr.material_id = mapped_mat;
            }
            if let Some(dyn_id) = mr.dynamic_mesh {
                mr.dynamic_mesh = mesh_remap.get(dyn_id.0 as usize).copied();
            }
        }
        if let Some(ref mut anim) = cloned.animator {
            if let Some(&mapped_skel) = skel_remap.get(anim.skeleton_id.0 as usize) {
                anim.skeleton_id = mapped_skel;
            }
            anim.clip_ids = anim
                .clip_ids
                .iter()
                .filter_map(|cid| clip_remap.get(cid.0 as usize).copied())
                .collect();
        }
        if let Some(ref mut ch) = cloned.character {
            ch.active = false;
        }

        if let Some(dst) = scene.get_mut(new_id) {
            *dst = cloned;
        }
    }

    // Reparent non-root nodes explicitly into SceneGraph hierarchy invariants if needed.
    for (idx, pnode) in prefab.nodes.iter().enumerate() {
        if idx == root_idx {
            continue;
        }
        let child_new = id_map[&pnode.id];
        let desired_parent = pnode
            .parent
            .and_then(|p| id_map.get(&p).copied())
            .unwrap_or(new_root);
        let _ = scene.reparent(child_new, Some(desired_parent));
    }

    scene.propagate_transforms();
    scene.sync_prev_transforms();
    Ok(new_root)
}

/// Applies changes from `instance_root` back to its source `.prefab.json` file on disk.
pub fn apply_prefab_overrides(
    scene: &mut SceneGraph,
    instance_root: EntityId,
) -> Result<PathBuf, String> {
    let source = scene
        .get(instance_root)
        .and_then(|n| n.prefab_source.clone())
        .ok_or_else(|| "O objeto selecionado não está vinculado a um Prefab.".to_string())?;
    let path = PathBuf::from(&source);
    save_prefab_json(scene, instance_root, &path)?;
    Ok(path)
}

/// Reverts `instance_root` back to its on-disk `.prefab.json` state, preserving its parent & position.
pub fn revert_prefab_instance(
    scene: &mut SceneGraph,
    instance_root: EntityId,
) -> Result<EntityId, String> {
    let (parent, pos, source) = {
        let node = scene
            .get(instance_root)
            .ok_or_else(|| "Instância de Prefab inexistente.".to_string())?;
        let src = node
            .prefab_source
            .clone()
            .ok_or_else(|| "O objeto selecionado não é uma instância de Prefab.".to_string())?;
        (node.parent, node.local_transform.position, src)
    };
    let path = PathBuf::from(&source);
    let prefab = load_prefab_json(&path)?;
    scene.delete_node_recursive(instance_root);
    instantiate_prefab(scene, &prefab, Some(source), parent, pos)
}

/// Detaches `instance_root` and its descendants from any Prefab source asset (`Unpack Prefab`).
pub fn unpack_prefab(scene: &mut SceneGraph, instance_root: EntityId) {
    let mut ids = vec![instance_root];
    ids.extend(scene.descendants(instance_root));
    for id in ids {
        if let Some(n) = scene.get_mut(id) {
            n.prefab_source = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        create_cube, create_uv_sphere, BodyKind, ColliderShape, MeshRendererComp, PhysicsComp,
        ScriptComp,
    };
    use engine_core::{Transform};
    use glam::Quat;

    #[test]
    fn prefab_save_load_instantiate_apply_revert_unpack_roundtrip() {
        let mut scene = SceneGraph::new();
        let tex_id = scene.add_texture(TextureData {
            name: "WoodTex".to_string(),
            width: 2,
            height: 2,
            rgba8: [200, 120, 60, 255].repeat(4),
            srgb: true,
        });
        let mut mat = DisneyMaterial::clearcoat_paint([0.8, 0.2, 0.1]);
        mat.base_color_tex = Some(tex_id);
        let mat_id = scene.add_material(mat);
        let mesh_id = scene.add_mesh(create_cube(1.0));
        let child_mesh_id = scene.add_mesh(create_uv_sphere(0.35, 12, 8));

        let root = scene.create_node("Bloco_Magico", None);
        if let Some(n) = scene.get_mut(root) {
            n.local_transform = Transform::from_trs(
                Vec3::new(4.0, 2.0, -3.0),
                Quat::IDENTITY,
                Vec3::splat(1.2),
            );
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id,
                material_id: mat_id,
                cast_shadows: true,
                dynamic_mesh: None,
            });
            n.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: [0.5, 0.5, 0.5],
                },
                ..Default::default()
            });
            n.script = Some(ScriptComp {
                name: "bob".to_string(),
                source: "fn on_update(ctx) {}".to_string(),
                enabled: true,
            });
        }
        let child = scene.create_node("Orbe_Filho", Some(root));
        if let Some(n) = scene.get_mut(child) {
            n.local_transform = Transform::from_position(Vec3::Y * 0.9);
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: child_mesh_id,
                material_id: mat_id,
                cast_shadows: false,
                dynamic_mesh: None,
            });
        }
        scene.propagate_transforms();

        let tmp_dir = std::env::temp_dir().join(format!("pathgame_prefab_test_{}", std::process::id()));
        let prefab_path = tmp_dir.join("Bloco_Magico.prefab.json");
        let saved = save_prefab_json(&mut scene, root, &prefab_path).expect("save prefab");
        assert_eq!(saved.nodes.len(), 2);
        assert!(prefab_path.exists());
        assert!(scene.get(root).unwrap().prefab_source.is_some());

        let loaded = load_prefab_json(&prefab_path).expect("load prefab");
        let inst_pos = Vec3::new(-2.0, 1.5, 5.0);
        let inst_root = instantiate_prefab(
            &mut scene,
            &loaded,
            Some(prefab_path.to_string_lossy().into_owned()),
            None,
            inst_pos,
        )
        .expect("instantiate prefab");
        assert_ne!(inst_root, root);

        let inst_node = scene.get(inst_root).unwrap();
        assert_eq!(inst_node.local_transform.position, inst_pos);
        assert_eq!(inst_node.children.len(), 1);
        assert!(inst_node.script.is_some());

        // Revert restores scale/name edits from disk, apply pushes edits to disk.
        if let Some(n) = scene.get_mut(inst_root) {
            n.name = "Modificado".to_string();
        }
        let reverted = revert_prefab_instance(&mut scene, inst_root).expect("revert prefab");
        assert_eq!(scene.get(reverted).unwrap().name, "Bloco_Magico");

        if let Some(n) = scene.get_mut(reverted) {
            n.name = "Bloco_Magico_V2".to_string();
        }
        apply_prefab_overrides(&mut scene, reverted).expect("apply overrides");
        let reloaded = load_prefab_json(&prefab_path).expect("reload updated prefab");
        assert_eq!(reloaded.nodes[0].name, "Bloco_Magico_V2");

        unpack_prefab(&mut scene, reverted);
        assert!(scene.get(reverted).unwrap().prefab_source.is_none());

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
