//! JSON serialization and deserialization for [`crate::SceneGraph`].

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use engine_core::{AnimationClip, DisneyMaterial, EntityId, MeshData, Skeleton, TextureData};
use serde::{Deserialize, Serialize};

use crate::graph::{SceneGraph, SceneNode};

const SCENE_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SceneSnapshot {
    version: u32,
    next_entity_id: u64,
    roots: Vec<EntityId>,
    nodes: Vec<SceneNode>,
    meshes: Vec<MeshData>,
    materials: Vec<DisneyMaterial>,
    textures: Vec<TextureData>,
    skeletons: Vec<Skeleton>,
    clips: Vec<AnimationClip>,
}

impl SceneSnapshot {
    fn from_graph(scene: &SceneGraph) -> Self {
        let mut nodes: Vec<SceneNode> = scene.nodes().values().cloned().collect();
        nodes.sort_by_key(|n| n.id.0);
        Self {
            version: SCENE_FORMAT_VERSION,
            next_entity_id: scene.next_entity_id_raw(),
            roots: scene.roots().to_vec(),
            nodes,
            meshes: scene.meshes.clone(),
            materials: scene.materials.clone(),
            textures: scene.textures.clone(),
            skeletons: scene.skeletons.clone(),
            clips: scene.clips.clone(),
        }
    }

    fn into_graph(self) -> Result<SceneGraph, String> {
        if self.version != SCENE_FORMAT_VERSION {
            return Err(format!(
                "Unsupported scene format version {} (expected {})",
                self.version, SCENE_FORMAT_VERSION
            ));
        }

        let mut nodes = HashMap::with_capacity(self.nodes.len());
        let mut max_id = 0u64;
        for node in self.nodes {
            max_id = max_id.max(node.id.0);
            if nodes.insert(node.id, node).is_some() {
                return Err("Duplicate entity ID in serialized scene".to_string());
            }
        }

        let next_entity_id = self.next_entity_id.max(max_id + 1);
        let mut graph = SceneGraph::new();
        graph.set_hierarchy(nodes, self.roots, next_entity_id);
        graph.meshes = self.meshes;
        graph.materials = self.materials;
        graph.textures = self.textures;
        graph.skeletons = self.skeletons;
        graph.clips = self.clips;
        Ok(graph)
    }
}

/// Serializes `scene` into a pretty-printed JSON string.
pub fn to_json_string(scene: &SceneGraph) -> Result<String, String> {
    let snapshot = SceneSnapshot::from_graph(scene);
    serde_json::to_string_pretty(&snapshot)
        .map_err(|e| format!("Failed to serialize scene to JSON: {e}"))
}

/// Serializes `scene` into a compact single-line JSON string.
pub fn to_compact_json_string(scene: &SceneGraph) -> Result<String, String> {
    let snapshot = SceneSnapshot::from_graph(scene);
    serde_json::to_string(&snapshot)
        .map_err(|e| format!("Failed to serialize scene to compact JSON: {e}"))
}

/// Deserializes a [`SceneGraph`] from a JSON string.
pub fn from_json_string(json: &str) -> Result<SceneGraph, String> {
    let snapshot: SceneSnapshot =
        serde_json::from_str(json).map_err(|e| format!("Failed to parse scene JSON: {e}"))?;
    snapshot.into_graph()
}

fn write_scene_file(path: &Path, json: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create parent directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }
    fs::write(path, json)
        .map_err(|e| format!("Failed to write scene file '{}': {e}", path.display()))
}

/// Saves `scene` to `path` as pretty-printed JSON.
pub fn save_scene_json(scene: &SceneGraph, path: &Path) -> Result<(), String> {
    let json = to_json_string(scene)?;
    write_scene_file(path, &json)
}

/// Saves `scene` to `path` as compact JSON (much smaller on disk).
pub fn save_scene_json_compact(scene: &SceneGraph, path: &Path) -> Result<(), String> {
    let json = to_compact_json_string(scene)?;
    write_scene_file(path, &json)
}

/// Loads a [`SceneGraph`] from a JSON file at `path`.
pub fn load_scene_json(path: &Path) -> Result<SceneGraph, String> {
    let json = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read scene file '{}': {e}", path.display()))?;
    from_json_string(&json)
}

impl SceneGraph {
    /// Serializes this scene graph into a JSON string.
    pub fn to_json_string(&self) -> Result<String, String> {
        to_json_string(self)
    }

    /// Deserializes a scene graph from a JSON string.
    pub fn from_json_string(json: &str) -> Result<Self, String> {
        from_json_string(json)
    }

    /// Saves this scene graph to `path` as JSON.
    pub fn save_scene_json(&self, path: &Path) -> Result<(), String> {
        save_scene_json(self, path)
    }

    /// Loads a scene graph from a JSON file at `path`.
    pub fn load_scene_json(path: &Path) -> Result<Self, String> {
        load_scene_json(path)
    }
}
