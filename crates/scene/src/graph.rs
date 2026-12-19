//! Hierarchical scene graph, entity storage, and asset registries.

use std::collections::{HashMap, HashSet};

use engine_core::{
    AnimationClip, ClipId, DisneyMaterial, EntityId, LightData, MaterialId, MeshData, MeshId,
    Skeleton, SkeletonId, TextureData, TextureId, Transform,
};
use glam::{Mat4, Vec3};
use log::warn;
use serde::{Deserialize, Serialize};

use crate::components::{
    AnimatorComp, AudioComp, CameraComp, CharacterComp, FurComp, MeshRendererComp, PhysicsComp,
    ScriptComp,
};

/// A single entity in the [`SceneGraph`] hierarchy with transform and optional components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneNode {
    pub id: EntityId,
    pub name: String,
    pub parent: Option<EntityId>,
    pub children: Vec<EntityId>,
    pub enabled: bool,
    pub local_transform: Transform,
    pub world_matrix: Mat4,
    pub prev_world_matrix: Mat4,
    pub mesh_renderer: Option<MeshRendererComp>,
    pub light: Option<LightData>,
    pub physics: Option<PhysicsComp>,
    pub animator: Option<AnimatorComp>,
    pub script: Option<ScriptComp>,
    pub audio: Option<AudioComp>,
    pub character: Option<CharacterComp>,
    #[serde(default)]
    pub fur: Option<FurComp>,
    #[serde(default)]
    pub camera: Option<CameraComp>,
    #[serde(default)]
    pub prefab_source: Option<String>,
}

impl SceneNode {
    /// Creates a new enabled node with identity transforms and no attached components.
    pub fn new(id: EntityId, name: impl Into<String>, parent: Option<EntityId>) -> Self {
        Self {
            id,
            name: name.into(),
            parent,
            children: Vec::new(),
            enabled: true,
            local_transform: Transform::IDENTITY,
            world_matrix: Mat4::IDENTITY,
            prev_world_matrix: Mat4::IDENTITY,
            mesh_renderer: None,
            light: None,
            physics: None,
            animator: None,
            script: None,
            audio: None,
            character: None,
            fur: None,
            camera: None,
            prefab_source: None,
        }
    }
}

/// Hierarchical scene tree and CPU asset registry for meshes, materials, textures, rigs, and clips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneGraph {
    nodes: HashMap<EntityId, SceneNode>,
    roots: Vec<EntityId>,
    next_entity_id: u64,
    pub meshes: Vec<MeshData>,
    pub materials: Vec<DisneyMaterial>,
    pub textures: Vec<TextureData>,
    pub skeletons: Vec<Skeleton>,
    pub clips: Vec<AnimationClip>,
}

impl Default for SceneGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneGraph {
    /// Creates an empty [`SceneGraph`] with entity IDs starting at `1`.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            roots: Vec::new(),
            next_entity_id: 1,
            meshes: Vec::new(),
            materials: Vec::new(),
            textures: Vec::new(),
            skeletons: Vec::new(),
            clips: Vec::new(),
        }
    }

    pub(crate) fn set_hierarchy(
        &mut self,
        nodes: HashMap<EntityId, SceneNode>,
        roots: Vec<EntityId>,
        next_entity_id: u64,
    ) {
        self.nodes = nodes;
        self.roots = roots;
        self.next_entity_id = next_entity_id;
    }

    pub(crate) fn next_entity_id_raw(&self) -> u64 {
        self.next_entity_id
    }

    fn alloc_entity_id(&mut self) -> EntityId {
        let mut id = EntityId(self.next_entity_id.max(1));
        while self.nodes.contains_key(&id) {
            id = EntityId(id.0 + 1);
        }
        self.next_entity_id = id.0 + 1;
        id
    }

    // -------------------------------------------------------------------------
    // Asset registry helpers
    // -------------------------------------------------------------------------

    /// Registers a mesh and returns its [`MeshId`].
    pub fn add_mesh(&mut self, mesh: MeshData) -> MeshId {
        let id = MeshId(self.meshes.len() as u32);
        self.meshes.push(mesh);
        id
    }

    /// Registers a material and returns its [`MaterialId`].
    pub fn add_material(&mut self, material: DisneyMaterial) -> MaterialId {
        let id = MaterialId(self.materials.len() as u32);
        self.materials.push(material);
        id
    }

    /// Registers a texture and returns its [`TextureId`].
    pub fn add_texture(&mut self, texture: TextureData) -> TextureId {
        let id = TextureId(self.textures.len() as u32);
        self.textures.push(texture);
        id
    }

    /// Registers a skeleton and returns its [`SkeletonId`].
    pub fn add_skeleton(&mut self, skeleton: Skeleton) -> SkeletonId {
        let id = SkeletonId(self.skeletons.len() as u32);
        self.skeletons.push(skeleton);
        id
    }

    /// Registers an animation clip and returns its [`ClipId`].
    pub fn add_clip(&mut self, clip: AnimationClip) -> ClipId {
        let id = ClipId(self.clips.len() as u32);
        self.clips.push(clip);
        id
    }

    /// Returns a shared reference to the mesh for `id`, if valid.
    #[inline]
    pub fn get_mesh(&self, id: MeshId) -> Option<&MeshData> {
        self.meshes.get(id.0 as usize)
    }

    /// Returns a mutable reference to the mesh for `id`, if valid.
    #[inline]
    pub fn get_mesh_mut(&mut self, id: MeshId) -> Option<&mut MeshData> {
        self.meshes.get_mut(id.0 as usize)
    }

    /// Returns a shared reference to the material for `id`, if valid.
    #[inline]
    pub fn get_material(&self, id: MaterialId) -> Option<&DisneyMaterial> {
        self.materials.get(id.0 as usize)
    }

    /// Returns a mutable reference to the material for `id`, if valid.
    #[inline]
    pub fn get_material_mut(&mut self, id: MaterialId) -> Option<&mut DisneyMaterial> {
        self.materials.get_mut(id.0 as usize)
    }

    /// Returns a shared reference to the texture for `id`, if valid.
    #[inline]
    pub fn get_texture(&self, id: TextureId) -> Option<&TextureData> {
        self.textures.get(id.0 as usize)
    }

    /// Returns a mutable reference to the texture for `id`, if valid.
    #[inline]
    pub fn get_texture_mut(&mut self, id: TextureId) -> Option<&mut TextureData> {
        self.textures.get_mut(id.0 as usize)
    }

    /// Returns a shared reference to the skeleton for `id`, if valid.
    #[inline]
    pub fn get_skeleton(&self, id: SkeletonId) -> Option<&Skeleton> {
        self.skeletons.get(id.0 as usize)
    }

    /// Returns a mutable reference to the skeleton for `id`, if valid.
    #[inline]
    pub fn get_skeleton_mut(&mut self, id: SkeletonId) -> Option<&mut Skeleton> {
        self.skeletons.get_mut(id.0 as usize)
    }

    /// Returns a shared reference to the animation clip for `id`, if valid.
    #[inline]
    pub fn get_clip(&self, id: ClipId) -> Option<&AnimationClip> {
        self.clips.get(id.0 as usize)
    }

    /// Returns a mutable reference to the animation clip for `id`, if valid.
    #[inline]
    pub fn get_clip_mut(&mut self, id: ClipId) -> Option<&mut AnimationClip> {
        self.clips.get_mut(id.0 as usize)
    }

    // -------------------------------------------------------------------------
    // Node & hierarchy operations
    // -------------------------------------------------------------------------

    /// Creates a new [`SceneNode`] under `parent` (or as a root if `None`) and returns its ID.
    ///
    /// If `parent` refers to a missing node, the new node is attached as a root instead.
    pub fn create_node(&mut self, name: impl Into<String>, parent: Option<EntityId>) -> EntityId {
        let id = self.alloc_entity_id();
        let valid_parent = match parent {
            Some(pid) if self.nodes.contains_key(&pid) => Some(pid),
            Some(pid) => {
                warn!("create_node: parent {pid:?} does not exist; attaching {id:?} as root");
                None
            }
            None => None,
        };

        let mut node = SceneNode::new(id, name, valid_parent);
        if let Some(pid) = valid_parent {
            if let Some(parent_node) = self.nodes.get_mut(&pid) {
                node.world_matrix = parent_node.world_matrix;
                node.prev_world_matrix = parent_node.world_matrix;
                parent_node.children.push(id);
            }
        } else {
            self.roots.push(id);
        }

        self.nodes.insert(id, node);
        id
    }

    /// Returns a shared reference to the node with `id`, if present.
    #[inline]
    pub fn get(&self, id: EntityId) -> Option<&SceneNode> {
        self.nodes.get(&id)
    }

    /// Returns a mutable reference to the node with `id`, if present.
    #[inline]
    pub fn get_mut(&mut self, id: EntityId) -> Option<&mut SceneNode> {
        self.nodes.get_mut(&id)
    }

    /// Returns the ordered slice of root entity IDs.
    #[inline]
    pub fn roots(&self) -> &[EntityId] {
        &self.roots
    }

    /// Returns the map of all nodes in the scene graph.
    #[inline]
    pub fn nodes(&self) -> &HashMap<EntityId, SceneNode> {
        &self.nodes
    }

    /// Returns a mutable reference to the node map.
    #[inline]
    pub fn nodes_mut(&mut self) -> &mut HashMap<EntityId, SceneNode> {
        &mut self.nodes
    }

    /// Deletes `id` and its entire descendant subtree, returning all removed entity IDs.
    pub fn delete_node_recursive(&mut self, id: EntityId) -> Vec<EntityId> {
        let Some(parent_id) = self.nodes.get(&id).map(|n| n.parent) else {
            return Vec::new();
        };

        self.detach_from_parent(id, parent_id);

        let mut removed = Vec::new();
        let mut stack = vec![id];
        let mut visited = HashSet::new();

        while let Some(curr) = stack.pop() {
            if !visited.insert(curr) {
                continue;
            }
            if let Some(node) = self.nodes.remove(&curr) {
                removed.push(curr);
                for child in node.children.into_iter().rev() {
                    stack.push(child);
                }
            }
        }

        removed
    }

    /// Reparents `id` to `new_parent` (or moves it to `roots` if `None`).
    ///
    /// Rejects missing nodes, self-parenting, and cycles.
    pub fn reparent(&mut self, id: EntityId, new_parent: Option<EntityId>) -> Result<(), String> {
        let Some(old_parent) = self.nodes.get(&id).map(|n| n.parent) else {
            return Err(format!("Entity {id:?} does not exist"));
        };

        if let Some(pid) = new_parent {
            if pid == id {
                return Err(format!("Cannot parent entity {id:?} to itself"));
            }
            if !self.nodes.contains_key(&pid) {
                return Err(format!("New parent {pid:?} does not exist"));
            }
            // Walk ancestors of `pid` to reject cycles.
            let mut cursor = Some(pid);
            let mut guard = 0usize;
            while let Some(curr) = cursor {
                if curr == id {
                    return Err(format!(
                        "Reparenting {id:?} under {pid:?} would create a cycle"
                    ));
                }
                guard += 1;
                if guard > self.nodes.len() {
                    return Err("Cycle detected while validating hierarchy".to_string());
                }
                cursor = self.nodes.get(&curr).and_then(|n| n.parent);
            }
        }

        if old_parent == new_parent {
            return Ok(());
        }

        self.detach_from_parent(id, old_parent);

        if let Some(node) = self.nodes.get_mut(&id) {
            node.parent = new_parent;
        }
        if let Some(pid) = new_parent {
            if let Some(parent_node) = self.nodes.get_mut(&pid) {
                parent_node.children.push(id);
            }
        } else {
            self.roots.push(id);
        }

        Ok(())
    }

    /// Deep-clones the subtree rooted at `id` under the same parent and returns the cloned root ID.
    ///
    /// Dynamic meshes referenced by [`MeshRendererComp::dynamic_mesh`] are cloned into fresh mesh
    /// slots, and duplicated [`CharacterComp`] entries are deactivated (`active = false`) so the
    /// scene never ends up with two active player characters unintentionally.
    pub fn duplicate_subtree(&mut self, id: EntityId) -> Option<EntityId> {
        let source_parent = self.nodes.get(&id)?.parent;

        // Collect the source subtree in pre-order traversal.
        let mut order = Vec::new();
        let mut stack = vec![id];
        let mut visited = HashSet::new();
        while let Some(curr) = stack.pop() {
            if !visited.insert(curr) {
                continue;
            }
            if let Some(node) = self.nodes.get(&curr) {
                order.push(curr);
                for &child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
        }

        let mut id_map = HashMap::with_capacity(order.len());
        for &old_id in &order {
            id_map.insert(old_id, self.alloc_entity_id());
        }

        for &old_id in &order {
            let mut cloned = self.nodes.get(&old_id)?.clone();
            let new_id = id_map[&old_id];
            cloned.id = new_id;
            cloned.parent = if old_id == id {
                source_parent
            } else {
                cloned.parent.and_then(|p| id_map.get(&p).copied())
            };
            cloned.children = cloned
                .children
                .iter()
                .filter_map(|c| id_map.get(c).copied())
                .collect();

            if let Some(ref mut mr) = cloned.mesh_renderer {
                if let Some(dyn_id) = mr.dynamic_mesh {
                    mr.dynamic_mesh = self
                        .meshes
                        .get(dyn_id.0 as usize)
                        .cloned()
                        .map(|m| self.add_mesh(m));
                }
            }
            if let Some(ref mut ch) = cloned.character {
                ch.active = false;
            }

            self.nodes.insert(new_id, cloned);
        }

        let new_root = id_map[&id];
        if let Some(pid) = source_parent {
            if let Some(parent_node) = self.nodes.get_mut(&pid) {
                parent_node.children.push(new_root);
            }
        } else {
            self.roots.push(new_root);
        }

        Some(new_root)
    }

    /// Saves each node's current `world_matrix` into `prev_world_matrix` and propagates
    /// `local_transform` matrices down the hierarchy from all roots.
    pub fn propagate_transforms(&mut self) {
        for node in self.nodes.values_mut() {
            node.prev_world_matrix = node.world_matrix;
        }

        let mut stack: Vec<(EntityId, Mat4)> = self
            .roots
            .iter()
            .rev()
            .copied()
            .map(|root| (root, Mat4::IDENTITY))
            .collect();

        let mut visited = HashSet::with_capacity(self.nodes.len());
        while let Some((id, parent_world)) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            let Some(node) = self.nodes.get_mut(&id) else {
                continue;
            };
            let world = parent_world * node.local_transform.to_matrix();
            node.world_matrix = world;

            for &child in node.children.iter().rev() {
                stack.push((child, world));
            }
        }
    }

    /// Sets `prev_world_matrix = world_matrix` on all nodes so initial motion vectors are zero.
    pub fn sync_prev_transforms(&mut self) {
        for node in self.nodes.values_mut() {
            node.prev_world_matrix = node.world_matrix;
        }
    }

    /// Alias for [`Self::sync_prev_transforms`].
    #[inline]
    pub fn reset_prev_transforms(&mut self) {
        self.sync_prev_transforms();
    }

    /// Searches the hierarchy in deterministic depth-first order for the first node named `name`.
    pub fn find_by_name(&self, name: &str) -> Option<EntityId> {
        let mut stack: Vec<EntityId> = self.roots.iter().rev().copied().collect();
        let mut visited = HashSet::new();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            if let Some(node) = self.nodes.get(&id) {
                if node.name == name {
                    return Some(id);
                }
                for &child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        None
    }

    /// Returns all descendant entity IDs of `id` in depth-first pre-order (excluding `id` itself).
    pub fn descendants(&self, id: EntityId) -> Vec<EntityId> {
        let Some(root) = self.nodes.get(&id) else {
            return Vec::new();
        };

        let mut out = Vec::new();
        let mut stack: Vec<EntityId> = root.children.iter().rev().copied().collect();
        let mut visited = HashSet::new();
        visited.insert(id);

        while let Some(curr) = stack.pop() {
            if !visited.insert(curr) {
                continue;
            }
            if let Some(node) = self.nodes.get(&curr) {
                out.push(curr);
                for &child in node.children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        out
    }

    /// Returns `true` if `id` exists and both `id` and all its ancestors have `enabled == true`.
    pub fn is_effectively_enabled(&self, id: EntityId) -> bool {
        let mut cursor = Some(id);
        let mut guard = 0usize;
        while let Some(curr) = cursor {
            let Some(node) = self.nodes.get(&curr) else {
                return false;
            };
            if !node.enabled {
                return false;
            }
            guard += 1;
            if guard > self.nodes.len() {
                return false;
            }
            cursor = node.parent;
        }
        true
    }

    /// Returns the world-space position extracted from `node.world_matrix`, or `Vec3::ZERO`.
    #[inline]
    pub fn world_position(&self, id: EntityId) -> Vec3 {
        self.nodes
            .get(&id)
            .map(|n| n.world_matrix.w_axis.truncate())
            .unwrap_or(Vec3::ZERO)
    }

    fn detach_from_parent(&mut self, id: EntityId, parent: Option<EntityId>) {
        if let Some(pid) = parent {
            if let Some(parent_node) = self.nodes.get_mut(&pid) {
                parent_node.children.retain(|&c| c != id);
            }
        } else {
            self.roots.retain(|&r| r != id);
        }
    }
}
