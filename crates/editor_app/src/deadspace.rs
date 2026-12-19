//! Procedural + CC0 photoscanned sci-fi scene builder:
//! **"USG Acheron — Deck de Engenharia"** (Dead Space industrial horror aesthetic).

use std::path::{Path, PathBuf};

use engine_core::{
    Aabb, DisneyMaterial, EntityId, LightData, LightKind, MeshData, TextureData, TextureId,
    Transform, Vertex,
};
use glam::{EulerRot, Quat, Vec3};
use gltf_loader::import_gltf_into_scene;
use image::imageops::FilterType;
use scene::{
    create_box, create_cylinder, create_plane, create_uv_sphere, AudioComp, BodyKind, CameraComp,
    ColliderShape, MeshRendererComp, PhysicsComp, SceneGraph, ScriptComp,
};
use scripting::ConsoleLog;

use crate::showcase::configure_character_ground_alignment;

/// Summary handles returned by [`build_deadspace_scene`].
pub struct DeadSpaceInfo {
    pub scene: SceneGraph,
    pub aegis_id: EntityId,
    pub camera_id: EntityId,
    pub reactor_core_id: EntityId,
}

fn find_acheron_assets_root() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("examples/EstacaoAcheron/assets"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("examples/EstacaoAcheron/assets"));
            candidates.push(exe_dir.join("../../examples/EstacaoAcheron/assets"));
            candidates.push(exe_dir.join("../../../examples/EstacaoAcheron/assets"));
        }
    }
    candidates.push(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/EstacaoAcheron/assets"),
    );
    candidates
        .into_iter()
        .find(|p| p.is_dir())
        .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
}

/// Loads a texture file from disk with `srgb = false` (shaders already apply `srgb_to_linear`
/// on `base_color_tex` and `emissive_tex`, avoiding double-gamma darkening).
fn load_texture_clamped(path: &Path, name: &str, max_dim: u32) -> Option<TextureData> {
    let img = image::open(path).ok()?;
    let resized = if img.width() > max_dim || img.height() > max_dim {
        img.resize_exact(max_dim, max_dim, FilterType::Triangle)
    } else {
        img
    };
    let rgba = resized.to_rgba8();
    Some(TextureData {
        name: name.to_string(),
        width: rgba.width(),
        height: rgba.height(),
        rgba8: rgba.into_raw(),
        srgb: false,
    })
}

fn load_pbr_triplet(
    scene: &mut SceneGraph,
    assets_root: Option<&Path>,
    stem: &str,
    max_dim: u32,
) -> (Option<TextureId>, Option<TextureId>, Option<TextureId>) {
    let Some(root) = assets_root else {
        return (None, None, None);
    };
    let tex_dir = root.join("Textures");
    let diff = load_texture_clamped(
        &tex_dir.join(format!("{stem}_diff.png")),
        &format!("{stem}_diff"),
        max_dim,
    )
    .map(|t| scene.add_texture(t));
    let nor = load_texture_clamped(
        &tex_dir.join(format!("{stem}_nor_gl.png")),
        &format!("{stem}_nor"),
        max_dim,
    )
    .map(|t| scene.add_texture(t));
    let arm = load_texture_clamped(
        &tex_dir.join(format!("{stem}_arm.png")),
        &format!("{stem}_arm"),
        max_dim,
    )
    .map(|t| scene.add_texture(t));
    (diff, nor, arm)
}

/// Ensures textures imported by `gltf_loader` use `srgb = false` (no double gamma in WGSL)
/// and stay bounded at `max_dim` so `.scene.json` stays compact and sharp in the atlas.
fn normalize_imported_textures(scene: &mut SceneGraph, start_tex_idx: usize, max_dim: u32) {
    for tex in scene.textures.iter_mut().skip(start_tex_idx) {
        tex.srgb = false;
        if tex.width > max_dim || tex.height > max_dim {
            if let Some(buf) = image::RgbaImage::from_raw(tex.width, tex.height, tex.rgba8.clone())
            {
                let resized =
                    image::imageops::resize(&buf, max_dim, max_dim, FilterType::Triangle);
                tex.width = max_dim;
                tex.height = max_dim;
                tex.rgba8 = resized.into_raw();
            }
        }
    }
}

fn subtree_world_aabb(scene: &SceneGraph, root: EntityId) -> Aabb {
    let mut out = Aabb::empty();
    let mut ids = vec![root];
    ids.extend(scene.descendants(root));
    for eid in ids {
        let Some(node) = scene.get(eid) else {
            continue;
        };
        let Some(mr) = node.mesh_renderer else {
            continue;
        };
        let Some(mesh) = scene.get_mesh(mr.dynamic_mesh.unwrap_or(mr.mesh_id)) else {
            continue;
        };
        if !mesh.aabb.is_valid() {
            continue;
        }
        let wa = mesh.aabb.transform(node.world_matrix);
        out.expand_aabb(wa);
    }
    out
}

/// Imports a `.gltf`/`.glb` model, auto-scales its largest dimension to `target_size`,
/// rotates by `rotation`, and aligns its bottom (`aabb.min.y`) cleanly to `support_y`
/// centered horizontally at `(x, z)`.
#[allow(clippy::too_many_arguments)]
fn import_grounded_prop(
    scene: &mut SceneGraph,
    parent: EntityId,
    path: &Path,
    node_name: &str,
    pos_xz: [f32; 2],
    support_y: f32,
    rotation: Quat,
    target_max_dim: f32,
    max_tex_dim: u32,
    cast_shadows: bool,
    console: &mut ConsoleLog,
) -> Option<EntityId> {
    if !path.is_file() {
        console.warn("Acheron", format!("Asset ausente: {}", path.display()));
        return None;
    }
    let tex_before = scene.textures.len();
    let root_id = match import_gltf_into_scene(path, scene, Some(parent)) {
        Ok(id) => id,
        Err(err) => {
            console.warn("Acheron", format!("Falha ao importar {}: {err}", path.display()));
            return None;
        }
    };
    normalize_imported_textures(scene, tex_before, max_tex_dim);

    if let Some(n) = scene.get_mut(root_id) {
        n.name = node_name.to_string();
        n.local_transform = Transform::from_trs(Vec3::ZERO, rotation, Vec3::ONE);
    }
    scene.propagate_transforms();

    let raw_aabb = subtree_world_aabb(scene, root_id);
    if !raw_aabb.is_valid() {
        return Some(root_id);
    }
    let ext = raw_aabb.max - raw_aabb.min;
    let max_ext = ext.x.max(ext.y).max(ext.z).max(1e-4);
    let scale = (target_max_dim / max_ext).clamp(0.02, 40.0);

    if let Some(n) = scene.get_mut(root_id) {
        n.local_transform.scale = Vec3::splat(scale);
    }
    scene.propagate_transforms();

    let scaled = subtree_world_aabb(scene, root_id);
    let center_x = 0.5 * (scaled.min.x + scaled.max.x);
    let center_z = 0.5 * (scaled.min.z + scaled.max.z);
    let offset = Vec3::new(pos_xz[0] - center_x, support_y - scaled.min.y, pos_xz[1] - center_z);
    if let Some(n) = scene.get_mut(root_id) {
        n.local_transform.position += offset;
    }
    scene.propagate_transforms();

    // Optionally disable shadow casting on fixtures so internal area lights escape cleanly.
    if !cast_shadows {
        let mut ids = vec![root_id];
        ids.extend(scene.descendants(root_id));
        for eid in ids {
            if let Some(mr) = scene.get_mut(eid).and_then(|n| n.mesh_renderer.as_mut()) {
                mr.cast_shadows = false;
            }
        }
    }

    Some(root_id)
}

/// Duplicates an already-imported grounded prop subtree (sharing all `MeshId` and `MaterialId`
/// assets to keep `.scene.json` small) and places it at `(pos_xz, support_y)` with `rotation`.
fn duplicate_grounded_prop(
    scene: &mut SceneGraph,
    source_id: EntityId,
    node_name: &str,
    pos_xz: [f32; 2],
    support_y: f32,
    rotation: Quat,
) -> Option<EntityId> {
    let dup_id = scene.duplicate_subtree(source_id)?;
    let scale = scene
        .get(source_id)
        .map(|n| n.local_transform.scale)
        .unwrap_or(Vec3::ONE);
    if let Some(n) = scene.get_mut(dup_id) {
        n.name = node_name.to_string();
        n.local_transform = Transform::from_trs(Vec3::ZERO, rotation, scale);
    }
    scene.propagate_transforms();

    let scaled = subtree_world_aabb(scene, dup_id);
    if scaled.is_valid() {
        let center_x = 0.5 * (scaled.min.x + scaled.max.x);
        let center_z = 0.5 * (scaled.min.z + scaled.max.z);
        let offset = Vec3::new(pos_xz[0] - center_x, support_y - scaled.min.y, pos_xz[1] - center_z);
        if let Some(n) = scene.get_mut(dup_id) {
            n.local_transform.position += offset;
        }
        scene.propagate_transforms();
    }
    Some(dup_id)
}

/// Scales UV coordinates of a mesh so photoscanned textures tile crisply across long panels.
fn tile_mesh_uvs(mesh: &mut MeshData, u_scale: f32, v_scale: f32) {
    for v in &mut mesh.vertices {
        v.uv[0] *= u_scale;
        v.uv[1] *= v_scale;
    }
}

/// Builds a hollow ring / torus containment mesh centered at origin in XZ plane.
fn create_torus(major_r: f32, minor_r: f32, major_segs: u32, minor_segs: u32) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for i in 0..=major_segs {
        let u = i as f32 / major_segs as f32;
        let theta = u * std::f32::consts::TAU;
        let (st, ct) = theta.sin_cos();
        for j in 0..=minor_segs {
            let v = j as f32 / minor_segs as f32;
            let phi = v * std::f32::consts::TAU;
            let (sp, cp) = phi.sin_cos();
            let r = major_r + minor_r * cp;
            let pos = Vec3::new(r * ct, minor_r * sp, r * st);
            let normal = Vec3::new(ct * cp, sp, st * cp).normalize();
            vertices.push(Vertex {
                position: pos.to_array(),
                normal: normal.to_array(),
                tangent: [-st, 0.0, ct, 1.0],
                uv: [u * 4.0, v],
            });
        }
    }
    let stride = minor_segs + 1;
    for i in 0..major_segs {
        for j in 0..minor_segs {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + j + 1;
            let d = i * stride + j + 1;
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
    let mut mesh = MeshData {
        name: "ReactorRing".to_string(),
        vertices,
        indices,
        skin: None,
        aabb: Aabb::empty(),
    };
    mesh.recompute_aabb();
    mesh.compute_tangents();
    mesh
}

/// Procedural weathered yellow/black industrial hazard stripe texture (`256×64`, `srgb = false`).
fn make_hazard_stripe_texture() -> TextureData {
    let w = 256u32;
    let h = 64u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let stripe = ((x + y) / 22) % 2 == 0;
            let grime = hash2d(x, y) * 0.16;
            let edge_wear = if y < 6 || y > h - 7 { 0.28 } else { 0.0 };
            let (r, g, b) = if stripe {
                (0.88 - grime - edge_wear, 0.62 - grime - edge_wear * 0.8, 0.09)
            } else {
                (0.08 + grime * 0.3, 0.08 + grime * 0.3, 0.09 + grime * 0.3)
            };
            rgba.push((r.clamp(0.0, 1.0) * 255.0) as u8);
            rgba.push((g.clamp(0.0, 1.0) * 255.0) as u8);
            rgba.push((b.clamp(0.0, 1.0) * 255.0) as u8);
            rgba.push(255);
        }
    }
    TextureData {
        name: "Hazard_Stripes".to_string(),
        width: w,
        height: h,
        rgba8: rgba,
        srgb: false,
    }
}

/// Deduplicates identical textures created by repeated `import_gltf_into_scene` calls and
/// remaps all material texture references to the canonical IDs.
fn dedup_scene_textures(scene: &mut SceneGraph) {
    use std::collections::HashMap;
    let mut unique: Vec<TextureData> = Vec::new();
    let mut map: Vec<TextureId> = Vec::with_capacity(scene.textures.len());
    let mut seen: HashMap<(u32, u32, usize, u64), usize> = HashMap::new();

    for tex in scene.textures.drain(..) {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in tex.rgba8.iter().step_by(17) {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        let key = (tex.width, tex.height, tex.rgba8.len(), hash);
        let idx = if let Some(&existing) = seen.get(&key) {
            if unique[existing].rgba8 == tex.rgba8 {
                existing
            } else {
                let ni = unique.len();
                unique.push(tex);
                ni
            }
        } else {
            let ni = unique.len();
            seen.insert(key, ni);
            unique.push(tex);
            ni
        };
        map.push(TextureId(idx as u32));
    }
    scene.textures = unique;
    for mat in &mut scene.materials {
        if let Some(id) = mat.base_color_tex {
            if let Some(&mapped) = map.get(id.0 as usize) {
                mat.base_color_tex = Some(mapped);
            }
        }
        if let Some(id) = mat.normal_tex {
            if let Some(&mapped) = map.get(id.0 as usize) {
                mat.normal_tex = Some(mapped);
            }
        }
        if let Some(id) = mat.metallic_roughness_tex {
            if let Some(&mapped) = map.get(id.0 as usize) {
                mat.metallic_roughness_tex = Some(mapped);
            }
        }
        if let Some(id) = mat.emissive_tex {
            if let Some(&mapped) = map.get(id.0 as usize) {
                mat.emissive_tex = Some(mapped);
            }
        }
    }
}

/// Procedural glowing electric-cyan RIG holographic terminal screen (`256×256`).
fn make_rig_screen_texture() -> TextureData {
    let s = 256u32;
    let mut rgba = Vec::with_capacity((s * s * 4) as usize);
    for y in 0..s {
        for x in 0..s {
            let fx = x as f32 / s as f32;
            let fy = y as f32 / s as f32;
            let scanline = if y % 4 == 0 { 0.72 } else { 1.0 };
            let border = fx < 0.04 || fx > 0.96 || fy < 0.04 || fy > 0.96;
            let grid = (x % 32 == 0) || (y % 32 == 0);
            // RIG ECG heartbeat wave centered vertically
            let wave_y = 0.50
                + if (0.28..0.34).contains(&fx) {
                    -((fx - 0.31) * 16.0).cos().max(0.0) * 0.14
                } else if (0.34..0.39).contains(&fx) {
                    ((fx - 0.365) * 18.0).cos().max(0.0) * 0.10
                } else {
                    (fx * 28.0).sin() * 0.012
                };
            let on_wave = (fy - wave_y).abs() < 0.016;
            // Header near top (low fy in flipped screen UVs) -> flip using (1.0 - fy)
            let uy = 1.0 - fy;
            let header = uy > 0.10 && uy < 0.17 && fx > 0.12 && fx < 0.64;
            let bar = uy > 0.72 && uy < 0.81 && fx > 0.12 && fx < 0.88 && ((x / 16) % 2 == 0);
            let bar_active = bar && fx < 0.72;
            let (r, g, b): (f32, f32, f32) = if border || on_wave || header {
                (0.24, 0.94, 1.0)
            } else if bar_active {
                (0.16, 0.86, 0.96)
            } else if bar {
                (0.06, 0.22, 0.30)
            } else if grid {
                (0.04, 0.24, 0.34)
            } else {
                (0.01, 0.05, 0.08)
            };
            rgba.push((r * scanline * 255.0).clamp(0.0, 255.0) as u8);
            rgba.push((g * scanline * 255.0).clamp(0.0, 255.0) as u8);
            rgba.push((b * scanline * 255.0).clamp(0.0, 255.0) as u8);
            rgba.push(255);
        }
    }
    TextureData {
        name: "RIG_Hologram_UI".to_string(),
        width: s,
        height: s,
        rgba8: rgba,
        srgb: false,
    }
}

/// Procedural cracked basalt + glowing molten tectonic planetoid (Aegis VII style).
fn make_cracked_planet_texture() -> TextureData {
    let w = 384u32;
    let h = 192u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let v = y as f32 / h as f32;
        for x in 0..w {
            let u = x as f32 / w as f32;
            let n1 = fbm(u * 9.0, v * 4.5);
            let n2 = fbm(u * 20.0 + 3.1, v * 10.0 - 1.7);
            let crack_raw = (n1 - 0.50).abs();
            let crack = (1.0 - (crack_raw / 0.022).clamp(0.0, 1.0)).powf(3.0);
            let crater = ((n2 - 0.45).max(0.0) * 0.9).clamp(0.0, 1.0);
            let base_r = 0.045 + crater * 0.055;
            let base_g = 0.038 + crater * 0.045;
            let base_b = 0.040 + crater * 0.042;
            let r = base_r + crack * 0.96;
            let g = base_g + crack * 0.30;
            let b = base_b + crack * 0.04;
            rgba.push((r.clamp(0.0, 1.0) * 255.0) as u8);
            rgba.push((g.clamp(0.0, 1.0) * 255.0) as u8);
            rgba.push((b.clamp(0.0, 1.0) * 255.0) as u8);
            rgba.push(255);
        }
    }
    TextureData {
        name: "AegisVII_Planet".to_string(),
        width: w,
        height: h,
        rgba8: rgba,
        srgb: false,
    }
}

#[inline]
fn hash2d(x: u32, y: u32) -> f32 {
    let mut n = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) & 0xFFFF) as f32 / 65535.0
}

fn value_noise(x: f32, y: f32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let xf = x - xi as f32;
    let yf = y - yi as f32;
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    let a = hash2d(xi as u32, yi as u32);
    let b = hash2d((xi + 1) as u32, yi as u32);
    let c = hash2d(xi as u32, (yi + 1) as u32);
    let d = hash2d((xi + 1) as u32, (yi + 1) as u32);
    (a + (b - a) * u) + ((c + (d - c) * u) - (a + (b - a) * u)) * v
}

fn fbm(x: f32, y: f32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    for _ in 0..4 {
        sum += amp * value_noise(x * freq, y * freq);
        freq *= 2.02;
        amp *= 0.5;
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn spawn_box_node(
    scene: &mut SceneGraph,
    name: &str,
    parent: EntityId,
    pos: Vec3,
    rot: Quat,
    half_extents: Vec3,
    mat_id: engine_core::MaterialId,
    uv_tile: [f32; 2],
    has_collider: bool,
) -> EntityId {
    let mut mesh = create_box(half_extents);
    tile_mesh_uvs(&mut mesh, uv_tile[0], uv_tile[1]);
    let mesh_id = scene.add_mesh(mesh);
    let id = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(id) {
        n.local_transform = Transform::from_trs(pos, rot, Vec3::ONE);
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id,
            material_id: mat_id,
            cast_shadows: true,
            dynamic_mesh: None,
        });
        if has_collider {
            n.physics = Some(PhysicsComp {
                body_kind: BodyKind::Static,
                shape: ColliderShape::Box {
                    half_extents: half_extents.to_array(),
                },
                friction: 0.7,
                ..Default::default()
            });
        }
    }
    id
}

fn spawn_point_light(
    scene: &mut SceneGraph,
    name: &str,
    parent: EntityId,
    pos: Vec3,
    color: [f32; 3],
    intensity: f32,
    range: f32,
) -> EntityId {
    let id = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(id) {
        n.local_transform = Transform::from_position(pos);
        n.light = Some(LightData {
            kind: LightKind::Point,
            color,
            intensity,
            range,
            inner_cone: 0.3,
            outer_cone: 0.6,
        });
    }
    id
}

#[allow(clippy::too_many_arguments)]
fn spawn_area_light(
    scene: &mut SceneGraph,
    name: &str,
    parent: EntityId,
    pos: Vec3,
    rot: Quat,
    width: f32,
    height: f32,
    color: [f32; 3],
    intensity: f32,
    range: f32,
) -> EntityId {
    let id = scene.create_node(name, Some(parent));
    if let Some(n) = scene.get_mut(id) {
        n.local_transform = Transform::from_trs(pos, rot, Vec3::ONE);
        n.light = Some(LightData {
            kind: LightKind::AreaQuad { width, height },
            color,
            intensity,
            range,
            inner_cone: 0.3,
            outer_cone: 0.6,
        });
    }
    id
}

/// Restyles Aegis into a Dead Space RIG Engineer (copper-bronze/titanium armor + glowing cyan RIG visor).
fn restyle_aegis_rig(scene: &mut SceneGraph, aegis_id: EntityId) {
    let mut ids = vec![aegis_id];
    ids.extend(scene.descendants(aegis_id));
    for eid in ids {
        let Some((name, mat_id)) = scene
            .get(eid)
            .and_then(|n| Some((n.name.to_ascii_lowercase(), n.mesh_renderer?.material_id)))
        else {
            continue;
        };
        let Some(mat) = scene.get_material_mut(mat_id) else {
            continue;
        };
        if name.contains("visor") || name.contains("core") || name.contains("accent") || name.contains("eye") {
            mat.base_color = [0.16, 0.90, 1.0];
            mat.emission = [0.12, 0.92, 1.0];
            mat.emission_strength = 9.5;
            mat.roughness = 0.08;
            mat.metallic = 0.2;
        } else if name.contains("armor") || name.contains("chest") || name.contains("head") || name.contains("shoulder") {
            mat.base_color = [0.34, 0.25, 0.19];
            mat.metallic = 0.88;
            mat.roughness = 0.32;
            mat.clearcoat = 0.25;
            mat.clearcoat_roughness = 0.18;
        } else if name.contains("cape") {
            mat.base_color = [0.12, 0.13, 0.15];
            mat.metallic = 0.15;
            mat.roughness = 0.78;
        } else {
            mat.base_color = [0.18, 0.20, 0.23];
            mat.metallic = 0.82;
            mat.roughness = 0.38;
        }
    }
}

/// Builds **"USG Acheron — Deck de Engenharia"**, a realistic Dead Space-style futuristic scene.
pub fn build_deadspace_scene(console: &mut ConsoleLog) -> DeadSpaceInfo {
    let mut scene = SceneGraph::new();
    let assets_root = find_acheron_assets_root();
    let root = scene.create_node("USG_Acheron_Deck_Engenharia", None);
    let arch_group = scene.create_node("Arquitetura_Corredor", Some(root));
    let bays_group = scene.create_node("Modulos_e_Props", Some(root));
    let lights_group = scene.create_node("Iluminacao_Industrial", Some(root));
    let space_group = scene.create_node("Espaco_Profundo", Some(root));

    // -------------------------------------------------------------------------
    // 1. Load CC0 Poly Haven PBR Architectural Textures + Procedural Details
    // -------------------------------------------------------------------------
    let (grate_d, grate_n, grate_mr) =
        load_pbr_triplet(&mut scene, assets_root.as_deref(), "metal_grate_rusty", 384);
    let (plate_d, plate_n, plate_mr) =
        load_pbr_triplet(&mut scene, assets_root.as_deref(), "metal_plate_02", 384);
    let (grid_d, grid_n, grid_mr) =
        load_pbr_triplet(&mut scene, assets_root.as_deref(), "rusty_metal_grid", 192);
    let (corr_d, corr_n, corr_mr) =
        load_pbr_triplet(&mut scene, assets_root.as_deref(), "corrugated_iron_02", 192);

    let hazard_tex = scene.add_texture(make_hazard_stripe_texture());
    let rig_ui_tex = scene.add_texture(make_rig_screen_texture());
    let planet_tex = scene.add_texture(make_cracked_planet_texture());

    // -------------------------------------------------------------------------
    // 2. Disney Principled PBR Sci-Fi Industrial Materials
    // -------------------------------------------------------------------------
    let floor_grate_mat = scene.add_material(DisneyMaterial {
        name: "Deck_Grade_Oxidada".to_string(),
        base_color: [0.36, 0.40, 0.44],
        metallic: if grate_mr.is_some() { 1.0 } else { 0.85 },
        roughness: if grate_mr.is_some() { 0.68 } else { 0.38 },
        specular: 0.78,
        clearcoat: 0.48,
        clearcoat_roughness: 0.18,
        normal_scale: 1.35,
        base_color_tex: grate_d,
        normal_tex: grate_n,
        metallic_roughness_tex: grate_mr,
        ..Default::default()
    });
    let wet_steel_mat = scene.add_material(DisneyMaterial {
        name: "Aco_Umido_Deck".to_string(),
        base_color: [0.24, 0.27, 0.31],
        metallic: if plate_mr.is_some() { 1.0 } else { 0.88 },
        roughness: if plate_mr.is_some() { 0.42 } else { 0.20 },
        specular: 0.90,
        clearcoat: 0.85,
        clearcoat_roughness: 0.10,
        normal_scale: 1.15,
        base_color_tex: plate_d,
        normal_tex: plate_n,
        metallic_roughness_tex: plate_mr,
        ..Default::default()
    });
    let bulkhead_rib_mat = scene.add_material(DisneyMaterial {
        name: "Costela_Titanio_Pesado".to_string(),
        base_color: [0.28, 0.31, 0.35],
        metallic: if plate_mr.is_some() { 1.0 } else { 0.86 },
        roughness: if plate_mr.is_some() { 0.65 } else { 0.34 },
        specular: 0.68,
        clearcoat: 0.22,
        clearcoat_roughness: 0.24,
        normal_scale: 1.25,
        base_color_tex: plate_d,
        normal_tex: plate_n,
        metallic_roughness_tex: plate_mr,
        ..Default::default()
    });
    let wall_hull_mat = scene.add_material(DisneyMaterial {
        name: "Casco_Painel_Industrial".to_string(),
        base_color: [0.30, 0.32, 0.35],
        metallic: if grid_mr.is_some() { 1.0 } else { 0.78 },
        roughness: if grid_mr.is_some() { 0.74 } else { 0.44 },
        normal_scale: 1.25,
        base_color_tex: grid_d,
        normal_tex: grid_n,
        metallic_roughness_tex: grid_mr,
        ..Default::default()
    });
    let ceiling_mat = scene.add_material(DisneyMaterial {
        name: "Teto_Chapa_Corrugada".to_string(),
        base_color: [0.22, 0.24, 0.28],
        metallic: if corr_mr.is_some() { 1.0 } else { 0.82 },
        roughness: if corr_mr.is_some() { 0.78 } else { 0.48 },
        normal_scale: 1.15,
        base_color_tex: corr_d,
        normal_tex: corr_n,
        metallic_roughness_tex: corr_mr,
        ..Default::default()
    });
    let dark_pipe_mat = scene.add_material(DisneyMaterial {
        name: "Tubulacao_Gunmetal".to_string(),
        base_color: [0.22, 0.24, 0.27],
        metallic: 0.90,
        roughness: 0.34,
        clearcoat: 0.28,
        clearcoat_roughness: 0.20,
        ..Default::default()
    });
    let hazard_mat = scene.add_material(DisneyMaterial {
        name: "Faixa_Perigo_Industrial".to_string(),
        base_color: [1.0, 1.0, 1.0],
        metallic: 0.25,
        roughness: 0.42,
        clearcoat: 0.22,
        base_color_tex: Some(hazard_tex),
        ..Default::default()
    });
    let cyan_conduit_mat = scene.add_material(DisneyMaterial {
        name: "Conduite_Plasma_Ciano".to_string(),
        base_color: [0.16, 0.88, 1.0],
        metallic: 0.2,
        roughness: 0.12,
        emission: [0.10, 0.84, 1.0],
        emission_strength: 7.5,
        ..Default::default()
    });
    let amber_strip_mat = scene.add_material(DisneyMaterial {
        name: "Sinal_Ambar_Industria".to_string(),
        base_color: [1.0, 0.58, 0.18],
        roughness: 0.18,
        emission: [1.0, 0.50, 0.12],
        emission_strength: 9.0,
        ..Default::default()
    });
    let red_alarm_mat = scene.add_material(DisneyMaterial {
        name: "Alarme_Quarentena".to_string(),
        base_color: [0.95, 0.04, 0.03],
        roughness: 0.15,
        emission: [1.0, 0.03, 0.02],
        emission_strength: 6.5,
        ..Default::default()
    });
    let rig_screen_mat = scene.add_material(DisneyMaterial {
        name: "Holograma_RIG".to_string(),
        base_color: [0.85, 0.98, 1.0],
        roughness: 0.12,
        emission: [0.22, 0.88, 1.0],
        emission_strength: 4.5,
        base_color_tex: Some(rig_ui_tex),
        emissive_tex: Some(rig_ui_tex),
        ..Default::default()
    });
    let cryo_glass_mat = scene.add_material(DisneyMaterial {
        name: "Vidro_Criogenico".to_string(),
        base_color: [0.68, 0.92, 0.98],
        metallic: 0.0,
        roughness: 0.04,
        ior: 1.48,
        transmission: 0.94,
        clearcoat: 0.35,
        clearcoat_roughness: 0.04,
        ..Default::default()
    });
    let plasma_core_mat = scene.add_material(DisneyMaterial {
        name: "Nucleo_Singularidade".to_string(),
        base_color: [1.0, 0.62, 0.22],
        roughness: 0.08,
        emission: [1.0, 0.44, 0.08],
        emission_strength: 14.0,
        ..Default::default()
    });
    let planet_mat = scene.add_material(DisneyMaterial {
        name: "Planetoide_Fraturado".to_string(),
        base_color: [0.65, 0.58, 0.54],
        roughness: 0.92,
        metallic: 0.04,
        emission: [1.0, 0.38, 0.10],
        emission_strength: 1.65,
        base_color_tex: Some(planet_tex),
        emissive_tex: Some(planet_tex),
        ..Default::default()
    });
    let rock_mat = scene.add_material(DisneyMaterial {
        name: "Asteroide_Basalto".to_string(),
        base_color: [0.16, 0.14, 0.13],
        roughness: 0.88,
        metallic: 0.08,
        ..Default::default()
    });

    // -------------------------------------------------------------------------
    // 3. Enclosed Heavy Industrial Octagonal Spacecraft Corridor
    //    z = +10.5 (rear airlock) to z = -11.6 (observation window), x = ±3.6, y = 0..4.6
    // -------------------------------------------------------------------------
    // Sub-floor recessed trench
    spawn_box_node(
        &mut scene,
        "SubPiso_Canaleta",
        arch_group,
        Vec3::new(0.0, -0.45, -0.5),
        Quat::IDENTITY,
        Vec3::new(3.8, 0.10, 11.4),
        ceiling_mat,
        [3.0, 8.0],
        true,
    );
    // Central grated walkway
    spawn_box_node(
        &mut scene,
        "Passarela_Central_Grade",
        arch_group,
        Vec3::new(0.0, -0.06, -0.5),
        Quat::IDENTITY,
        Vec3::new(1.55, 0.06, 11.2),
        floor_grate_mat,
        [2.5, 14.0],
        true,
    );
    // Flanking wet steel catwalk decks (strong specular reflections of cyan/amber!)
    for (label, sx) in [("Deck_Esquerdo_Aco", -2.55), ("Deck_Direito_Aco", 2.55)] {
        spawn_box_node(
            &mut scene,
            label,
            arch_group,
            Vec3::new(sx, -0.08, -0.5),
            Quat::IDENTITY,
            Vec3::new(1.05, 0.08, 11.2),
            wet_steel_mat,
            [1.6, 12.0],
            true,
        );
        // Hazard warning strip edging
        let edge_x = if sx < 0.0 { -1.52 } else { 1.52 };
        spawn_box_node(
            &mut scene,
            &format!("Faixa_Perigo_{}", if sx < 0.0 { "E" } else { "D" }),
            arch_group,
            Vec3::new(edge_x, 0.005, -0.5),
            Quat::IDENTITY,
            Vec3::new(0.09, 0.008, 11.0),
            hazard_mat,
            [1.0, 16.0],
            false,
        );
        // Glowing floor conduit recessed alongside hazard line
        let conduit_x = if sx < 0.0 { -1.68 } else { 1.68 };
        spawn_box_node(
            &mut scene,
            &format!("Conduite_Piso_{}", if sx < 0.0 { "E" } else { "D" }),
            arch_group,
            Vec3::new(conduit_x, -0.01, -0.5),
            Quat::IDENTITY,
            Vec3::new(0.035, 0.012, 10.6),
            cyan_conduit_mat,
            [1.0, 1.0],
            false,
        );
    }

    // Side hull walls & ceiling
    for (label, sx) in [("Parede_Casco_E", -3.68), ("Parede_Casco_D", 3.68)] {
        spawn_box_node(
            &mut scene,
            label,
            arch_group,
            Vec3::new(sx, 2.30, -0.5),
            Quat::IDENTITY,
            Vec3::new(0.14, 2.45, 11.4),
            wall_hull_mat,
            [6.0, 3.0],
            true,
        );
        // Longitudinal industrial coolant pipes along full corridor length (full height = 22.0)
        let pipe_mesh = scene.add_mesh(create_cylinder(0.11, 22.0, 16));
        let pid = scene.create_node(
            format!("Tubulacao_Superior_{}", if sx < 0.0 { "E" } else { "D" }),
            Some(arch_group),
        );
        if let Some(n) = scene.get_mut(pid) {
            n.local_transform = Transform::from_trs(
                Vec3::new(sx * 0.87, 3.85, -0.5),
                Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::ONE,
            );
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: pipe_mesh,
                material_id: dark_pipe_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
        let pipe_low = scene.create_node(
            format!("Tubulacao_Inferior_{}", if sx < 0.0 { "E" } else { "D" }),
            Some(arch_group),
        );
        if let Some(n) = scene.get_mut(pipe_low) {
            n.local_transform = Transform::from_trs(
                Vec3::new(sx * 0.90, 0.28, -0.5),
                Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::ONE,
            );
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: pipe_mesh,
                material_id: dark_pipe_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
    }

    // Ceiling hull plate + twin overhead structural beams
    spawn_box_node(
        &mut scene,
        "Teto_Corrugado_Casco",
        arch_group,
        Vec3::new(0.0, 4.65, -0.5),
        Quat::IDENTITY,
        Vec3::new(3.9, 0.14, 11.4),
        ceiling_mat,
        [4.0, 12.0],
        true,
    );
    for (label, bx) in [("Viga_Teto_E", -1.45), ("Viga_Teto_D", 1.45)] {
        spawn_box_node(
            &mut scene,
            label,
            arch_group,
            Vec3::new(bx, 4.40, -0.5),
            Quat::IDENTITY,
            Vec3::new(0.18, 0.14, 11.1),
            bulkhead_rib_mat,
            [1.0, 10.0],
            false,
        );
    }

    // Rear sealed airlock blast door (z = +10.7)
    spawn_box_node(
        &mut scene,
        "Comporta_Airlock_Traseira",
        arch_group,
        Vec3::new(0.0, 2.3, 10.75),
        Quat::IDENTITY,
        Vec3::new(3.8, 2.45, 0.18),
        bulkhead_rib_mat,
        [2.0, 2.0],
        true,
    );
    for (i, lx) in [-1.1_f32, 1.1_f32].into_iter().enumerate() {
        spawn_box_node(
            &mut scene,
            &format!("Trava_Airlock_{}", i + 1),
            arch_group,
            Vec3::new(lx, 2.0, 10.52),
            Quat::IDENTITY,
            Vec3::new(0.05, 1.25, 0.04),
            red_alarm_mat,
            [1.0, 1.0],
            false,
        );
    }

    // 7 Repeating Chamfered Dead Space Octagonal Bulkhead Ribs
    for (i, rz) in [9.0_f32, 5.8, 2.6, -0.6, -3.8, -7.0, -10.2]
        .into_iter()
        .enumerate()
    {
        let rib_grp = scene.create_node(format!("Costela_Estrutural_{}", i + 1), Some(arch_group));
        if let Some(n) = scene.get_mut(rib_grp) {
            n.local_transform = Transform::from_position(Vec3::new(0.0, 0.0, rz));
        }
        // Overhead cross-beam
        spawn_box_node(
            &mut scene,
            "Trave_Teto",
            rib_grp,
            Vec3::new(0.0, 4.30, 0.0),
            Quat::IDENTITY,
            Vec3::new(3.55, 0.28, 0.28),
            bulkhead_rib_mat,
            [3.0, 0.5],
            false,
        );
        for sx in [-1.0_f32, 1.0_f32] {
            let side = if sx < 0.0 { "E" } else { "D" };
            // Main vertical column (flush with hull wall at x = ±3.68)
            spawn_box_node(
                &mut scene,
                &format!("Coluna_{side}"),
                rib_grp,
                Vec3::new(sx * 3.34, 2.25, 0.0),
                Quat::IDENTITY,
                Vec3::new(0.30, 2.30, 0.28),
                bulkhead_rib_mat,
                [0.5, 2.5],
                true,
            );
            // 45° upper chamfer haunch tucked tightly into wall-ceiling corner
            spawn_box_node(
                &mut scene,
                &format!("Chanfro_Sup_{side}"),
                rib_grp,
                Vec3::new(sx * 2.98, 4.02, 0.0),
                Quat::from_rotation_z(-sx * std::f32::consts::FRAC_PI_4),
                Vec3::new(0.86, 0.28, 0.25),
                bulkhead_rib_mat,
                [1.0, 0.5],
                false,
            );
            // 45° lower kick-plate tucked tightly into wall-floor corner
            spawn_box_node(
                &mut scene,
                &format!("Chanfro_Inf_{side}"),
                rib_grp,
                Vec3::new(sx * 3.12, 0.20, 0.0),
                Quat::from_rotation_z(sx * std::f32::consts::FRAC_PI_4),
                Vec3::new(0.58, 0.22, 0.25),
                bulkhead_rib_mat,
                [0.8, 0.4],
                false,
            );
            // Subtle warm amber marker LED strips on alternate ribs
            if i == 1 || i == 3 || i == 5 {
                spawn_box_node(
                    &mut scene,
                    &format!("LED_Rib_{side}"),
                    rib_grp,
                    Vec3::new(sx * 2.95, 1.75, 0.29),
                    Quat::IDENTITY,
                    Vec3::new(0.03, 0.38, 0.02),
                    amber_strip_mat,
                    [1.0, 1.0],
                    false,
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. Far-End Armored Observation Viewport (z = -11.6)
    // -------------------------------------------------------------------------
    let vp_grp = scene.create_node("Janela_Observacao_Blindada", Some(arch_group));
    if let Some(n) = scene.get_mut(vp_grp) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.0, -11.6));
    }
    // Lower sill & upper lintel
    spawn_box_node(
        &mut scene,
        "Peitoril_Janela",
        vp_grp,
        Vec3::new(0.0, 0.52, 0.0),
        Quat::IDENTITY,
        Vec3::new(3.8, 0.52, 0.28),
        bulkhead_rib_mat,
        [3.0, 0.8],
        true,
    );
    spawn_box_node(
        &mut scene,
        "Verga_Janela",
        vp_grp,
        Vec3::new(0.0, 4.10, 0.0),
        Quat::IDENTITY,
        Vec3::new(3.8, 0.55, 0.28),
        bulkhead_rib_mat,
        [3.0, 0.8],
        true,
    );
    // Vertical armored mullions
    for (i, mx) in [-3.15_f32, -1.55, 1.55, 3.15].into_iter().enumerate() {
        let hw = if mx.abs() > 2.5 { 0.45 } else { 0.14 };
        spawn_box_node(
            &mut scene,
            &format!("Montante_Janela_{}", i + 1),
            vp_grp,
            Vec3::new(mx, 2.30, 0.0),
            Quat::IDENTITY,
            Vec3::new(hw, 1.35, 0.26),
            bulkhead_rib_mat,
            [0.6, 1.8],
            true,
        );
    }
    // Crossbar reinforcing the armored observation window framing deep space cleanly
    spawn_box_node(
        &mut scene,
        "Travessa_Janela",
        vp_grp,
        Vec3::new(0.0, 2.30, 0.0),
        Quat::IDENTITY,
        Vec3::new(3.2, 0.045, 0.14),
        dark_pipe_mat,
        [2.0, 0.2],
        false,
    );

    // -------------------------------------------------------------------------
    // 5. Left Bay 1 (z = +3.8): RIG Holographic Medical & Upgrade Terminal
    // -------------------------------------------------------------------------
    let rig_grp = scene.create_node("Estacao_Medica_RIG", Some(bays_group));
    if let Some(n) = scene.get_mut(rig_grp) {
        n.local_transform = Transform::from_position(Vec3::new(-2.95, 0.0, 4.1));
    }
    spawn_box_node(
        &mut scene,
        "Base_Terminal_RIG",
        rig_grp,
        Vec3::new(0.0, 1.25, 0.0),
        Quat::IDENTITY,
        Vec3::new(0.32, 1.25, 0.95),
        bulkhead_rib_mat,
        [1.0, 1.5],
        true,
    );
    let screen_mesh = scene.add_mesh(create_plane(1.30, 0.95, 2));
    let screen_id = scene.create_node("Tela_Holograma_RIG", Some(rig_grp));
    if let Some(n) = scene.get_mut(screen_id) {
        n.local_transform = Transform::from_trs(
            Vec3::new(0.36, 1.55, 0.0),
            Quat::from_euler(EulerRot::YXZ, std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2, 0.0),
            Vec3::ONE,
        );
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: screen_mesh,
            material_id: rig_screen_mat,
            cast_shadows: false,
            dynamic_mesh: None,
        });
        n.script = Some(ScriptComp {
            name: "hologram_console".to_string(),
            source: include_str!("../../../examples/EstacaoAcheron/assets/scripts/hologram_console.rhai")
                .to_string(),
            enabled: true,
        });
    }

    // -------------------------------------------------------------------------
    // 6. Right Bay 1 (z = +4.1): Quarantine Electrical Control + Alarm Strobe
    // -------------------------------------------------------------------------
    spawn_box_node(
        &mut scene,
        "Suporte_Alarme_Quarentena",
        bays_group,
        Vec3::new(3.46, 2.75, 4.1),
        Quat::IDENTITY,
        Vec3::new(0.12, 0.15, 0.15),
        dark_pipe_mat,
        [1.0, 1.0],
        false,
    );
    let beacon_mesh = scene.add_mesh(create_uv_sphere(0.095, 16, 12));
    let beacon_id = scene.create_node("Alarme_Quarentena_Strobe", Some(bays_group));
    if let Some(n) = scene.get_mut(beacon_id) {
        n.local_transform = Transform::from_position(Vec3::new(3.32, 2.75, 4.1));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: beacon_mesh,
            material_id: red_alarm_mat,
            cast_shadows: false,
            dynamic_mesh: None,
        });
        n.script = Some(ScriptComp {
            name: "alarm_beacon".to_string(),
            source: include_str!("../../../examples/EstacaoAcheron/assets/scripts/alarm_beacon.rhai")
                .to_string(),
            enabled: true,
        });
    }

    // -------------------------------------------------------------------------
    // 7. Left Bay 2 (z = -2.2): Bio-Cryo Containment Glass Chamber
    //    Note: create_cylinder takes FULL height.
    // -------------------------------------------------------------------------
    let cryo_grp = scene.create_node("Camara_Bio_Criogenia", Some(bays_group));
    if let Some(n) = scene.get_mut(cryo_grp) {
        n.local_transform = Transform::from_position(Vec3::new(-2.45, 0.0, -2.2));
    }
    let cap_mesh = scene.add_mesh(create_cylinder(0.62, 0.36, 24));
    for (label, cy) in [("Base_Cryo", 0.18), ("Topo_Cryo", 2.82)] {
        let cid = scene.create_node(label, Some(cryo_grp));
        if let Some(n) = scene.get_mut(cid) {
            n.local_transform = Transform::from_position(Vec3::new(0.0, cy, 0.0));
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: cap_mesh,
                material_id: bulkhead_rib_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
    }
    let glass_cyl = scene.add_mesh(create_cylinder(0.54, 2.28, 28));
    let cryo_glass_id = scene.create_node("Cilindro_Vidro_Cryo", Some(cryo_grp));
    if let Some(n) = scene.get_mut(cryo_glass_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 1.50, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: glass_cyl,
            material_id: cryo_glass_mat,
            cast_shadows: false,
            dynamic_mesh: None,
        });
    }
    let bio_core = scene.add_mesh(create_cylinder(0.16, 2.20, 20));
    let bio_id = scene.create_node("Nucleo_Bioluminescente", Some(cryo_grp));
    if let Some(n) = scene.get_mut(bio_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 1.50, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: bio_core,
            material_id: cyan_conduit_mat,
            cast_shadows: false,
            dynamic_mesh: None,
        });
    }

    // -------------------------------------------------------------------------
    // 8. Right Bay 2 (z = -2.2): Engineering Workbench holding DamagedHelmet
    // -------------------------------------------------------------------------
    let bench_top_y = 0.88_f32;
    spawn_box_node(
        &mut scene,
        "Bancada_Engenharia_Tampo",
        bays_group,
        Vec3::new(2.50, bench_top_y - 0.05, -2.2),
        Quat::IDENTITY,
        Vec3::new(0.65, 0.05, 1.15),
        wet_steel_mat,
        [1.5, 2.0],
        true,
    );
    for (i, lz) in [-3.15_f32, -1.25_f32].into_iter().enumerate() {
        spawn_box_node(
            &mut scene,
            &format!("Bancada_Suporte_{}", i + 1),
            bays_group,
            Vec3::new(2.50, 0.41, lz),
            Quat::IDENTITY,
            Vec3::new(0.55, 0.41, 0.08),
            dark_pipe_mat,
            [1.0, 1.0],
            true,
        );
    }

    // -------------------------------------------------------------------------
    // 9. Far End (z = -8.2): Rotating Singularity Plasma Reactor Core
    // -------------------------------------------------------------------------
    let reactor_base = scene.create_node("Reator_Singularidade_Base", Some(bays_group));
    if let Some(n) = scene.get_mut(reactor_base) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.0, -8.2));
    }
    let ped_mesh = scene.add_mesh(create_cylinder(1.05, 0.56, 8));
    let ped_id = scene.create_node("Pedestal_Reator", Some(reactor_base));
    if let Some(n) = scene.get_mut(ped_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 0.28, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: ped_mesh,
            material_id: bulkhead_rib_mat,
            cast_shadows: true,
            dynamic_mesh: None,
        });
    }
    let core_mesh = scene.add_mesh(create_uv_sphere(0.56, 28, 22));
    let reactor_core_id = scene.create_node("Nucleo_Singularidade", Some(reactor_base));
    if let Some(n) = scene.get_mut(reactor_core_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 1.92, 0.0));
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: core_mesh,
            material_id: plasma_core_mat,
            cast_shadows: false,
            dynamic_mesh: None,
        });
        n.script = Some(ScriptComp {
            name: "reactor_core_spin".to_string(),
            source: include_str!("../../../examples/EstacaoAcheron/assets/scripts/reactor_core_spin.rhai")
                .to_string(),
            enabled: true,
        });
    }
    let ring_mesh = scene.add_mesh(create_torus(0.95, 0.075, 36, 12));
    for (i, tilt) in [0.42_f32, -0.58_f32].into_iter().enumerate() {
        let rid = scene.create_node(format!("Anel_Contencao_{}", i + 1), Some(reactor_core_id));
        if let Some(n) = scene.get_mut(rid) {
            n.local_transform = Transform::from_trs(
                Vec3::ZERO,
                Quat::from_euler(
                    EulerRot::XYZ,
                    tilt,
                    i as f32 * 1.1,
                    tilt * 0.5,
                ),
                Vec3::ONE,
            );
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: ring_mesh,
                material_id: dark_pipe_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
    }
    // Twin vertical cyan stabilizer pylons framing the reactor (full height = 3.90)
    let pylon_mesh = scene.add_mesh(create_cylinder(0.11, 3.90, 12));
    for (label, px) in [("Estabilizador_E", -1.45), ("Estabilizador_D", 1.45)] {
        let pid = scene.create_node(label, Some(reactor_base));
        if let Some(n) = scene.get_mut(pid) {
            n.local_transform = Transform::from_position(Vec3::new(px, 1.95, 0.0));
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: pylon_mesh,
                material_id: bulkhead_rib_mat,
                cast_shadows: true,
                dynamic_mesh: None,
            });
        }
        spawn_box_node(
            &mut scene,
            &format!("Fita_Energia_{label}"),
            reactor_base,
            Vec3::new(px * 0.90, 1.92, 0.14),
            Quat::IDENTITY,
            Vec3::new(0.025, 1.35, 0.02),
            cyan_conduit_mat,
            [1.0, 1.0],
            false,
        );
    }

    // -------------------------------------------------------------------------
    // 10. Deep-Space Exterior: Cracked Planetoid + Floating Asteroids
    // -------------------------------------------------------------------------
    let planet_mesh = scene.add_mesh(create_uv_sphere(8.2, 48, 36));
    let planet_id = scene.create_node("Planetoide_AegisVII", Some(space_group));
    if let Some(n) = scene.get_mut(planet_id) {
        n.local_transform = Transform::from_trs(
            Vec3::new(1.8, 3.0, -30.0),
            Quat::from_euler(EulerRot::YXZ, 0.65, 0.22, -0.18),
            Vec3::ONE,
        );
        n.mesh_renderer = Some(MeshRendererComp {
            mesh_id: planet_mesh,
            material_id: planet_mat,
            cast_shadows: false,
            dynamic_mesh: None,
        });
    }
    for (i, (pos, r)) in [
        (Vec3::new(-5.8, 3.6, -21.0), 1.15_f32),
        (Vec3::new(-2.4, 1.2, -17.5), 0.55),
        (Vec3::new(4.9, 0.8, -19.2), 0.72),
    ]
    .into_iter()
    .enumerate()
    {
        let ast_mesh = scene.add_mesh(create_uv_sphere(r, 12, 9));
        let aid = scene.create_node(format!("Asteroide_{}", i + 1), Some(space_group));
        if let Some(n) = scene.get_mut(aid) {
            n.local_transform = Transform::from_trs(
                pos,
                Quat::from_euler(EulerRot::XYZ, i as f32 * 0.7, i as f32 * 1.1, 0.4),
                Vec3::new(1.3, 0.78, 0.92),
            );
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id: ast_mesh,
                material_id: rock_mat,
                cast_shadows: false,
                dynamic_mesh: None,
            });
        }
    }

    // -------------------------------------------------------------------------
    // 11. Import Real CC0 Poly Haven & Khronos glTF/GLB Assets from Disk
    // -------------------------------------------------------------------------
    if let Some(ref root_dir) = assets_root {
        let models = root_dir.join("models");

        // Khronos Hero Sci-Fi Damaged Helmet resting on the engineering workbench
        import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("DamagedHelmet.glb"),
            "Capacete_Danificado_Hero",
            [2.42, -2.15],
            bench_top_y,
            Quat::from_euler(EulerRot::YXZ, -1.05, 0.0, 0.0),
            0.52,
            384,
            true,
            console,
        );

        // Engineering tool cart + medkit near RIG station
        import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("tool_cart/tool_cart.gltf"),
            "Carrinho_Ferramentas_RIG",
            [-2.45, 2.35],
            0.0,
            Quat::from_rotation_y(1.2),
            1.15,
            192,
            true,
            console,
        );
        import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("medical_box/medical_box.gltf"),
            "Kit_Medico_RIG",
            [-2.42, 2.35],
            0.85,
            Quat::from_rotation_y(0.95),
            0.38,
            160,
            true,
            console,
        );

        // Electrical junction box + vintage spacecraft telemetry instrument (Right Bay 1)
        import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("utility_box_01/utility_box_01.gltf"),
            "Quadro_Eletrico_Quarentena",
            [3.25, 4.10],
            1.15,
            Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
            0.95,
            160,
            true,
            console,
        );
        import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("vintage_spacecraft_instrument/vintage_spacecraft_instrument.gltf"),
            "Instrumento_Telemetria",
            [2.68, 4.15],
            0.0,
            Quat::from_rotation_y(-1.35),
            0.90,
            160,
            true,
            console,
        );

        // Hazard barrel + pressurized propane cylinders (duplicate shares meshes/materials)
        import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("Barrel_01/Barrel_01.gltf"),
            "Tambor_Explosivo_A",
            [2.72, -0.45],
            0.0,
            Quat::from_rotation_y(0.6),
            0.96,
            192,
            true,
            console,
        );
        if let Some(tank_a) = import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("propane_tank/propane_tank.gltf"),
            "Cilindro_Gas_A",
            [2.58, -4.45],
            0.0,
            Quat::from_rotation_y(-0.5),
            0.78,
            160,
            true,
            console,
        ) {
            duplicate_grounded_prop(
                &mut scene,
                tank_a,
                "Cilindro_Gas_B",
                [-2.62, -4.85],
                0.0,
                Quat::from_rotation_y(0.8),
            );
        }

        // 3 Overhead caged fluorescent lights (middle one flickers; copies share meshes/materials)
        let light_zs = [6.4_f32, 0.9, -4.8];
        if let Some(first_light) = import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("caged_hanging_light/caged_hanging_light.gltf"),
            "Luminaria_Teto_1",
            [0.0, light_zs[0]],
            3.86,
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            1.45,
            160,
            false,
            console,
        ) {
            for (i, &lz) in light_zs[1..].iter().enumerate() {
                if let Some(lid) = duplicate_grounded_prop(
                    &mut scene,
                    first_light,
                    &format!("Luminaria_Teto_{}", i + 2),
                    [0.0, lz],
                    3.86,
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                ) {
                    if i == 0 {
                        if let Some(n) = scene.get_mut(lid) {
                            n.script = Some(ScriptComp {
                                name: "flickering_corridor_light".to_string(),
                                source: include_str!(
                                    "../../../examples/EstacaoAcheron/assets/scripts/flickering_corridor_light.rhai"
                                )
                                .to_string(),
                                enabled: true,
                            });
                        }
                    }
                }
            }
        }

        // 4 Industrial wall sconces mounted on bulkhead bays (copies share meshes/materials)
        let sconce_specs = [
            (-3.30_f32, 0.95_f32, std::f32::consts::FRAC_PI_2),
            (3.30, 0.95, -std::f32::consts::FRAC_PI_2),
            (-3.30, -5.45, std::f32::consts::FRAC_PI_2),
            (3.30, -5.45, -std::f32::consts::FRAC_PI_2),
        ];
        if let Some(first_sconce) = import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("industrial_wall_lamp/industrial_wall_lamp.gltf"),
            "Arandela_Industrial_1",
            [sconce_specs[0].0, sconce_specs[0].1],
            2.25,
            Quat::from_rotation_y(sconce_specs[0].2),
            0.55,
            160,
            false,
            console,
        ) {
            for (i, &(wx, wz, ry)) in sconce_specs[1..].iter().enumerate() {
                duplicate_grounded_prop(
                    &mut scene,
                    first_sconce,
                    &format!("Arandela_Industrial_{}", i + 2),
                    [wx, wz],
                    2.25,
                    Quat::from_rotation_y(ry),
                );
            }
        }

        // 2 Sweeping CCTV security cameras (copy shares meshes/materials)
        let cctv_specs = [(-2.95_f32, 5.2_f32, 0.75_f32), (2.95, -6.3, -2.35)];
        if let Some(first_cam) = import_grounded_prop(
            &mut scene,
            bays_group,
            &models.join("security_camera_01/security_camera_01.gltf"),
            "Camera_CCTV_1",
            [cctv_specs[0].0, cctv_specs[0].1],
            3.35,
            Quat::from_rotation_y(cctv_specs[0].2),
            0.45,
            160,
            false,
            console,
        ) {
            let cctv_script = include_str!(
                "../../../examples/EstacaoAcheron/assets/scripts/security_cam_sweep.rhai"
            );
            if let Some(n) = scene.get_mut(first_cam) {
                n.script = Some(ScriptComp {
                    name: "security_cam_sweep".to_string(),
                    source: cctv_script.to_string(),
                    enabled: true,
                });
            }
            duplicate_grounded_prop(
                &mut scene,
                first_cam,
                "Camera_CCTV_2",
                [cctv_specs[1].0, cctv_specs[1].1],
                3.35,
                Quat::from_rotation_y(cctv_specs[1].2),
            );
        }
    } else {
        console.warn(
            "Acheron",
            "Pasta examples/EstacaoAcheron/assets não encontrada; usando apenas geometria procedural.",
        );
    }

    // -------------------------------------------------------------------------
    // 12. Cinematic Path-Traced Lighting Rig (High-Contrast Dead Space Mood)
    // -------------------------------------------------------------------------
    let down_rot = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    spawn_area_light(
        &mut scene,
        "Luz_Teto_Entrada",
        lights_group,
        Vec3::new(0.0, 3.62, 6.4),
        down_rot,
        1.40,
        0.55,
        [0.50, 0.78, 1.0],
        7.5,
        14.0,
    );
    spawn_area_light(
        &mut scene,
        "Luz_Teto_Meio",
        lights_group,
        Vec3::new(0.0, 3.62, 0.9),
        down_rot,
        1.40,
        0.55,
        [0.44, 0.72, 1.0],
        3.2,
        12.0,
    );
    spawn_area_light(
        &mut scene,
        "Luz_Teto_Reator",
        lights_group,
        Vec3::new(0.0, 3.62, -4.8),
        down_rot,
        1.40,
        0.55,
        [0.50, 0.78, 1.0],
        6.5,
        14.0,
    );

    // Warm sodium-amber bulkhead sconces & workbench accent
    spawn_point_light(
        &mut scene,
        "Luz_Ambar_Bancada",
        lights_group,
        Vec3::new(2.15, 2.00, -2.0),
        [1.0, 0.50, 0.16],
        9.5,
        9.5,
    );
    spawn_point_light(
        &mut scene,
        "Luz_Ambar_Corredor_E",
        lights_group,
        Vec3::new(-2.60, 2.25, 0.95),
        [1.0, 0.44, 0.12],
        5.5,
        8.5,
    );

    // Plasma Singularity Core glow
    spawn_point_light(
        &mut scene,
        "Luz_Reator_Plasma",
        lights_group,
        Vec3::new(0.0, 2.05, -7.85),
        [1.0, 0.40, 0.08],
        22.0,
        17.0,
    );
    // Cool electric-cyan RIG & Cryo glow
    spawn_point_light(
        &mut scene,
        "Luz_RIG_Medica",
        lights_group,
        Vec3::new(-2.15, 1.65, 4.1),
        [0.10, 0.86, 1.0],
        7.5,
        9.0,
    );
    spawn_point_light(
        &mut scene,
        "Luz_Bio_Criogenia",
        lights_group,
        Vec3::new(-1.85, 1.65, -2.2),
        [0.08, 0.90, 0.98],
        8.5,
        9.0,
    );
    // Crimson quarantine emergency strobe glow
    spawn_point_light(
        &mut scene,
        "Luz_Quarentena_Vermelha",
        lights_group,
        Vec3::new(2.85, 2.65, 4.1),
        [1.0, 0.05, 0.04],
        6.5,
        8.5,
    );

    // Subtle cool rim light illuminating the cracked planetoid exterior silhouette
    spawn_point_light(
        &mut scene,
        "Luz_Espaco_Rim_Planeta",
        space_group,
        Vec3::new(-16.0, 12.0, -20.0),
        [0.55, 0.72, 1.0],
        95.0,
        60.0,
    );

    // -------------------------------------------------------------------------
    // 13. Playable Character: Aegis restyled as Dead Space RIG Engineer
    // -------------------------------------------------------------------------
    let aegis_id = characters::spawn_aegis(&mut scene, Vec3::new(0.0, 0.0, 6.2), true);
    configure_character_ground_alignment(
        &mut scene,
        aegis_id,
        Vec3::new(0.0, 0.0, 6.2),
        Quat::IDENTITY,
        0.90,
    );
    restyle_aegis_rig(&mut scene, aegis_id);
    if let Some(n) = scene.get_mut(aegis_id) {
        n.script = Some(ScriptComp {
            name: "player_third_person".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/player_third_person.rhai")
                .to_string(),
            enabled: true,
        });
    }

    // -------------------------------------------------------------------------
    // 14. Script-Driven Main Camera & Ambient Audio
    // -------------------------------------------------------------------------
    let camera_id = scene.create_node("Camera_Principal", None);
    if let Some(n) = scene.get_mut(camera_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.45, 2.25, 9.55));
        n.camera = Some(CameraComp {
            fov_y_deg: 52.0,
            near: 0.05,
            far: 200.0,
            is_main: true,
            occluder_culling: true,
            near_cull_distance: 1.15,
            sightline_cull_radius: 0.40,
            look_target: Some([0.0, 1.55, -7.5]),
        });
        n.script = Some(ScriptComp {
            name: "third_person_camera".to_string(),
            source: include_str!("../../../examples/ColinaDoSino/assets/scripts/third_person_camera.rhai")
                .to_string(),
            enabled: true,
        });
    }

    let amb_id = scene.create_node("Audio_Ambiente_Nave", Some(root));
    if let Some(n) = scene.get_mut(amb_id) {
        n.local_transform = Transform::from_position(Vec3::new(0.0, 2.0, 0.0));
        n.audio = Some(AudioComp {
            clip_name: "ambient_courtyard".to_string(),
            volume: 0.28,
            pitch: 0.72,
            looping: true,
            spatial_3d: false,
            min_distance: 2.0,
            max_distance: 50.0,
            playing: true,
        });
    }

    dedup_scene_textures(&mut scene);
    scene.propagate_transforms();
    scene.sync_prev_transforms();
    characters::update_all_character_meshes_with_dt(&mut scene, 0.016);

    console.info(
        "Acheron",
        "Cena 'USG Acheron — Deck de Engenharia' construída (Poly Haven CC0 + Khronos DamagedHelmet + Aegis RIG).",
    );

    DeadSpaceInfo {
        scene,
        aegis_id,
        camera_id,
        reactor_core_id,
    }
}
