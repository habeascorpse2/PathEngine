//! Spec-compliant binary glTF 2.0 (`.glb`) procedural exporter.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use bytemuck::cast_slice;
use engine_core::{DisneyMaterial, MeshData};
use serde_json::{json, Map, Value};

const GLB_MAGIC: &[u8; 4] = b"glTF";
const GLB_VERSION: u32 = 2;
const CHUNK_TYPE_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_TYPE_BIN: u32 = 0x004E_4942; // "BIN\0"

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;
const COMPONENT_TYPE_UNSIGNED_INT: u32 = 5125;
const COMPONENT_TYPE_FLOAT: u32 = 5126;

/// Writes a single [`MeshData`] and [`DisneyMaterial`] into a binary `.glb` 2.0 file at `path`.
pub fn write_procedural_glb(
    path: &Path,
    mesh: &MeshData,
    material: &DisneyMaterial,
) -> Result<(), String> {
    if mesh.vertices.is_empty() {
        return Err("Cannot write procedural GLB: mesh has no vertices".to_string());
    }
    if mesh.indices.is_empty() {
        return Err("Cannot write procedural GLB: mesh has no indices".to_string());
    }

    let vert_count = mesh.vertices.len();
    let index_count = mesh.indices.len();

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vert_count);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(vert_count);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(vert_count);

    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    for v in &mesh.vertices {
        positions.push(v.position);
        normals.push(v.normal);
        uvs.push(v.uv);

        for axis in 0..3 {
            pos_min[axis] = pos_min[axis].min(v.position[axis]);
            pos_max[axis] = pos_max[axis].max(v.position[axis]);
        }
    }

    let mut bin_data: Vec<u8> =
        Vec::with_capacity(vert_count * (12 + 12 + 8) + index_count * 4);

    let pos_offset = bin_data.len();
    bin_data.extend_from_slice(cast_slice(&positions));
    let pos_len = bin_data.len() - pos_offset;

    let norm_offset = bin_data.len();
    bin_data.extend_from_slice(cast_slice(&normals));
    let norm_len = bin_data.len() - norm_offset;

    let uv_offset = bin_data.len();
    bin_data.extend_from_slice(cast_slice(&uvs));
    let uv_len = bin_data.len() - uv_offset;

    let idx_offset = bin_data.len();
    bin_data.extend_from_slice(cast_slice(&mesh.indices));
    let idx_len = bin_data.len() - idx_offset;

    while !bin_data.len().is_multiple_of(4) {
        bin_data.push(0x00);
    }

    let mut extensions_used: Vec<&'static str> = Vec::new();
    let material_json = build_material_json(material, &mut extensions_used);

    let mut root = json!({
        "asset": {
            "version": "2.0",
            "generator": "PathGame gltf_loader"
        },
        "scene": 0,
        "scenes": [
            {
                "nodes": [0]
            }
        ],
        "nodes": [
            {
                "name": mesh.name,
                "mesh": 0
            }
        ],
        "meshes": [
            {
                "name": mesh.name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2
                        },
                        "indices": 3,
                        "material": 0
                    }
                ]
            }
        ],
        "materials": [material_json],
        "buffers": [
            {
                "byteLength": bin_data.len()
            }
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": pos_offset,
                "byteLength": pos_len,
                "target": TARGET_ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": norm_offset,
                "byteLength": norm_len,
                "target": TARGET_ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": uv_offset,
                "byteLength": uv_len,
                "target": TARGET_ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": idx_offset,
                "byteLength": idx_len,
                "target": TARGET_ELEMENT_ARRAY_BUFFER
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": COMPONENT_TYPE_FLOAT,
                "count": vert_count,
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max
            },
            {
                "bufferView": 1,
                "componentType": COMPONENT_TYPE_FLOAT,
                "count": vert_count,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": COMPONENT_TYPE_FLOAT,
                "count": vert_count,
                "type": "VEC2"
            },
            {
                "bufferView": 3,
                "componentType": COMPONENT_TYPE_UNSIGNED_INT,
                "count": index_count,
                "type": "SCALAR"
            }
        ]
    });

    if !extensions_used.is_empty() {
        if let Some(obj) = root.as_object_mut() {
            obj.insert("extensionsUsed".to_string(), json!(extensions_used));
        }
    }

    let mut json_bytes = serde_json::to_vec(&root)
        .map_err(|e| format!("Failed to serialize GLB JSON: {e}"))?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(0x20);
    }

    let total_length = 12 + 8 + json_bytes.len() + 8 + bin_data.len();
    let total_length_u32 = u32::try_from(total_length)
        .map_err(|_| "GLB payload exceeds 4 GiB limit".to_string())?;
    let json_len_u32 = u32::try_from(json_bytes.len())
        .map_err(|_| "GLB JSON chunk exceeds 4 GiB limit".to_string())?;
    let bin_len_u32 = u32::try_from(bin_data.len())
        .map_err(|_| "GLB BIN chunk exceeds 4 GiB limit".to_string())?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create parent directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    let mut file = File::create(path)
        .map_err(|e| format!("Failed to create GLB file '{}': {e}", path.display()))?;

    // 12-byte GLB header
    file.write_all(GLB_MAGIC)
        .and_then(|_| file.write_all(&GLB_VERSION.to_le_bytes()))
        .and_then(|_| file.write_all(&total_length_u32.to_le_bytes()))
        // JSON chunk
        .and_then(|_| file.write_all(&json_len_u32.to_le_bytes()))
        .and_then(|_| file.write_all(&CHUNK_TYPE_JSON.to_le_bytes()))
        .and_then(|_| file.write_all(&json_bytes))
        // BIN chunk
        .and_then(|_| file.write_all(&bin_len_u32.to_le_bytes()))
        .and_then(|_| file.write_all(&CHUNK_TYPE_BIN.to_le_bytes()))
        .and_then(|_| file.write_all(&bin_data))
        .map_err(|e| format!("Failed to write GLB file '{}': {e}", path.display()))?;

    Ok(())
}

fn build_material_json(
    material: &DisneyMaterial,
    extensions_used: &mut Vec<&'static str>,
) -> Value {
    let mut mat_obj = Map::new();
    mat_obj.insert("name".to_string(), json!(material.name));
    mat_obj.insert(
        "pbrMetallicRoughness".to_string(),
        json!({
            "baseColorFactor": [
                material.base_color[0],
                material.base_color[1],
                material.base_color[2],
                1.0
            ],
            "metallicFactor": material.metallic,
            "roughnessFactor": material.roughness
        }),
    );
    mat_obj.insert("emissiveFactor".to_string(), json!(material.emission));

    let mut exts = Map::new();

    if material.transmission > 0.0 {
        extensions_used.push("KHR_materials_transmission");
        exts.insert(
            "KHR_materials_transmission".to_string(),
            json!({ "transmissionFactor": material.transmission }),
        );
    }

    if (material.ior - 1.5).abs() > 1e-6 {
        extensions_used.push("KHR_materials_ior");
        exts.insert(
            "KHR_materials_ior".to_string(),
            json!({ "ior": material.ior }),
        );
    }

    if (material.specular - 0.5).abs() > 1e-6 || material.specular_tint > 0.0 {
        extensions_used.push("KHR_materials_specular");
        let tinted_c = 1.0 - material.specular_tint.clamp(0.0, 1.0);
        exts.insert(
            "KHR_materials_specular".to_string(),
            json!({
                "specularFactor": material.specular,
                "specularColorFactor": [1.0, tinted_c, tinted_c]
            }),
        );
    }

    if material.clearcoat > 0.0 {
        extensions_used.push("KHR_materials_clearcoat");
        exts.insert(
            "KHR_materials_clearcoat".to_string(),
            json!({
                "clearcoatFactor": material.clearcoat,
                "clearcoatRoughnessFactor": material.clearcoat_roughness
            }),
        );
    }

    if material.sheen > 0.0 {
        extensions_used.push("KHR_materials_sheen");
        let s = material.sheen.clamp(0.0, 1.0);
        let c_min = s * (1.0 - material.sheen_tint.clamp(0.0, 1.0));
        exts.insert(
            "KHR_materials_sheen".to_string(),
            json!({
                "sheenColorFactor": [s, c_min, c_min],
                "sheenRoughnessFactor": 0.5
            }),
        );
    }

    if material.emission_strength > 0.0 && material.emission != [0.0, 0.0, 0.0] {
        extensions_used.push("KHR_materials_emissive_strength");
        exts.insert(
            "KHR_materials_emissive_strength".to_string(),
            json!({ "emissiveStrength": material.emission_strength }),
        );
    }

    if !exts.is_empty() {
        mat_obj.insert("extensions".to_string(), Value::Object(exts));
    }

    Value::Object(mat_obj)
}
