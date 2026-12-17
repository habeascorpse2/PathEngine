//! Native FBX 3D asset importer (Binary FBX 7.1–7.7 with zlib arrays & ASCII FBX)
//! and procedural animated Binary FBX writer for roundtrip tests.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Cursor, Read, Write};
use std::path::Path;

use engine_core::{
    Aabb, AnimationClip, DisneyMaterial, EntityId, Interpolation, Joint, JointChannel,
    KeyframeTrack, MeshData, Skeleton, SkinWeights, TextureData, TextureId, Transform, Vertex,
};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use glam::{EulerRot, Mat4, Quat, Vec3};
use scene::{AnimatorComp, MeshRendererComp, SceneGraph};

const FBX_BINARY_MAGIC: &[u8; 23] = b"Kaydara FBX Binary  \x00\x1a\x00";
const FBX_TICKS_PER_SEC: f64 = 46_186_158_000.0;

#[derive(Debug, Clone)]
enum FbxProp {
    Bool(bool),
    I16(i16),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Str(String),
    Raw(Vec<u8>),
    BoolArr(Vec<bool>),
    I32Arr(Vec<i32>),
    I64Arr(Vec<i64>),
    F32Arr(Vec<f32>),
    F64Arr(Vec<f64>),
}

impl FbxProp {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::I16(v) => Some(*v as f64),
            Self::I32(v) => Some(*v as f64),
            Self::I64(v) => Some(*v as f64),
            Self::F32(v) => Some(*v as f64),
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_id_string(&self) -> Option<String> {
        match self {
            Self::I64(v) => Some(v.to_string()),
            Self::I32(v) => Some(v.to_string()),
            Self::Str(s) => Some(s.clone()),
            _ => None,
        }
    }

    fn as_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            Self::F64Arr(v) => Some(v.clone()),
            Self::F32Arr(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Self::I32Arr(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Self::I64Arr(v) => Some(v.iter().map(|&x| x as f64).collect()),
            _ => None,
        }
    }

    fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::I32Arr(v) => Some(v.clone()),
            Self::I64Arr(v) => Some(v.iter().map(|&x| x as i32).collect()),
            _ => None,
        }
    }

    fn as_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            Self::I64Arr(v) => Some(v.clone()),
            Self::I32Arr(v) => Some(v.iter().map(|&x| x as i64).collect()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
}

impl FbxNode {
    fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|c| c.name == name)
    }
}

// ============================================================================
// Binary & ASCII FBX Parser
// ============================================================================

fn parse_fbx_document(bytes: &[u8]) -> Result<Vec<FbxNode>, String> {
    if bytes.len() >= 27 && &bytes[..23] == FBX_BINARY_MAGIC {
        parse_binary_fbx(bytes)
    } else {
        let text = String::from_utf8_lossy(bytes);
        parse_ascii_fbx(&text)
    }
}

fn read_u8(cur: &mut Cursor<&[u8]>) -> Result<u8, String> {
    let mut b = [0u8; 1];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(b[0])
}
fn read_i16(cur: &mut Cursor<&[u8]>) -> Result<i16, String> {
    let mut b = [0u8; 2];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(i16::from_le_bytes(b))
}
fn read_u32(cur: &mut Cursor<&[u8]>) -> Result<u32, String> {
    let mut b = [0u8; 4];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32(cur: &mut Cursor<&[u8]>) -> Result<i32, String> {
    let mut b = [0u8; 4];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64(cur: &mut Cursor<&[u8]>) -> Result<u64, String> {
    let mut b = [0u8; 8];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64(cur: &mut Cursor<&[u8]>) -> Result<i64, String> {
    let mut b = [0u8; 8];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(i64::from_le_bytes(b))
}
fn read_f32(cur: &mut Cursor<&[u8]>) -> Result<f32, String> {
    let mut b = [0u8; 4];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64(cur: &mut Cursor<&[u8]>) -> Result<f64, String> {
    let mut b = [0u8; 8];
    cur.read_exact(&mut b).map_err(|e| format!("FBX EOF: {e}"))?;
    Ok(f64::from_le_bytes(b))
}

fn parse_binary_fbx(bytes: &[u8]) -> Result<Vec<FbxNode>, String> {
    let mut cur = Cursor::new(bytes);
    cur.set_position(23);
    let version = read_u32(&mut cur)?;
    let is_64 = version >= 7500;
    let total_len = bytes.len() as u64;

    let mut roots = Vec::new();
    while cur.position() < total_len {
        let Some(node) = read_binary_node(&mut cur, is_64, total_len)? else {
            break;
        };
        roots.push(node);
    }
    Ok(roots)
}

fn read_binary_node(
    cur: &mut Cursor<&[u8]>,
    is_64: bool,
    total_len: u64,
) -> Result<Option<FbxNode>, String> {
    let (end_offset, num_props, prop_len) = if is_64 {
        (read_u64(cur)?, read_u64(cur)?, read_u64(cur)?)
    } else {
        (
            read_u32(cur)? as u64,
            read_u32(cur)? as u64,
            read_u32(cur)? as u64,
        )
    };
    let name_len = read_u8(cur)? as usize;

    if end_offset == 0 && num_props == 0 && prop_len == 0 && name_len == 0 {
        return Ok(None);
    }
    if end_offset > total_len || end_offset < cur.position() {
        return Err(format!("Invalid FBX node end_offset={end_offset}"));
    }

    let mut name_buf = vec![0u8; name_len];
    cur.read_exact(&mut name_buf)
        .map_err(|e| format!("FBX node name EOF: {e}"))?;
    let name = String::from_utf8_lossy(&name_buf).to_string();

    let props_start = cur.position();
    let props_end = (props_start + prop_len).min(end_offset);
    let mut props = Vec::with_capacity(num_props.min(4096) as usize);
    for _ in 0..num_props {
        if cur.position() >= props_end {
            break;
        }
        props.push(read_binary_prop(cur)?);
    }
    cur.set_position(props_end);

    let mut children = Vec::new();
    while cur.position() < end_offset {
        let Some(child) = read_binary_node(cur, is_64, end_offset)? else {
            break;
        };
        children.push(child);
    }
    cur.set_position(end_offset);

    Ok(Some(FbxNode {
        name,
        props,
        children,
    }))
}

fn read_binary_array_bytes(
    cur: &mut Cursor<&[u8]>,
    elem_bytes: usize,
    count: usize,
) -> Result<Vec<u8>, String> {
    let encoding = read_u32(cur)?;
    let comp_len = read_u32(cur)? as usize;
    let mut compressed = vec![0u8; comp_len];
    cur.read_exact(&mut compressed)
        .map_err(|e| format!("FBX array payload EOF: {e}"))?;

    let expected = count.saturating_mul(elem_bytes);
    if encoding == 0 {
        if compressed.len() < expected {
            compressed.resize(expected, 0);
        }
        Ok(compressed)
    } else if encoding == 1 {
        let mut decoder = ZlibDecoder::new(compressed.as_slice());
        let mut out = Vec::with_capacity(expected);
        decoder
            .read_to_end(&mut out)
            .map_err(|e| format!("FBX zlib decode failed: {e}"))?;
        if out.len() < expected {
            out.resize(expected, 0);
        }
        Ok(out)
    } else {
        Err(format!("Unsupported FBX array encoding {encoding}"))
    }
}

fn read_binary_prop(cur: &mut Cursor<&[u8]>) -> Result<FbxProp, String> {
    let tag = read_u8(cur)?;
    match tag {
        b'Y' => Ok(FbxProp::I16(read_i16(cur)?)),
        b'C' => Ok(FbxProp::Bool((read_u8(cur)? & 1) != 0)),
        b'I' => Ok(FbxProp::I32(read_i32(cur)?)),
        b'F' => Ok(FbxProp::F32(read_f32(cur)?)),
        b'D' => Ok(FbxProp::F64(read_f64(cur)?)),
        b'L' => Ok(FbxProp::I64(read_i64(cur)?)),
        b'S' => {
            let len = read_u32(cur)? as usize;
            let mut buf = vec![0u8; len];
            cur.read_exact(&mut buf)
                .map_err(|e| format!("FBX string EOF: {e}"))?;
            Ok(FbxProp::Str(String::from_utf8_lossy(&buf).to_string()))
        }
        b'R' => {
            let len = read_u32(cur)? as usize;
            let mut buf = vec![0u8; len];
            cur.read_exact(&mut buf)
                .map_err(|e| format!("FBX raw EOF: {e}"))?;
            Ok(FbxProp::Raw(buf))
        }
        b'b' | b'c' => {
            let count = read_u32(cur)? as usize;
            let raw = read_binary_array_bytes(cur, 1, count)?;
            Ok(FbxProp::BoolArr(
                raw.into_iter().take(count).map(|b| b != 0).collect(),
            ))
        }
        b'i' => {
            let count = read_u32(cur)? as usize;
            let raw = read_binary_array_bytes(cur, 4, count)?;
            let arr = raw
                .as_chunks::<4>()
                .0
                .iter()
                .take(count)
                .map(|c| i32::from_le_bytes(*c))
                .collect();
            Ok(FbxProp::I32Arr(arr))
        }
        b'l' => {
            let count = read_u32(cur)? as usize;
            let raw = read_binary_array_bytes(cur, 8, count)?;
            let arr = raw
                .as_chunks::<8>()
                .0
                .iter()
                .take(count)
                .map(|c| i64::from_le_bytes(*c))
                .collect();
            Ok(FbxProp::I64Arr(arr))
        }
        b'f' => {
            let count = read_u32(cur)? as usize;
            let raw = read_binary_array_bytes(cur, 4, count)?;
            let arr = raw
                .as_chunks::<4>()
                .0
                .iter()
                .take(count)
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok(FbxProp::F32Arr(arr))
        }
        b'd' => {
            let count = read_u32(cur)? as usize;
            let raw = read_binary_array_bytes(cur, 8, count)?;
            let arr = raw
                .as_chunks::<8>()
                .0
                .iter()
                .take(count)
                .map(|c| f64::from_le_bytes(*c))
                .collect();
            Ok(FbxProp::F64Arr(arr))
        }
        other => Err(format!("Unsupported FBX property type tag 0x{other:02x}")),
    }
}

#[derive(Debug, Clone, PartialEq)]
enum AsciiTok {
    Ident(String),
    Str(String),
    Num(f64, Option<i64>),
    Colon,
    Comma,
    LBrace,
    RBrace,
    Star,
}

fn tokenize_ascii_fbx(src: &str) -> Vec<AsciiTok> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b';' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b':' => {
                toks.push(AsciiTok::Colon);
                i += 1;
            }
            b',' => {
                toks.push(AsciiTok::Comma);
                i += 1;
            }
            b'{' => {
                toks.push(AsciiTok::LBrace);
                i += 1;
            }
            b'}' => {
                toks.push(AsciiTok::RBrace);
                i += 1;
            }
            b'*' => {
                toks.push(AsciiTok::Star);
                i += 1;
            }
            b'"' => {
                i += 1;
                let start = i;
                while i < n && bytes[i] != b'"' {
                    i += 1;
                }
                let s = String::from_utf8_lossy(&bytes[start..i]).to_string();
                if i < n {
                    i += 1;
                }
                toks.push(AsciiTok::Str(s));
            }
            _ if b.is_ascii_digit() || b == b'-' || b == b'+' || b == b'.' => {
                let start = i;
                i += 1;
                while i < n
                    && (bytes[i].is_ascii_digit()
                        || bytes[i] == b'.'
                        || bytes[i] == b'e'
                        || bytes[i] == b'E'
                        || bytes[i] == b'+'
                        || bytes[i] == b'-')
                {
                    i += 1;
                }
                let slice = &src[start..i];
                let iv = slice.parse::<i64>().ok();
                let fv = slice.parse::<f64>().unwrap_or(0.0);
                toks.push(AsciiTok::Num(fv, iv));
            }
            _ => {
                let start = i;
                while i < n
                    && !bytes[i].is_ascii_whitespace()
                    && !matches!(
                        bytes[i],
                        b':' | b',' | b'{' | b'}' | b'"' | b'*' | b';'
                    )
                {
                    i += 1;
                }
                toks.push(AsciiTok::Ident(src[start..i].to_string()));
            }
        }
    }
    toks
}

fn parse_ascii_fbx(src: &str) -> Result<Vec<FbxNode>, String> {
    let toks = tokenize_ascii_fbx(src);
    if toks.is_empty() {
        return Err("Empty FBX document".to_string());
    }
    let mut pos = 0;
    let nodes = parse_ascii_block(&toks, &mut pos, false)?;
    if nodes.is_empty() {
        return Err("No valid FBX nodes found in file".to_string());
    }
    Ok(nodes)
}

fn parse_ascii_block(
    toks: &[AsciiTok],
    pos: &mut usize,
    stop_on_rbrace: bool,
) -> Result<Vec<FbxNode>, String> {
    let mut out = Vec::new();
    while *pos < toks.len() {
        if stop_on_rbrace && toks[*pos] == AsciiTok::RBrace {
            *pos += 1;
            break;
        }
        let name = match &toks[*pos] {
            AsciiTok::Ident(s) => {
                *pos += 1;
                s.clone()
            }
            AsciiTok::RBrace => {
                *pos += 1;
                break;
            }
            _ => {
                *pos += 1;
                continue;
            }
        };
        if toks.get(*pos) != Some(&AsciiTok::Colon) {
            continue;
        }
        *pos += 1; // skip ':'

        let mut props = Vec::new();
        let mut children = Vec::new();

        // Check for `*N { a: ... }` numeric array shorthand
        if toks.get(*pos) == Some(&AsciiTok::Star) {
            *pos += 1;
            if matches!(toks.get(*pos), Some(AsciiTok::Num(_, _))) {
                *pos += 1;
            }
            if toks.get(*pos) == Some(&AsciiTok::LBrace) {
                *pos += 1;
                if matches!(toks.get(*pos), Some(AsciiTok::Ident(s)) if s == "a") {
                    *pos += 1;
                    if toks.get(*pos) == Some(&AsciiTok::Colon) {
                        *pos += 1;
                    }
                }
                let mut fvals = Vec::new();
                let mut ivals = Vec::new();
                let mut all_ints = true;
                while *pos < toks.len() && toks[*pos] != AsciiTok::RBrace {
                    match &toks[*pos] {
                        AsciiTok::Num(f, iv) => {
                            fvals.push(*f);
                            if let Some(i) = iv {
                                ivals.push(*i);
                            } else {
                                all_ints = false;
                            }
                        }
                        AsciiTok::Comma => {}
                        _ => {}
                    }
                    *pos += 1;
                }
                if toks.get(*pos) == Some(&AsciiTok::RBrace) {
                    *pos += 1;
                }
                if all_ints && !ivals.is_empty() {
                    props.push(FbxProp::I64Arr(ivals));
                } else {
                    props.push(FbxProp::F64Arr(fvals));
                }
                out.push(FbxNode {
                    name,
                    props,
                    children,
                });
                continue;
            }
        }

        // Read inline properties until '{' or next 'Ident:' or '}'
        while *pos < toks.len() {
            match &toks[*pos] {
                AsciiTok::Comma => *pos += 1,
                AsciiTok::LBrace => {
                    *pos += 1;
                    children = parse_ascii_block(toks, pos, true)?;
                    break;
                }
                AsciiTok::RBrace => break,
                AsciiTok::Ident(_) if toks.get(*pos + 1) == Some(&AsciiTok::Colon) => break,
                AsciiTok::Str(s) => {
                    props.push(FbxProp::Str(s.clone()));
                    *pos += 1;
                }
                AsciiTok::Num(f, iv) => {
                    if let Some(i) = iv {
                        props.push(FbxProp::I64(*i));
                    } else {
                        props.push(FbxProp::F64(*f));
                    }
                    *pos += 1;
                }
                AsciiTok::Ident(s) => {
                    props.push(FbxProp::Str(s.clone()));
                    *pos += 1;
                }
                _ => break,
            }
        }

        out.push(FbxNode {
            name,
            props,
            children,
        });
    }
    Ok(out)
}

// ============================================================================
// Scene / Mesh / Skeleton / Animation Extraction
// ============================================================================

fn clean_fbx_obj_name(raw: &str) -> String {
    let head = raw.split('\x00').next().unwrap_or(raw);
    head.rsplit("::").next().unwrap_or(head).trim().to_string()
}

fn read_prop70_vec3(node: &FbxNode, key: &str) -> Option<Vec3> {
    let p70 = node.child("Properties70").or_else(|| node.child("Properties60"))?;
    for p in &p70.children {
        if p.name != "P" {
            continue;
        }
        let pname = p.props.first().and_then(|x| x.as_str()).unwrap_or("");
        if pname == key {
            let n = p.props.len();
            if n >= 7 {
                let x = p.props[n - 3].as_f64()? as f32;
                let y = p.props[n - 2].as_f64()? as f32;
                let z = p.props[n - 1].as_f64()? as f32;
                return Some(Vec3::new(x, y, z));
            }
        }
    }
    None
}

fn read_prop70_f32(node: &FbxNode, key: &str) -> Option<f32> {
    let p70 = node.child("Properties70").or_else(|| node.child("Properties60"))?;
    for p in &p70.children {
        if p.name != "P" {
            continue;
        }
        let pname = p.props.first().and_then(|x| x.as_str()).unwrap_or("");
        if pname == key {
            if let Some(last) = p.props.last().and_then(|x| x.as_f64()) {
                return Some(last as f32);
            }
        }
    }
    None
}

fn fbx_euler_deg_to_quat(deg: Vec3) -> Quat {
    let r = Vec3::new(deg.x.to_radians(), deg.y.to_radians(), deg.z.to_radians());
    // FBX intrinsic XYZ rotation corresponds to extrinsic ZYX: Rz * Ry * Rx
    Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x).normalize()
}

fn fbx_node_transform(node: &FbxNode, unit_scale: f32) -> Transform {
    let pos = read_prop70_vec3(node, "Lcl Translation").unwrap_or(Vec3::ZERO) * unit_scale;
    let pre = read_prop70_vec3(node, "PreRotation")
        .map(fbx_euler_deg_to_quat)
        .unwrap_or(Quat::IDENTITY);
    let lcl = read_prop70_vec3(node, "Lcl Rotation")
        .map(fbx_euler_deg_to_quat)
        .unwrap_or(Quat::IDENTITY);
    let rot = (pre * lcl).normalize();
    let scale = read_prop70_vec3(node, "Lcl Scaling").unwrap_or(Vec3::ONE);
    Transform::from_trs(pos, rot, scale)
}

fn fbx_matrix_from_prop(arr: &[f64], unit_scale: f32) -> Option<Mat4> {
    if arr.len() < 16 {
        return None;
    }
    let mut cols = [0.0_f32; 16];
    for i in 0..16 {
        cols[i] = arr[i] as f32;
    }
    // Scale translation column (indices 12, 13, 14 in FBX column-major layout)
    cols[12] *= unit_scale;
    cols[13] *= unit_scale;
    cols[14] *= unit_scale;
    Some(Mat4::from_cols_array(&cols))
}

#[derive(Debug, Clone)]
struct FbxModelData {
    name: String,
    subclass: String,
    local_transform: Transform,
    pre_rot: Quat,
}

#[derive(Debug, Clone)]
struct FbxRawMeshData {
    name: String,
    control_points: Vec<Vec3>,
    tri_control_indices: Vec<usize>,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

#[derive(Debug, Clone)]
struct FbxClusterData {
    indexes: Vec<usize>,
    weights: Vec<f32>,
    transform_mesh: Option<Mat4>,
    transform_link_bone: Option<Mat4>,
}

#[derive(Debug, Clone)]
struct FbxCurveData {
    times: Vec<f32>,
    values: Vec<f32>,
}

impl FbxCurveData {
    fn sample(&self, t: f32) -> f32 {
        if self.times.is_empty() || self.values.is_empty() {
            return 0.0;
        }
        if t <= self.times[0] || self.times.len() == 1 {
            return self.values[0];
        }
        let last = self.times.len() - 1;
        if t >= self.times[last] {
            return *self.values.last().unwrap_or(&0.0);
        }
        let idx = self.times.partition_point(|&kt| kt <= t).saturating_sub(1);
        let t0 = self.times[idx];
        let t1 = self.times[idx + 1];
        let v0 = self.values[idx];
        let v1 = self.values.get(idx + 1).copied().unwrap_or(v0);
        let span = (t1 - t0).max(1e-6);
        let alpha = ((t - t0) / span).clamp(0.0, 1.0);
        v0 + (v1 - v0) * alpha
    }
}

#[derive(Debug, Clone, Default)]
struct FbxCurveNodeData {
    name: String,
    default_xyz: Vec3,
}

#[derive(Debug, Clone)]
struct FbxMaterialRaw {
    mat: DisneyMaterial,
}

#[derive(Debug, Clone)]
struct FbxTextureRaw {
    path: String,
}

fn read_fbx_vec_array(node: &FbxNode) -> Vec<f64> {
    if let Some(arr) = node.props.first().and_then(|p| p.as_f64_vec()) {
        return arr;
    }
    node.props.iter().filter_map(|p| p.as_f64()).collect()
}

fn read_fbx_int_array(node: &FbxNode) -> Vec<i32> {
    if let Some(arr) = node.props.first().and_then(|p| p.as_i32_vec()) {
        return arr;
    }
    node.props
        .iter()
        .filter_map(|p| p.as_f64().map(|x| x as i32))
        .collect()
}

fn read_fbx_i64_array(node: &FbxNode) -> Vec<i64> {
    if let Some(arr) = node.props.first().and_then(|p| p.as_i64_vec()) {
        return arr;
    }
    node.props
        .iter()
        .filter_map(|p| p.as_f64().map(|x| x as i64))
        .collect()
}

fn extract_layer_vec<const N: usize>(
    geom: &FbxNode,
    layer_name: &str,
    data_key: &str,
    index_key: &str,
    ctrl_indices: &[usize],
    poly_vert_count: usize,
    flip_y: bool,
) -> Option<Vec<[f32; N]>> {
    let layer = geom.child(layer_name)?;
    let mapping = layer
        .child("MappingInformationType")
        .and_then(|n| n.props.first())
        .and_then(|p| p.as_str())
        .unwrap_or("ByPolygonVertex");
    let reference = layer
        .child("ReferenceInformationType")
        .and_then(|n| n.props.first())
        .and_then(|p| p.as_str())
        .unwrap_or("Direct");

    let raw = layer.child(data_key).map(read_fbx_vec_array)?;
    if raw.len() < N {
        return None;
    }
    let idx_arr = layer.child(index_key).map(read_fbx_int_array);

    let read_tuple = |elem_idx: usize| -> [f32; N] {
        let base = elem_idx * N;
        let mut out = [0.0_f32; N];
        for (k, slot) in out.iter_mut().enumerate().take(N) {
            let mut v = raw.get(base + k).copied().unwrap_or(0.0) as f32;
            if flip_y && N >= 2 && k == 1 {
                v = 1.0 - v;
            }
            *slot = v;
        }
        out
    };

    let mut result = Vec::with_capacity(poly_vert_count);
    for pv_idx in 0..poly_vert_count {
        let lookup_idx = match mapping {
            "ByVertice" | "ByControlPoint" => ctrl_indices.get(pv_idx).copied().unwrap_or(0),
            "AllSame" => 0,
            _ => pv_idx,
        };
        let actual_idx = if reference == "IndexToDirect" {
            idx_arr
                .as_ref()
                .and_then(|a| a.get(lookup_idx))
                .copied()
                .unwrap_or(0)
                .max(0) as usize
        } else {
            lookup_idx
        };
        result.push(read_tuple(actual_idx));
    }
    Some(result)
}

fn build_raw_mesh(geom: &FbxNode, unit_scale: f32) -> Option<FbxRawMeshData> {
    let raw_name = geom
        .props
        .get(1)
        .and_then(|p| p.as_str())
        .map(clean_fbx_obj_name)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "FBXMesh".to_string());

    let raw_verts = geom.child("Vertices").map(read_fbx_vec_array)?;
    let poly_indices = geom.child("PolygonVertexIndex").map(read_fbx_int_array)?;
    if raw_verts.len() < 9 || poly_indices.is_empty() {
        return None;
    }

    let control_points: Vec<Vec3> = raw_verts
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) * unit_scale)
        .collect();

    // Expand polygons into triangulated polygon-vertex indices (tracking original polygon-vertex offset)
    let mut tri_pv_indices: Vec<usize> = Vec::new();
    let mut poly_verts: Vec<usize> = Vec::new();
    let mut pv_to_ctrl: Vec<usize> = Vec::new();
    let mut current_poly: Vec<(usize, usize)> = Vec::new();

    for (pv_idx, &raw_i) in poly_indices.iter().enumerate() {
        let is_end = raw_i < 0;
        let ctrl_i = if is_end { (!raw_i) as usize } else { raw_i as usize };
        if ctrl_i >= control_points.len() {
            current_poly.clear();
            continue;
        }
        let local_pv = pv_to_ctrl.len();
        pv_to_ctrl.push(ctrl_i);
        poly_verts.push(pv_idx);
        current_poly.push((local_pv, ctrl_i));

        if is_end {
            if current_poly.len() >= 3 {
                for k in 1..(current_poly.len() - 1) {
                    tri_pv_indices.push(current_poly[0].0);
                    tri_pv_indices.push(current_poly[k].0);
                    tri_pv_indices.push(current_poly[k + 1].0);
                }
            }
            current_poly.clear();
        }
    }

    if tri_pv_indices.len() < 3 {
        return None;
    }

    let pv_total = pv_to_ctrl.len();
    let opt_normals = extract_layer_vec::<3>(
        geom,
        "LayerElementNormal",
        "Normals",
        "NormalsIndex",
        &pv_to_ctrl,
        pv_total,
        false,
    );
    let opt_uvs = extract_layer_vec::<2>(
        geom,
        "LayerElementUV",
        "UV",
        "UVIndex",
        &pv_to_ctrl,
        pv_total,
        true,
    );

    let mut vertices = Vec::with_capacity(tri_pv_indices.len());
    let mut tri_control_indices = Vec::with_capacity(tri_pv_indices.len());
    let mut indices = Vec::with_capacity(tri_pv_indices.len());

    for (out_v, &pv) in tri_pv_indices.iter().enumerate() {
        let ctrl = pv_to_ctrl[pv];
        let pos = control_points[ctrl].to_array();
        let normal = opt_normals
            .as_ref()
            .and_then(|ns| ns.get(pv).copied())
            .map(|n| Vec3::from_array(n).normalize_or(Vec3::Y).to_array())
            .unwrap_or([0.0, 1.0, 0.0]);
        let uv = opt_uvs
            .as_ref()
            .and_then(|us| us.get(pv).copied())
            .unwrap_or([0.0, 0.0]);

        vertices.push(Vertex {
            position: pos,
            normal,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv,
        });
        tri_control_indices.push(ctrl);
        indices.push(out_v as u32);
    }

    if opt_normals.is_none() {
        compute_triangle_normals(&mut vertices, &indices);
    }

    Some(FbxRawMeshData {
        name: raw_name,
        control_points,
        tri_control_indices,
        vertices,
        indices,
    })
}

fn compute_triangle_normals(vertices: &mut [Vertex], indices: &[u32]) {
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let pa = Vec3::from_array(vertices[a].position);
        let pb = Vec3::from_array(vertices[b].position);
        let pc = Vec3::from_array(vertices[c].position);
        let n = (pb - pa).cross(pc - pa).normalize_or(Vec3::Y).to_array();
        vertices[a].normal = n;
        vertices[b].normal = n;
        vertices[c].normal = n;
    }
}

fn load_texture_from_path(base_dir: &Path, raw_path: &str, scene: &mut SceneGraph) -> Option<TextureId> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = Path::new(trimmed);
    let candidate = if p.is_absolute() && p.exists() {
        p.to_path_buf()
    } else {
        let rel = base_dir.join(trimmed);
        if rel.exists() {
            rel
        } else {
            let fname = p.file_name()?;
            let local = base_dir.join(fname);
            if local.exists() {
                local
            } else {
                return None;
            }
        }
    };
    let img = image::open(&candidate).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let name = candidate
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("FBX_Texture")
        .to_string();
    Some(scene.add_texture(TextureData {
        name,
        width: w,
        height: h,
        rgba8: rgba.into_raw(),
        srgb: true,
    }))
}

/// Imports an Autodesk FBX file (Binary 7.1–7.7 or ASCII) with meshes, hierarchy, Disney PBR
/// materials, skeletons, skin weights, and skeletal/node animation clips into `scene`, returning
/// the imported root [`EntityId`].
pub fn import_fbx_into_scene(path: &Path, scene: &mut SceneGraph) -> Result<EntityId, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Falha ao abrir FBX '{}': {e}", path.display()))?;
    let doc = parse_fbx_document(&bytes)?;

    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let root_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("FBX_Modelo")
        .to_string();

    // 1. UnitScaleFactor (default FBX unit is centimeters = 1.0 -> 0.01m; 100.0 -> 1.0m)
    let unit_scale = doc
        .iter()
        .find(|n| n.name == "GlobalSettings")
        .and_then(|gs| read_prop70_f32(gs, "UnitScaleFactor"))
        .map(|u| if u > 0.0 { u * 0.01 } else { 0.01 })
        .unwrap_or(0.01);

    let objects = doc
        .iter()
        .find(|n| n.name == "Objects")
        .ok_or_else(|| "FBX inválido: bloco 'Objects' não encontrado.".to_string())?;

    let mut models: HashMap<String, FbxModelData> = HashMap::new();
    let mut geometries: HashMap<String, FbxRawMeshData> = HashMap::new();
    let mut materials: HashMap<String, FbxMaterialRaw> = HashMap::new();
    let mut textures: HashMap<String, FbxTextureRaw> = HashMap::new();
    let mut skin_ids: HashSet<String> = HashSet::new();
    let mut clusters: HashMap<String, FbxClusterData> = HashMap::new();
    let mut anim_stacks: BTreeMap<String, String> = BTreeMap::new();
    let mut anim_layers: HashSet<String> = HashSet::new();
    let mut curve_nodes: HashMap<String, FbxCurveNodeData> = HashMap::new();
    let mut curves: HashMap<String, FbxCurveData> = HashMap::new();

    for obj in &objects.children {
        let Some(id) = obj.props.first().and_then(|p| p.as_id_string()) else {
            continue;
        };
        let obj_name = obj
            .props
            .get(1)
            .and_then(|p| p.as_str())
            .map(clean_fbx_obj_name)
            .unwrap_or_default();
        let subclass = obj
            .props
            .get(2)
            .and_then(|p| p.as_str())
            .unwrap_or("")
            .to_string();

        match obj.name.as_str() {
            "Model" => {
                let pre_rot = read_prop70_vec3(obj, "PreRotation")
                    .map(fbx_euler_deg_to_quat)
                    .unwrap_or(Quat::IDENTITY);
                models.insert(
                    id.clone(),
                    FbxModelData {
                        name: if obj_name.is_empty() {
                            "Node".to_string()
                        } else {
                            obj_name
                        },
                        subclass,
                        local_transform: fbx_node_transform(obj, unit_scale),
                        pre_rot,
                    },
                );
            }
            "Geometry" => {
                if let Some(raw_mesh) = build_raw_mesh(obj, unit_scale) {
                    geometries.insert(id, raw_mesh);
                }
            }
            "Material" => {
                let mut mat = DisneyMaterial {
                    name: if obj_name.is_empty() {
                        "FBX_Material".to_string()
                    } else {
                        obj_name
                    },
                    ..Default::default()
                };
                if let Some(c) = read_prop70_vec3(obj, "DiffuseColor") {
                    mat.base_color = c.to_array();
                }
                if let Some(r) = read_prop70_f32(obj, "Roughness") {
                    mat.roughness = r.clamp(0.02, 1.0);
                } else if let Some(sh) = read_prop70_f32(obj, "ShininessExponent") {
                    mat.roughness = (1.0 - (sh / 100.0).clamp(0.0, 0.96)).max(0.04);
                }
                if let Some(m) = read_prop70_f32(obj, "Metallic").or_else(|| read_prop70_f32(obj, "ReflectionFactor")) {
                    mat.metallic = m.clamp(0.0, 1.0);
                }
                if let Some(opacity) = read_prop70_f32(obj, "Opacity") {
                    if opacity < 0.99 {
                        mat.transmission = (1.0 - opacity).clamp(0.0, 1.0);
                    }
                } else if let Some(tf) = read_prop70_f32(obj, "TransparencyFactor") {
                    if tf > 0.01 {
                        mat.transmission = tf.clamp(0.0, 1.0);
                    }
                }
                if let Some(em) = read_prop70_vec3(obj, "EmissiveColor") {
                    mat.emission = em.to_array();
                }
                if let Some(es) = read_prop70_f32(obj, "EmissiveFactor") {
                    mat.emission_strength = es.max(0.0);
                }
                materials.insert(id, FbxMaterialRaw { mat });
            }
            "Texture" => {
                let raw_path = obj
                    .child("RelativeFilename")
                    .or_else(|| obj.child("FileName"))
                    .and_then(|n| n.props.first())
                    .and_then(|p| p.as_str())
                    .unwrap_or("")
                    .to_string();
                textures.insert(id, FbxTextureRaw { path: raw_path });
            }
            "Deformer" => {
                if subclass == "Skin" {
                    skin_ids.insert(id);
                } else if subclass == "Cluster" {
                    let indexes = obj
                        .child("Indexes")
                        .map(read_fbx_int_array)
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|&i| i >= 0)
                        .map(|i| i as usize)
                        .collect();
                    let weights = obj
                        .child("Weights")
                        .map(read_fbx_vec_array)
                        .unwrap_or_default()
                        .into_iter()
                        .map(|w| w as f32)
                        .collect();
                    let transform_mesh = obj
                        .child("Transform")
                        .map(read_fbx_vec_array)
                        .and_then(|a| fbx_matrix_from_prop(&a, unit_scale));
                    let transform_link_bone = obj
                        .child("TransformLink")
                        .map(read_fbx_vec_array)
                        .and_then(|a| fbx_matrix_from_prop(&a, unit_scale));
                    clusters.insert(
                        id,
                        FbxClusterData {
                            indexes,
                            weights,
                            transform_mesh,
                            transform_link_bone,
                        },
                    );
                }
            }
            "AnimationStack" => {
                let label = if obj_name.is_empty() {
                    format!("Take_{id}")
                } else {
                    obj_name
                };
                anim_stacks.insert(id, label);
            }
            "AnimationLayer" => {
                anim_layers.insert(id);
            }
            "AnimationCurveNode" => {
                let default_xyz = Vec3::new(
                    read_prop70_f32(obj, "d|X").unwrap_or(0.0),
                    read_prop70_f32(obj, "d|Y").unwrap_or(0.0),
                    read_prop70_f32(obj, "d|Z").unwrap_or(0.0),
                );
                curve_nodes.insert(
                    id,
                    FbxCurveNodeData {
                        name: obj_name,
                        default_xyz,
                    },
                );
            }
            "AnimationCurve" => {
                let kt = obj.child("KeyTime").map(read_fbx_i64_array).unwrap_or_default();
                let kv = obj
                    .child("KeyValueFloat")
                    .map(read_fbx_vec_array)
                    .unwrap_or_default();
                let times: Vec<f32> = kt
                    .into_iter()
                    .map(|t| (t as f64 / FBX_TICKS_PER_SEC) as f32)
                    .collect();
                let values: Vec<f32> = kv.into_iter().map(|v| v as f32).collect();
                curves.insert(id, FbxCurveData { times, values });
            }
            _ => {}
        }
    }

    // 2. Parse Connections ("OO" & "OP")
    let mut oo_children_of_parent: HashMap<String, Vec<String>> = HashMap::new();
    let mut oo_parents_of_child: HashMap<String, Vec<String>> = HashMap::new();
    let mut op_edges: Vec<(String, String, String)> = Vec::new(); // (src, dst, prop_name)

    if let Some(conns) = doc.iter().find(|n| n.name == "Connections") {
        for c in &conns.children {
            if c.name != "C" {
                continue;
            }
            let kind = c.props.first().and_then(|p| p.as_str()).unwrap_or("");
            let Some(src) = c.props.get(1).and_then(|p| p.as_id_string()) else {
                continue;
            };
            let Some(dst) = c.props.get(2).and_then(|p| p.as_id_string()) else {
                continue;
            };
            oo_children_of_parent.entry(dst.clone()).or_default().push(src.clone());
            oo_parents_of_child.entry(src.clone()).or_default().push(dst.clone());
            if kind == "OP" {
                let prop = c
                    .props
                    .get(3)
                    .and_then(|p| p.as_str())
                    .unwrap_or("")
                    .to_string();
                op_edges.push((src, dst, prop));
            }
        }
    }

    // 3. Register Materials (+ textures) in SceneGraph
    let default_mat_id = scene.add_material(DisneyMaterial {
        name: format!("{root_stem}_Mat"),
        ..Default::default()
    });
    let mut tex_cache: HashMap<String, TextureId> = HashMap::new();
    let mut mat_map: HashMap<String, engine_core::MaterialId> = HashMap::new();
    for (mat_id_str, mut raw_mat) in materials {
        if let Some(children) = oo_children_of_parent.get(&mat_id_str) {
            for cid in children {
                if let Some(tex) = textures.get(cid) {
                    let tid = if let Some(&existing) = tex_cache.get(&tex.path) {
                        Some(existing)
                    } else if let Some(loaded) = load_texture_from_path(base_dir, &tex.path, scene) {
                        tex_cache.insert(tex.path.clone(), loaded);
                        Some(loaded)
                    } else {
                        None
                    };
                    if let Some(tid) = tid {
                        raw_mat.mat.base_color_tex = Some(tid);
                        break;
                    }
                }
            }
        }
        let sid = scene.add_material(raw_mat.mat);
        mat_map.insert(mat_id_str, sid);
    }

    // 4. Identify Hierarchy (LimbNodes & Mesh Models) + Build Skeleton if skeletal joints exist
    let mut model_children: HashMap<String, Vec<String>> = HashMap::new();
    let mut model_parent: HashMap<String, String> = HashMap::new();
    let mut root_models: Vec<String> = Vec::new();
    let mut limb_ids: Vec<String> = Vec::new();

    let mut sorted_model_ids: Vec<String> = models.keys().cloned().collect();
    sorted_model_ids.sort();

    for mid in &sorted_model_ids {
        let mut found_parent = None;
        if let Some(parents) = oo_parents_of_child.get(mid) {
            for pid in parents {
                if models.contains_key(pid) {
                    found_parent = Some(pid.clone());
                    break;
                }
            }
        }
        if let Some(pid) = found_parent {
            model_parent.insert(mid.clone(), pid.clone());
            model_children.entry(pid).or_default().push(mid.clone());
        } else {
            root_models.push(mid.clone());
        }
        if models[mid].subclass == "LimbNode" {
            limb_ids.push(mid.clone());
        }
    }

    // Include any Model linked to a Cluster even if subclass wasn't "LimbNode"
    let mut cluster_to_bone_id: HashMap<String, String> = HashMap::new();
    for cid in clusters.keys() {
        if let Some(children) = oo_children_of_parent.get(cid) {
            for ch in children {
                if models.contains_key(ch) {
                    cluster_to_bone_id.insert(cid.clone(), ch.clone());
                    if !limb_ids.contains(ch) {
                        limb_ids.push(ch.clone());
                    }
                    break;
                }
            }
        }
    }

    // Topological sort for Skeleton joints so parent index < child index whenever possible
    let limb_set: HashSet<String> = limb_ids.iter().cloned().collect();
    let mut ordered_limbs: Vec<String> = Vec::new();
    let mut visited_limbs: HashSet<String> = HashSet::new();
    fn visit_limb(
        id: &str,
        limb_set: &HashSet<String>,
        model_parent: &HashMap<String, String>,
        visited: &mut HashSet<String>,
        out: &mut Vec<String>,
    ) {
        if !visited.insert(id.to_string()) {
            return;
        }
        if let Some(p) = model_parent.get(id) {
            if limb_set.contains(p) {
                visit_limb(p, limb_set, model_parent, visited, out);
            }
        }
        out.push(id.to_string());
    }
    for lid in &limb_ids {
        visit_limb(lid, &limb_set, &model_parent, &mut visited_limbs, &mut ordered_limbs);
    }

    let mut bone_id_to_joint_idx: HashMap<String, usize> = HashMap::new();
    for (idx, lid) in ordered_limbs.iter().enumerate() {
        bone_id_to_joint_idx.insert(lid.clone(), idx);
    }

    let mut joint_rest_poses = Vec::with_capacity(ordered_limbs.len());
    for lid in &ordered_limbs {
        joint_rest_poses.push(models[lid].local_transform);
    }

    let mut rest_world_mats = vec![Mat4::IDENTITY; ordered_limbs.len()];
    for (idx, lid) in ordered_limbs.iter().enumerate() {
        let local_m = joint_rest_poses[idx].to_matrix();
        let parent_idx = model_parent
            .get(lid)
            .and_then(|p| bone_id_to_joint_idx.get(p).copied());
        rest_world_mats[idx] = match parent_idx {
            Some(pi) if pi < idx => rest_world_mats[pi] * local_m,
            _ => local_m,
        };
    }

    // Build optional cluster inverse_bind overrides
    let mut joint_ibm_override: Vec<Option<Mat4>> = vec![None; ordered_limbs.len()];
    for (cid, cl) in &clusters {
        if let Some(bone_id) = cluster_to_bone_id.get(cid) {
            if let Some(&j_idx) = bone_id_to_joint_idx.get(bone_id) {
                if let Some(m_bone) = cl.transform_link_bone {
                    let m_mesh = cl.transform_mesh.unwrap_or(Mat4::IDENTITY);
                    joint_ibm_override[j_idx] = Some(m_bone.inverse() * m_mesh);
                }
            }
        }
    }

    let mut skeleton_id_opt = None;
    let mut clip_ids: Vec<engine_core::ClipId> = Vec::new();

    if !ordered_limbs.is_empty() {
        let mut joints = Vec::with_capacity(ordered_limbs.len());
        for (idx, lid) in ordered_limbs.iter().enumerate() {
            let parent = model_parent
                .get(lid)
                .and_then(|p| bone_id_to_joint_idx.get(p).copied());
            let ibm = joint_ibm_override[idx].unwrap_or_else(|| rest_world_mats[idx].inverse());
            joints.push(Joint {
                name: models[lid].name.clone(),
                parent,
                inverse_bind_matrix: ibm,
                rest_local: joint_rest_poses[idx],
            });
        }
        let skel_id = scene.add_skeleton(Skeleton {
            name: format!("{root_stem}_Skeleton"),
            joints,
        });
        skeleton_id_opt = Some(skel_id);

        // Extract AnimationClips from AnimationStack -> AnimationLayer -> AnimationCurveNode -> AnimationCurve
        for (stack_id, stack_name) in &anim_stacks {
            let mut layer_ids: Vec<String> = Vec::new();
            if let Some(ch) = oo_children_of_parent.get(stack_id) {
                for id in ch {
                    if anim_layers.contains(id) {
                        layer_ids.push(id.clone());
                    }
                }
            }
            if layer_ids.is_empty() {
                layer_ids.extend(anim_layers.iter().cloned());
            }

            // Collect (joint_idx, attr_kind) -> (default_xyz, [Option<&FbxCurveData>; 3])
            #[derive(Default)]
            struct ChannelCurves<'a> {
                t: Option<(Vec3, [Option<&'a FbxCurveData>; 3])>,
                r: Option<(Vec3, [Option<&'a FbxCurveData>; 3])>,
                s: Option<(Vec3, [Option<&'a FbxCurveData>; 3])>,
            }
            let mut per_joint: BTreeMap<usize, ChannelCurves<'_>> = BTreeMap::new();

            for layer_id in &layer_ids {
                let Some(cn_ids) = oo_children_of_parent.get(layer_id) else {
                    continue;
                };
                for cn_id in cn_ids {
                    let Some(cn) = curve_nodes.get(cn_id) else {
                        continue;
                    };
                    // Find target model & attribute via OP edges
                    let Some((_, target_model_id, target_prop)) = op_edges
                        .iter()
                        .find(|(src, dst, _)| src == cn_id && bone_id_to_joint_idx.contains_key(dst))
                    else {
                        continue;
                    };
                    let joint_idx = bone_id_to_joint_idx[target_model_id];
                    let prop_norm = target_prop.to_ascii_lowercase().replace(' ', "");
                    let cname = cn.name.to_ascii_lowercase();
                    let slot = if prop_norm.contains("translation") || cname == "t" {
                        0
                    } else if prop_norm.contains("rotation") || cname == "r" {
                        1
                    } else if prop_norm.contains("scaling") || prop_norm.contains("scale") || cname == "s" {
                        2
                    } else {
                        continue;
                    };

                    let mut xyz: [Option<&FbxCurveData>; 3] = [None, None, None];
                    for (src_curve, dst_cn, axis_prop) in &op_edges {
                        if dst_cn == cn_id {
                            if let Some(curve) = curves.get(src_curve) {
                                let ap = axis_prop.to_ascii_lowercase();
                                if ap.ends_with('x') {
                                    xyz[0] = Some(curve);
                                } else if ap.ends_with('y') {
                                    xyz[1] = Some(curve);
                                } else if ap.ends_with('z') {
                                    xyz[2] = Some(curve);
                                }
                            }
                        }
                    }
                    if xyz.iter().all(|c| c.is_none()) {
                        continue;
                    }
                    let entry = per_joint.entry(joint_idx).or_default();
                    match slot {
                        0 => entry.t = Some((cn.default_xyz, xyz)),
                        1 => entry.r = Some((cn.default_xyz, xyz)),
                        _ => entry.s = Some((cn.default_xyz, xyz)),
                    }
                }
            }

            if !per_joint.is_empty() {
                let mut channels = Vec::new();
                let mut max_time = 0.0_f32;

                for (joint_idx, cc) in per_joint {
                    let pre_rot = models[&ordered_limbs[joint_idx]].pre_rot;
                    let gather_times = |xyz: &[Option<&FbxCurveData>; 3]| -> Vec<f32> {
                        let mut ts = Vec::new();
                        for c in xyz.iter().flatten() {
                            ts.extend_from_slice(&c.times);
                        }
                        ts.sort_by(|a, b| a.total_cmp(b));
                        ts.dedup_by(|a, b| (*a - *b).abs() <= 1e-4);
                        ts
                    };

                    let translation = cc.t.map(|(def, xyz)| {
                        let ts = gather_times(&xyz);
                        if let Some(&last) = ts.last() {
                            max_time = max_time.max(last);
                        }
                        let values = ts
                            .iter()
                            .map(|&t| {
                                Vec3::new(
                                    xyz[0].map_or(def.x, |c| c.sample(t)),
                                    xyz[1].map_or(def.y, |c| c.sample(t)),
                                    xyz[2].map_or(def.z, |c| c.sample(t)),
                                ) * unit_scale
                            })
                            .collect();
                        KeyframeTrack {
                            times: ts,
                            values,
                            interpolation: Interpolation::Linear,
                        }
                    });

                    let rotation = cc.r.map(|(def, xyz)| {
                        let ts = gather_times(&xyz);
                        if let Some(&last) = ts.last() {
                            max_time = max_time.max(last);
                        }
                        let values = ts
                            .iter()
                            .map(|&t| {
                                let deg = Vec3::new(
                                    xyz[0].map_or(def.x, |c| c.sample(t)),
                                    xyz[1].map_or(def.y, |c| c.sample(t)),
                                    xyz[2].map_or(def.z, |c| c.sample(t)),
                                );
                                (pre_rot * fbx_euler_deg_to_quat(deg)).normalize()
                            })
                            .collect();
                        KeyframeTrack {
                            times: ts,
                            values,
                            interpolation: Interpolation::Linear,
                        }
                    });

                    let scale = cc.s.map(|(def, xyz)| {
                        let ts = gather_times(&xyz);
                        if let Some(&last) = ts.last() {
                            max_time = max_time.max(last);
                        }
                        let values = ts
                            .iter()
                            .map(|&t| {
                                Vec3::new(
                                    xyz[0].map_or(def.x, |c| c.sample(t)),
                                    xyz[1].map_or(def.y, |c| c.sample(t)),
                                    xyz[2].map_or(def.z, |c| c.sample(t)),
                                )
                            })
                            .collect();
                        KeyframeTrack {
                            times: ts,
                            values,
                            interpolation: Interpolation::Linear,
                        }
                    });

                    channels.push(JointChannel {
                        joint_index: joint_idx,
                        translation,
                        rotation,
                        scale,
                    });
                }

                if !channels.is_empty() {
                    let cid = scene.add_clip(AnimationClip {
                        name: stack_name.clone(),
                        duration: max_time.max(0.1),
                        looping: true,
                        channels,
                    });
                    clip_ids.push(cid);
                }
            }
        }
    }

    // 5. Create SceneGraph Root and Import Mesh Hierarchy (+ SkinWeights + Dynamic Mesh)
    let root_entity = scene.create_node(root_stem.clone(), None);
    let mut created_any_mesh = false;

    for (geom_id, raw_mesh) in &geometries {
        // Find parent Model for this Geometry
        let model_id = oo_parents_of_child
            .get(geom_id)
            .and_then(|ps| ps.iter().find(|p| models.contains_key(*p)).cloned());

        let node_name = model_id
            .as_ref()
            .and_then(|mid| models.get(mid))
            .map(|m| m.name.clone())
            .unwrap_or_else(|| raw_mesh.name.clone());

        let material_id = model_id
            .as_ref()
            .and_then(|mid| oo_children_of_parent.get(mid))
            .and_then(|cs| cs.iter().find_map(|c| mat_map.get(c).copied()))
            .or_else(|| mat_map.values().next().copied())
            .unwrap_or(default_mat_id);

        // Resolve Skin deformer connected to this Geometry
        let skin_deformer = oo_children_of_parent
            .get(geom_id)
            .and_then(|cs| cs.iter().find(|c| skin_ids.contains(*c)).cloned());

        let skin_weights = skin_deformer.and_then(|sid| {
            let cluster_ids = oo_children_of_parent.get(&sid)?;
            let cp_count = raw_mesh.control_points.len();
            let mut cp_influences: Vec<Vec<(u16, f32)>> = vec![Vec::new(); cp_count];

            for cid in cluster_ids {
                let Some(cl) = clusters.get(cid) else {
                    continue;
                };
                let Some(bone_id) = cluster_to_bone_id.get(cid) else {
                    continue;
                };
                let Some(&j_idx) = bone_id_to_joint_idx.get(bone_id) else {
                    continue;
                };
                for (&cp_i, &w) in cl.indexes.iter().zip(cl.weights.iter()) {
                    if cp_i < cp_count && w > 0.0 {
                        cp_influences[cp_i].push((j_idx as u16, w));
                    }
                }
            }

            let mut per_tri_vert = Vec::with_capacity(raw_mesh.vertices.len());
            for &cp_i in &raw_mesh.tri_control_indices {
                let mut inf = cp_influences
                    .get(cp_i)
                    .cloned()
                    .unwrap_or_default();
                inf.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut joints = [0u16; 4];
                let mut weights = [0.0f32; 4];
                let mut sum = 0.0f32;
                for (k, &(j, w)) in inf.iter().take(4).enumerate() {
                    joints[k] = j;
                    weights[k] = w;
                    sum += w;
                }
                if sum > 1e-6 {
                    for w in &mut weights {
                        *w /= sum;
                    }
                } else {
                    weights[0] = 1.0;
                }
                per_tri_vert.push(SkinWeights { joints, weights });
            }
            Some(per_tri_vert)
        });

        let mut mesh_data = MeshData {
            name: raw_mesh.name.clone(),
            vertices: raw_mesh.vertices.clone(),
            indices: raw_mesh.indices.clone(),
            skin: skin_weights,
            aabb: Aabb::empty(),
        };
        mesh_data.recompute_aabb();
        mesh_data.compute_tangents();

        let has_skin = mesh_data.skin.is_some();
        let dyn_clone = has_skin.then(|| mesh_data.clone());
        let mesh_id = scene.add_mesh(mesh_data);
        let dynamic_mesh = dyn_clone.map(|m| scene.add_mesh(m));

        let child_id = scene.create_node(node_name, Some(root_entity));
        if let Some(n) = scene.get_mut(child_id) {
            if let Some(m) = model_id.as_ref().and_then(|mid| models.get(mid)) {
                if !has_skin {
                    n.local_transform = m.local_transform;
                }
            }
            n.mesh_renderer = Some(MeshRendererComp {
                mesh_id,
                material_id,
                cast_shadows: true,
                dynamic_mesh,
            });
        }
        created_any_mesh = true;
    }

    if !created_any_mesh {
        return Err(format!("FBX '{}' não contém geometria de malha válida.", path.display()));
    }

    if let Some(skel_id) = skeleton_id_opt {
        if let Some(n) = scene.get_mut(root_entity) {
            n.animator = Some(AnimatorComp {
                skeleton_id: skel_id,
                clip_ids,
                current_clip: 0,
                time: 0.0,
                speed: 1.0,
                playing: true,
            });
        }
    }

    scene.propagate_transforms();
    scene.sync_prev_transforms();
    Ok(root_entity)
}

// ============================================================================
// Procedural Binary FBX 7.4 Writer (Used for Automated Roundtrip Verification)
// ============================================================================

struct BinNodeBuilder {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<BinNodeBuilder>,
}

impl BinNodeBuilder {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            props: Vec::new(),
            children: Vec::new(),
        }
    }
    fn prop(mut self, p: FbxProp) -> Self {
        self.props.push(p);
        self
    }
    fn child(mut self, c: BinNodeBuilder) -> Self {
        self.children.push(c);
        self
    }
    fn prop_p(name: &str, ptype: &str, vals: &[f64]) -> Self {
        let mut n = Self::new("P")
            .prop(FbxProp::Str(name.to_string()))
            .prop(FbxProp::Str(ptype.to_string()))
            .prop(FbxProp::Str(String::new()))
            .prop(FbxProp::Str(String::new()));
        for &v in vals {
            n = n.prop(FbxProp::F64(v));
        }
        n
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        let header_pos = out.len();
        out.extend_from_slice(&[0u8; 12]); // placeholder end_offset, num_props, prop_len
        out.push(self.name.len() as u8);
        out.extend_from_slice(self.name.as_bytes());

        let props_start = out.len();
        for p in &self.props {
            write_bin_prop(p, out);
        }
        let prop_len = (out.len() - props_start) as u32;

        if !self.children.is_empty() {
            for c in &self.children {
                c.write_to(out);
            }
            out.extend_from_slice(&[0u8; 13]);
        }

        let end_offset = out.len() as u32;
        out[header_pos..header_pos + 4].copy_from_slice(&end_offset.to_le_bytes());
        out[header_pos + 4..header_pos + 8].copy_from_slice(&(self.props.len() as u32).to_le_bytes());
        out[header_pos + 8..header_pos + 12].copy_from_slice(&prop_len.to_le_bytes());
    }
}

fn write_compressed_array(raw: &[u8], out: &mut Vec<u8>) {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    let _ = enc.write_all(raw);
    let comp = enc.finish().unwrap_or_default();
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
}

fn write_bin_prop(p: &FbxProp, out: &mut Vec<u8>) {
    match p {
        FbxProp::Bool(b) => {
            out.push(b'C');
            out.push(if *b { 1 } else { 0 });
        }
        FbxProp::I16(v) => {
            out.push(b'Y');
            out.extend_from_slice(&v.to_le_bytes());
        }
        FbxProp::I32(v) => {
            out.push(b'I');
            out.extend_from_slice(&v.to_le_bytes());
        }
        FbxProp::I64(v) => {
            out.push(b'L');
            out.extend_from_slice(&v.to_le_bytes());
        }
        FbxProp::F32(v) => {
            out.push(b'F');
            out.extend_from_slice(&v.to_le_bytes());
        }
        FbxProp::F64(v) => {
            out.push(b'D');
            out.extend_from_slice(&v.to_le_bytes());
        }
        FbxProp::Str(s) => {
            out.push(b'S');
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        FbxProp::Raw(r) => {
            out.push(b'R');
            out.extend_from_slice(&(r.len() as u32).to_le_bytes());
            out.extend_from_slice(r);
        }
        FbxProp::I32Arr(a) => {
            out.push(b'i');
            out.extend_from_slice(&(a.len() as u32).to_le_bytes());
            let mut raw = Vec::with_capacity(a.len() * 4);
            for v in a {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            write_compressed_array(&raw, out);
        }
        FbxProp::I64Arr(a) => {
            out.push(b'l');
            out.extend_from_slice(&(a.len() as u32).to_le_bytes());
            let mut raw = Vec::with_capacity(a.len() * 8);
            for v in a {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            write_compressed_array(&raw, out);
        }
        FbxProp::F32Arr(a) => {
            out.push(b'f');
            out.extend_from_slice(&(a.len() as u32).to_le_bytes());
            let mut raw = Vec::with_capacity(a.len() * 4);
            for v in a {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            write_compressed_array(&raw, out);
        }
        FbxProp::F64Arr(a) => {
            out.push(b'd');
            out.extend_from_slice(&(a.len() as u32).to_le_bytes());
            let mut raw = Vec::with_capacity(a.len() * 8);
            for v in a {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            write_compressed_array(&raw, out);
        }
        FbxProp::BoolArr(a) => {
            out.push(b'b');
            out.extend_from_slice(&(a.len() as u32).to_le_bytes());
            let raw: Vec<u8> = a.iter().map(|&b| if b { 1 } else { 0 }).collect();
            write_compressed_array(&raw, out);
        }
    }
}

/// Writes a valid Binary FBX 7.4 file containing a skinned quad mesh, a 2-bone skeleton,
/// zlib-compressed geometry arrays, and a 2-second animation stack so FBX import & playback can be
/// tested end-to-end without external assets.
pub fn write_procedural_animated_fbx(path: &Path) -> Result<(), String> {
    let mut out = Vec::with_capacity(2048);
    out.extend_from_slice(FBX_BINARY_MAGIC);
    out.extend_from_slice(&7400u32.to_le_bytes());

    let global_settings = BinNodeBuilder::new("GlobalSettings").child(
        BinNodeBuilder::new("Properties70")
            .child(BinNodeBuilder::prop_p("UnitScaleFactor", "double", &[100.0])),
    );

    // Quad vertices (4 control points forming 1 skinned quad from y=0 to y=2)
    let verts = vec![
        -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 2.0, 0.0, -0.5, 2.0, 0.0,
    ];
    let poly_idx = vec![0, 1, 2, -4]; // quad (0,1,2,3) -> 2 tris

    let geom = BinNodeBuilder::new("Geometry")
        .prop(FbxProp::I64(100))
        .prop(FbxProp::Str("BladeMesh\x00\x01Geometry".to_string()))
        .prop(FbxProp::Str("Mesh".to_string()))
        .child(BinNodeBuilder::new("Vertices").prop(FbxProp::F64Arr(verts)))
        .child(BinNodeBuilder::new("PolygonVertexIndex").prop(FbxProp::I32Arr(poly_idx)));

    let mesh_model = BinNodeBuilder::new("Model")
        .prop(FbxProp::I64(101))
        .prop(FbxProp::Str("Blade\x00\x01Model".to_string()))
        .prop(FbxProp::Str("Mesh".to_string()))
        .child(BinNodeBuilder::new("Properties70"));

    let mat = BinNodeBuilder::new("Material")
        .prop(FbxProp::I64(102))
        .prop(FbxProp::Str("BladeMat\x00\x01Material".to_string()))
        .prop(FbxProp::Str(String::new()))
        .child(
            BinNodeBuilder::new("Properties70")
                .child(BinNodeBuilder::prop_p("DiffuseColor", "Color", &[0.2, 0.7, 0.95]))
                .child(BinNodeBuilder::prop_p("Roughness", "double", &[0.25])),
        );

    let bone0 = BinNodeBuilder::new("Model")
        .prop(FbxProp::I64(200))
        .prop(FbxProp::Str("RootBone\x00\x01Model".to_string()))
        .prop(FbxProp::Str("LimbNode".to_string()))
        .child(
            BinNodeBuilder::new("Properties70")
                .child(BinNodeBuilder::prop_p("Lcl Translation", "Lcl Translation", &[0.0, 0.0, 0.0])),
        );

    let bone1 = BinNodeBuilder::new("Model")
        .prop(FbxProp::I64(201))
        .prop(FbxProp::Str("TipBone\x00\x01Model".to_string()))
        .prop(FbxProp::Str("LimbNode".to_string()))
        .child(
            BinNodeBuilder::new("Properties70")
                .child(BinNodeBuilder::prop_p("Lcl Translation", "Lcl Translation", &[0.0, 1.0, 0.0])),
        );

    let skin = BinNodeBuilder::new("Deformer")
        .prop(FbxProp::I64(300))
        .prop(FbxProp::Str("BladeSkin\x00\x01Deformer".to_string()))
        .prop(FbxProp::Str("Skin".to_string()));

    let c0_link: Vec<f64> = Mat4::IDENTITY.to_cols_array().iter().map(|&v| v as f64).collect();
    let c1_link: Vec<f64> = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))
        .to_cols_array()
        .iter()
        .map(|&v| v as f64)
        .collect();
    let ident_m = c0_link.clone();

    let cluster0 = BinNodeBuilder::new("Deformer")
        .prop(FbxProp::I64(301))
        .prop(FbxProp::Str("Cluster0\x00\x01Deformer".to_string()))
        .prop(FbxProp::Str("Cluster".to_string()))
        .child(BinNodeBuilder::new("Indexes").prop(FbxProp::I32Arr(vec![0, 1])))
        .child(BinNodeBuilder::new("Weights").prop(FbxProp::F64Arr(vec![1.0, 1.0])))
        .child(BinNodeBuilder::new("Transform").prop(FbxProp::F64Arr(ident_m.clone())))
        .child(BinNodeBuilder::new("TransformLink").prop(FbxProp::F64Arr(c0_link)));

    let cluster1 = BinNodeBuilder::new("Deformer")
        .prop(FbxProp::I64(302))
        .prop(FbxProp::Str("Cluster1\x00\x01Deformer".to_string()))
        .prop(FbxProp::Str("Cluster".to_string()))
        .child(BinNodeBuilder::new("Indexes").prop(FbxProp::I32Arr(vec![2, 3])))
        .child(BinNodeBuilder::new("Weights").prop(FbxProp::F64Arr(vec![1.0, 1.0])))
        .child(BinNodeBuilder::new("Transform").prop(FbxProp::F64Arr(ident_m)))
        .child(BinNodeBuilder::new("TransformLink").prop(FbxProp::F64Arr(c1_link)));

    let anim_stack = BinNodeBuilder::new("AnimationStack")
        .prop(FbxProp::I64(400))
        .prop(FbxProp::Str("Wave\x00\x01AnimStack".to_string()))
        .prop(FbxProp::Str(String::new()));
    let anim_layer = BinNodeBuilder::new("AnimationLayer")
        .prop(FbxProp::I64(401))
        .prop(FbxProp::Str("BaseLayer\x00\x01AnimLayer".to_string()))
        .prop(FbxProp::Str(String::new()));
    let curve_node_r = BinNodeBuilder::new("AnimationCurveNode")
        .prop(FbxProp::I64(402))
        .prop(FbxProp::Str("R\x00\x01AnimCurveNode".to_string()))
        .prop(FbxProp::Str(String::new()))
        .child(
            BinNodeBuilder::new("Properties70")
                .child(BinNodeBuilder::prop_p("d|X", "Number", &[0.0]))
                .child(BinNodeBuilder::prop_p("d|Y", "Number", &[0.0]))
                .child(BinNodeBuilder::prop_p("d|Z", "Number", &[0.0])),
        );

    let tick_2s = (2.0_f64 * FBX_TICKS_PER_SEC).round() as i64;
    let curve_rz = BinNodeBuilder::new("AnimationCurve")
        .prop(FbxProp::I64(403))
        .prop(FbxProp::Str("RZ\x00\x01AnimCurve".to_string()))
        .prop(FbxProp::Str(String::new()))
        .child(BinNodeBuilder::new("KeyTime").prop(FbxProp::I64Arr(vec![0, tick_2s])))
        .child(BinNodeBuilder::new("KeyValueFloat").prop(FbxProp::F32Arr(vec![0.0, 90.0])));

    let objects = BinNodeBuilder::new("Objects")
        .child(geom)
        .child(mesh_model)
        .child(mat)
        .child(bone0)
        .child(bone1)
        .child(skin)
        .child(cluster0)
        .child(cluster1)
        .child(anim_stack)
        .child(anim_layer)
        .child(curve_node_r)
        .child(curve_rz);

    let conn = |kind: &str, a: i64, b: i64, prop: Option<&str>| {
        let mut n = BinNodeBuilder::new("C")
            .prop(FbxProp::Str(kind.to_string()))
            .prop(FbxProp::I64(a))
            .prop(FbxProp::I64(b));
        if let Some(p) = prop {
            n = n.prop(FbxProp::Str(p.to_string()));
        }
        n
    };
    let connections = BinNodeBuilder::new("Connections")
        .child(conn("OO", 100, 101, None))
        .child(conn("OO", 102, 101, None))
        .child(conn("OO", 201, 200, None))
        .child(conn("OO", 300, 100, None))
        .child(conn("OO", 301, 300, None))
        .child(conn("OO", 302, 300, None))
        .child(conn("OO", 200, 301, None))
        .child(conn("OO", 201, 302, None))
        .child(conn("OO", 401, 400, None))
        .child(conn("OO", 402, 401, None))
        .child(conn("OP", 402, 201, Some("Lcl Rotation")))
        .child(conn("OP", 403, 402, Some("d|Z")));

    global_settings.write_to(&mut out);
    objects.write_to(&mut out);
    connections.write_to(&mut out);
    out.extend_from_slice(&[0u8; 13]);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating '{}': {e}", parent.display()))?;
        }
    }
    std::fs::write(path, out).map_err(|e| format!("Failed writing FBX '{}': {e}", path.display()))
}
