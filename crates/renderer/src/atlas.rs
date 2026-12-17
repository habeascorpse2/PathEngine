//! Shelf-packed 2048x2048 RGBA8 texture atlas with 2px border padding.

use engine_core::TextureData;

use crate::gpu_types::GpuTexRect;

pub const ATLAS_SIZE: u32 = 2048;
const PADDING: u32 = 2;

/// Packed CPU texture atlas ready for GPU upload.
#[derive(Clone, Debug)]
pub struct TextureAtlas {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub rects: Vec<GpuTexRect>,
}

impl TextureAtlas {
    /// Shelf-packs `textures` into a `2048x2048` `Rgba8Unorm` atlas with 2px clamped
    /// gutter padding to prevent bilinear filtering bleed.
    ///
    /// Falls back to a `1x1` white pixel if `textures` is empty.
    pub fn build(textures: &[TextureData]) -> Self {
        if textures.is_empty() {
            return Self {
                width: 1,
                height: 1,
                rgba8: vec![255, 255, 255, 255],
                rects: vec![GpuTexRect {
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                }],
            };
        }

        // Try packing at native resolution (clamping individual textures > 1024 if needed),
        // falling back to 0.5x scale steps if the atlas fills up.
        for shift in 0..=4 {
            if let Some(atlas) = try_pack(textures, shift) {
                return atlas;
            }
        }

        // Ultra-safe fallback: pack tiny 32x32 thumbnails so we never fail.
        try_pack_thumbnails(textures, 32)
    }
}

fn try_pack(textures: &[TextureData], downscale_shift: u32) -> Option<TextureAtlas> {
    let mut pixels = vec![0_u8; (ATLAS_SIZE * ATLAS_SIZE * 4) as usize];
    let mut rects = Vec::with_capacity(textures.len());

    let mut cursor_x = 0_u32;
    let mut cursor_y = 0_u32;
    let mut shelf_h = 0_u32;

    for tex in textures {
        let src_w = tex.width.max(1);
        let src_h = tex.height.max(1);
        let max_dim = (ATLAS_SIZE - 2 * PADDING).min(1024) >> downscale_shift;
        let max_dim = max_dim.max(8);

        let mut dst_w = (src_w >> downscale_shift).max(1);
        let mut dst_h = (src_h >> downscale_shift).max(1);
        if dst_w > max_dim || dst_h > max_dim {
            let scale = (max_dim as f32 / dst_w.max(dst_h) as f32).min(1.0);
            dst_w = ((dst_w as f32 * scale).round() as u32).max(1);
            dst_h = ((dst_h as f32 * scale).round() as u32).max(1);
        }

        let slot_w = dst_w + PADDING * 2;
        let slot_h = dst_h + PADDING * 2;

        if cursor_x + slot_w > ATLAS_SIZE {
            cursor_x = 0;
            cursor_y += shelf_h;
            shelf_h = 0;
        }
        if cursor_y + slot_h > ATLAS_SIZE {
            return None;
        }

        blit_with_padding(
            tex,
            &mut pixels,
            ATLAS_SIZE,
            cursor_x,
            cursor_y,
            dst_w,
            dst_h,
        );

        let inv = 1.0 / ATLAS_SIZE as f32;
        rects.push(GpuTexRect {
            uv_rect: [
                (cursor_x + PADDING) as f32 * inv,
                (cursor_y + PADDING) as f32 * inv,
                dst_w as f32 * inv,
                dst_h as f32 * inv,
            ],
        });

        cursor_x += slot_w;
        shelf_h = shelf_h.max(slot_h);
    }

    Some(TextureAtlas {
        width: ATLAS_SIZE,
        height: ATLAS_SIZE,
        rgba8: pixels,
        rects,
    })
}

fn try_pack_thumbnails(textures: &[TextureData], thumb_size: u32) -> TextureAtlas {
    let mut pixels = vec![0_u8; (ATLAS_SIZE * ATLAS_SIZE * 4) as usize];
    let mut rects = Vec::with_capacity(textures.len());
    let slot = thumb_size + PADDING * 2;
    let cols = (ATLAS_SIZE / slot).max(1);

    for (i, tex) in textures.iter().enumerate() {
        let col = (i as u32) % cols;
        let row = ((i as u32) / cols).min((ATLAS_SIZE / slot).saturating_sub(1));
        let sx = col * slot;
        let sy = row * slot;
        blit_with_padding(tex, &mut pixels, ATLAS_SIZE, sx, sy, thumb_size, thumb_size);

        let inv = 1.0 / ATLAS_SIZE as f32;
        rects.push(GpuTexRect {
            uv_rect: [
                (sx + PADDING) as f32 * inv,
                (sy + PADDING) as f32 * inv,
                thumb_size as f32 * inv,
                thumb_size as f32 * inv,
            ],
        });
    }

    TextureAtlas {
        width: ATLAS_SIZE,
        height: ATLAS_SIZE,
        rgba8: pixels,
        rects,
    }
}

fn blit_with_padding(
    tex: &TextureData,
    atlas: &mut [u8],
    atlas_w: u32,
    slot_x: u32,
    slot_y: u32,
    dst_w: u32,
    dst_h: u32,
) {
    let src_w = tex.width.max(1);
    let src_h = tex.height.max(1);
    let expected_len = (src_w as usize) * (src_h as usize) * 4;
    let valid_data = tex.rgba8.len() >= expected_len;

    let slot_w = dst_w + PADDING * 2;
    let slot_h = dst_h + PADDING * 2;

    for dy in 0..slot_h {
        let cy = (dy as i32 - PADDING as i32).clamp(0, dst_h as i32 - 1) as u32;
        let sy = ((cy * src_h) / dst_h).min(src_h - 1);
        for dx in 0..slot_w {
            let cx = (dx as i32 - PADDING as i32).clamp(0, dst_w as i32 - 1) as u32;
            let sx = ((cx * src_w) / dst_w).min(src_w - 1);

            let mut rgba = if valid_data {
                let s_idx = ((sy * src_w + sx) * 4) as usize;
                [
                    tex.rgba8[s_idx],
                    tex.rgba8[s_idx + 1],
                    tex.rgba8[s_idx + 2],
                    tex.rgba8[s_idx + 3],
                ]
            } else {
                [255, 255, 255, 255]
            };

            if tex.srgb {
                rgba[0] = srgb_u8_to_linear_u8(rgba[0]);
                rgba[1] = srgb_u8_to_linear_u8(rgba[1]);
                rgba[2] = srgb_u8_to_linear_u8(rgba[2]);
            }

            let d_idx = (((slot_y + dy) * atlas_w + (slot_x + dx)) * 4) as usize;
            atlas[d_idx..d_idx + 4].copy_from_slice(&rgba);
        }
    }
}

#[inline]
fn srgb_u8_to_linear_u8(v: u8) -> u8 {
    let c = v as f32 / 255.0;
    let lin = if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    (lin.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_textures_white_fallback() {
        let atlas = TextureAtlas::build(&[]);
        assert_eq!(atlas.width, 1);
        assert_eq!(atlas.height, 1);
        assert_eq!(atlas.rgba8, vec![255, 255, 255, 255]);
        assert_eq!(atlas.rects.len(), 1);
    }

    #[test]
    fn packs_multiple_textures_with_padding() {
        let t1 = TextureData {
            name: "Red".into(),
            width: 16,
            height: 16,
            rgba8: [255, 0, 0, 255].repeat(16 * 16),
            srgb: false,
        };
        let t2 = TextureData {
            name: "Green".into(),
            width: 32,
            height: 24,
            rgba8: [0, 255, 0, 255].repeat(32 * 24),
            srgb: false,
        };
        let atlas = TextureAtlas::build(&[t1, t2]);
        assert_eq!(atlas.width, ATLAS_SIZE);
        assert_eq!(atlas.height, ATLAS_SIZE);
        assert_eq!(atlas.rects.len(), 2);

        // Rect 0 starts at (2, 2) with size 16x16.
        let r0 = atlas.rects[0].uv_rect;
        assert!((r0[0] - 2.0 / 2048.0).abs() < 1e-6);
        assert!((r0[1] - 2.0 / 2048.0).abs() < 1e-6);
        assert!((r0[2] - 16.0 / 2048.0).abs() < 1e-6);
        assert!((r0[3] - 16.0 / 2048.0).abs() < 1e-6);
        // Check padded corner (0, 0) got red from clamp padding.
        assert_eq!(&atlas.rgba8[0..4], &[255, 0, 0, 255]);
    }
}
