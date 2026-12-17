//! Cross-panel Drag-and-Drop payload types and floating drag preview badge.

use std::path::PathBuf;

use egui::{Align2, Color32, CornerRadius, FontId, Frame, Id, LayerId, Margin, Order, Stroke};
use engine_core::{EntityId, MaterialId};

/// Shared payload carried between Hierarchy, Asset File Browser, Material Editor, and 3D Viewport.
#[derive(Debug, Clone)]
pub enum StudioDragPayload {
    SceneEntity { id: EntityId, name: String },
    AssetFile { path: PathBuf, label: String },
    SceneMaterial { id: MaterialId, name: String },
}

impl StudioDragPayload {
    pub fn display_label(&self) -> String {
        match self {
            Self::SceneEntity { name, .. } => format!("◆ Objeto: {name}  (Solte em Assets p/ Prefab ou em outro Objeto p/ Reparentar)"),
            Self::AssetFile { label, .. } => format!("▣ Asset: {label}  (Solte na Cena ou Hierarquia)"),
            Self::SceneMaterial { name, .. } => format!("● Material: {name}  (Solte em um Objeto)"),
        }
    }
}

/// Draws a floating badge next to the cursor whenever a [`StudioDragPayload`] is actively dragged.
pub fn draw_active_drag_tooltip(ctx: &egui::Context) {
    let Some(payload) = egui::DragAndDrop::payload::<StudioDragPayload>(ctx) else {
        return;
    };
    let Some(pos) = ctx.input(|i| i.pointer.hover_pos()) else {
        return;
    };

    let text = payload.display_label();
    let painter = ctx.layer_painter(LayerId::new(
        Order::Tooltip,
        Id::unique("studio_drag_ghost"),
    ));
    let rect_pos = pos + egui::Vec2::new(14.0, 14.0);
    let galley = ctx.fonts_mut(|f| {
        f.layout_no_wrap(text, FontId::proportional(12.0), Color32::WHITE)
    });
    let box_rect = egui::Rect::from_min_size(
        rect_pos,
        galley.size() + egui::Vec2::new(16.0, 10.0),
    );
    painter.rect_filled(box_rect, CornerRadius::same(6), Color32::from_rgba_unmultiplied(20, 42, 68, 235));
    painter.rect_stroke(
        box_rect,
        CornerRadius::same(6),
        Stroke::new(1.2, Color32::from_rgb(95, 205, 255)),
        egui::StrokeKind::Outside,
    );
    let _ = Margin::same(0);
    let _ = Frame::NONE;
    let _ = Align2::LEFT_TOP;
    painter.galley(rect_pos + egui::Vec2::new(8.0, 5.0), galley, Color32::WHITE);
}
