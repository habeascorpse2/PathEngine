//! Keyboard and mouse input state tracking (desktop mouse & keyboard only).

use std::collections::HashSet;

use glam::Vec2;
use serde::{Deserialize, Serialize};

/// Keyboard key identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Space,
    LShift,
    RShift,
    LCtrl,
    RCtrl,
    LAlt,
    RAlt,
    Tab,
    Escape,
    Enter,
    Backspace,
    Delete,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    Up,
    Down,
    Left,
    Right,
}

/// Mouse button identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// Per-frame keyboard and mouse input state.
#[derive(Debug, Clone, Default)]
pub struct InputState {
    keys_down: HashSet<KeyCode>,
    keys_just_pressed: HashSet<KeyCode>,
    mouse_down: HashSet<MouseButton>,
    mouse_just_pressed: HashSet<MouseButton>,
    mouse_pos: Vec2,
    mouse_delta: Vec2,
    scroll_delta: f32,
    cursor_locked: bool,
}

impl InputState {
    /// Creates a new empty [`InputState`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets per-frame transient deltas and `just_pressed` edge triggers.
    /// Call once at the start of each frame before dispatching window events.
    pub fn begin_frame(&mut self) {
        self.keys_just_pressed.clear();
        self.mouse_just_pressed.clear();
        self.mouse_delta = Vec2::ZERO;
        self.scroll_delta = 0.0;
    }

    /// Records a keyboard key press or release event.
    pub fn on_key(&mut self, key: KeyCode, pressed: bool) {
        if pressed {
            if self.keys_down.insert(key) {
                self.keys_just_pressed.insert(key);
            }
        } else {
            self.keys_down.remove(&key);
        }
    }

    /// Records a mouse button press or release event.
    pub fn on_mouse_button(&mut self, button: MouseButton, pressed: bool) {
        if pressed {
            if self.mouse_down.insert(button) {
                self.mouse_just_pressed.insert(button);
            }
        } else {
            self.mouse_down.remove(&button);
        }
    }

    /// Updates the current cursor position in window pixel coordinates.
    pub fn on_cursor_moved(&mut self, x: f32, y: f32) {
        self.mouse_pos = Vec2::new(x, y);
    }

    /// Accumulates raw mouse motion delta for the current frame.
    pub fn on_mouse_delta(&mut self, dx: f32, dy: f32) {
        self.mouse_delta += Vec2::new(dx, dy);
    }

    /// Accumulates vertical scroll wheel delta for the current frame.
    pub fn on_scroll(&mut self, delta: f32) {
        self.scroll_delta += delta;
    }

    /// Sets whether the cursor is currently captured/locked for camera/FPS control.
    pub fn set_cursor_locked(&mut self, locked: bool) {
        self.cursor_locked = locked;
    }

    /// Returns `true` while `key` is held down.
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    /// Returns `true` only on the frame `key` transitioned from up to down.
    pub fn is_key_just_pressed(&self, key: KeyCode) -> bool {
        self.keys_just_pressed.contains(&key)
    }

    /// Returns `true` while `button` is held down.
    pub fn is_mouse_down(&self, button: MouseButton) -> bool {
        self.mouse_down.contains(&button)
    }

    /// Returns `true` only on the frame `button` transitioned from up to down.
    pub fn is_mouse_just_pressed(&self, button: MouseButton) -> bool {
        self.mouse_just_pressed.contains(&button)
    }

    /// Returns the accumulated mouse movement delta for this frame.
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Returns the accumulated scroll wheel delta for this frame.
    pub fn scroll_delta(&self) -> f32 {
        self.scroll_delta
    }

    /// Returns the latest cursor position in window coordinates.
    pub fn mouse_pos(&self) -> Vec2 {
        self.mouse_pos
    }

    /// Returns `true` if the cursor is currently locked/captured.
    pub fn is_cursor_locked(&self) -> bool {
        self.cursor_locked
    }

    /// Returns `true` if either left or right Shift is held down.
    pub fn is_shift_down(&self) -> bool {
        self.is_key_down(KeyCode::LShift) || self.is_key_down(KeyCode::RShift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_hold_and_just_pressed_lifecycle() {
        let mut input = InputState::new();
        input.begin_frame();
        input.on_key(KeyCode::W, true);

        assert!(input.is_key_down(KeyCode::W));
        assert!(input.is_key_just_pressed(KeyCode::W));

        // Repeat key-down while already held should not re-trigger just_pressed
        input.begin_frame();
        input.on_key(KeyCode::W, true);
        assert!(input.is_key_down(KeyCode::W));
        assert!(!input.is_key_just_pressed(KeyCode::W));

        input.on_key(KeyCode::W, false);
        assert!(!input.is_key_down(KeyCode::W));
    }

    #[test]
    fn shift_detection() {
        let mut input = InputState::new();
        assert!(!input.is_shift_down());
        input.on_key(KeyCode::RShift, true);
        assert!(input.is_shift_down());
        input.on_key(KeyCode::RShift, false);
        assert!(!input.is_shift_down());
    }

    #[test]
    fn mouse_buttons_deltas_and_cursor_lock() {
        let mut input = InputState::new();
        input.begin_frame();

        input.on_mouse_button(MouseButton::Right, true);
        input.on_cursor_moved(320.0, 240.0);
        input.on_mouse_delta(4.0, -2.0);
        input.on_mouse_delta(1.5, 0.5);
        input.on_scroll(2.0);
        input.set_cursor_locked(true);

        assert!(input.is_mouse_down(MouseButton::Right));
        assert!(input.is_mouse_just_pressed(MouseButton::Right));
        assert_eq!(input.mouse_pos(), Vec2::new(320.0, 240.0));
        assert_eq!(input.mouse_delta(), Vec2::new(5.5, -1.5));
        assert_eq!(input.scroll_delta(), 2.0);
        assert!(input.is_cursor_locked());

        // Next frame clears transient deltas and just_pressed, preserves held button & cursor pos
        input.begin_frame();
        assert!(input.is_mouse_down(MouseButton::Right));
        assert!(!input.is_mouse_just_pressed(MouseButton::Right));
        assert_eq!(input.mouse_delta(), Vec2::ZERO);
        assert_eq!(input.scroll_delta(), 0.0);
        assert_eq!(input.mouse_pos(), Vec2::new(320.0, 240.0));
    }
}
