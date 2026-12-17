//! Desktop keyboard and mouse name mapping for Rhai scripts.

use engine_core::{InputState, KeyCode, MouseButton};

/// Returns `true` if the named keyboard key is currently held down.
pub fn is_key_down(input: &InputState, name: &str) -> bool {
    match normalize(name).as_str() {
        "shift" => input.is_shift_down(),
        "ctrl" | "control" => {
            input.is_key_down(KeyCode::LCtrl) || input.is_key_down(KeyCode::RCtrl)
        }
        "alt" => input.is_key_down(KeyCode::LAlt) || input.is_key_down(KeyCode::RAlt),
        norm => parse_single_key(norm).is_some_and(|k| input.is_key_down(k)),
    }
}

/// Returns `true` if the named keyboard key transitioned from up to down this frame.
pub fn is_key_just_pressed(input: &InputState, name: &str) -> bool {
    match normalize(name).as_str() {
        "shift" => {
            input.is_key_just_pressed(KeyCode::LShift)
                || input.is_key_just_pressed(KeyCode::RShift)
        }
        "ctrl" | "control" => {
            input.is_key_just_pressed(KeyCode::LCtrl) || input.is_key_just_pressed(KeyCode::RCtrl)
        }
        "alt" => {
            input.is_key_just_pressed(KeyCode::LAlt) || input.is_key_just_pressed(KeyCode::RAlt)
        }
        norm => parse_single_key(norm).is_some_and(|k| input.is_key_just_pressed(k)),
    }
}

/// Returns `true` if the named mouse button (`"left"`, `"right"`, `"middle"`) is held down.
pub fn is_mouse_down(input: &InputState, name: &str) -> bool {
    parse_mouse_button(&normalize(name)).is_some_and(|b| input.is_mouse_down(b))
}

/// Returns `true` if the named mouse button transitioned from up to down this frame.
pub fn is_mouse_just_pressed(input: &InputState, name: &str) -> bool {
    parse_mouse_button(&normalize(name)).is_some_and(|b| input.is_mouse_just_pressed(b))
}

fn normalize(name: &str) -> String {
    name.trim()
        .to_ascii_lowercase()
        .replace(['-', '_'], "")
}

fn parse_mouse_button(norm: &str) -> Option<MouseButton> {
    match norm {
        "left" | "mouseleft" | "lmb" => Some(MouseButton::Left),
        "right" | "mouseright" | "rmb" => Some(MouseButton::Right),
        "middle" | "mousemiddle" | "mmb" => Some(MouseButton::Middle),
        _ => None,
    }
}

fn parse_single_key(norm: &str) -> Option<KeyCode> {
    match norm {
        "a" => Some(KeyCode::A),
        "b" => Some(KeyCode::B),
        "c" => Some(KeyCode::C),
        "d" => Some(KeyCode::D),
        "e" => Some(KeyCode::E),
        "f" => Some(KeyCode::F),
        "g" => Some(KeyCode::G),
        "h" => Some(KeyCode::H),
        "i" => Some(KeyCode::I),
        "j" => Some(KeyCode::J),
        "k" => Some(KeyCode::K),
        "l" => Some(KeyCode::L),
        "m" => Some(KeyCode::M),
        "n" => Some(KeyCode::N),
        "o" => Some(KeyCode::O),
        "p" => Some(KeyCode::P),
        "q" => Some(KeyCode::Q),
        "r" => Some(KeyCode::R),
        "s" => Some(KeyCode::S),
        "t" => Some(KeyCode::T),
        "u" => Some(KeyCode::U),
        "v" => Some(KeyCode::V),
        "w" => Some(KeyCode::W),
        "x" => Some(KeyCode::X),
        "y" => Some(KeyCode::Y),
        "z" => Some(KeyCode::Z),
        "space" | "spacebar" => Some(KeyCode::Space),
        "lshift" | "leftshift" => Some(KeyCode::LShift),
        "rshift" | "rightshift" => Some(KeyCode::RShift),
        "lctrl" | "leftctrl" | "leftcontrol" => Some(KeyCode::LCtrl),
        "rctrl" | "rightctrl" | "rightcontrol" => Some(KeyCode::RCtrl),
        "lalt" | "leftalt" => Some(KeyCode::LAlt),
        "ralt" | "rightalt" => Some(KeyCode::RAlt),
        "tab" => Some(KeyCode::Tab),
        "escape" | "esc" => Some(KeyCode::Escape),
        "enter" | "return" => Some(KeyCode::Enter),
        "backspace" => Some(KeyCode::Backspace),
        "delete" | "del" => Some(KeyCode::Delete),
        "0" | "num0" => Some(KeyCode::Num0),
        "1" | "num1" => Some(KeyCode::Num1),
        "2" | "num2" => Some(KeyCode::Num2),
        "3" | "num3" => Some(KeyCode::Num3),
        "4" | "num4" => Some(KeyCode::Num4),
        "5" | "num5" => Some(KeyCode::Num5),
        "6" | "num6" => Some(KeyCode::Num6),
        "7" | "num7" => Some(KeyCode::Num7),
        "8" | "num8" => Some(KeyCode::Num8),
        "9" | "num9" => Some(KeyCode::Num9),
        "f1" => Some(KeyCode::F1),
        "f2" => Some(KeyCode::F2),
        "f3" => Some(KeyCode::F3),
        "f4" => Some(KeyCode::F4),
        "f5" => Some(KeyCode::F5),
        "f6" => Some(KeyCode::F6),
        "f7" => Some(KeyCode::F7),
        "f8" => Some(KeyCode::F8),
        "f9" => Some(KeyCode::F9),
        "f10" => Some(KeyCode::F10),
        "f11" => Some(KeyCode::F11),
        "f12" => Some(KeyCode::F12),
        "up" | "arrowup" => Some(KeyCode::Up),
        "down" | "arrowdown" => Some(KeyCode::Down),
        "left" | "arrowleft" => Some(KeyCode::Left),
        "right" | "arrowright" => Some(KeyCode::Right),
        _ => None,
    }
}
