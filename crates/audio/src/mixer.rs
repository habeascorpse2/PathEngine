//! Software stereo audio mixer with 2D/3D spatial playback, linear resampling,
//! distance attenuation, equal-power panning, and air-absorption low-pass filtering.

use std::collections::HashMap;

use engine_core::{CameraState, EntityId};
use glam::Vec3;
use scene::SceneGraph;

/// Fixed output mixing sample rate in Hz.
pub const SAMPLE_RATE: u32 = 44_100;

/// Mono PCM audio clip stored as normalized `[-1.0, 1.0]` samples.
#[derive(Debug, Clone)]
pub struct AudioClipData {
    pub name: String,
    pub sample_rate: u32,
    pub samples_mono: Vec<f32>,
}

/// Spatial listener pose used for 3D distance attenuation and stereo panning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ListenerState {
    pub position: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
}

impl Default for ListenerState {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            right: Vec3::X,
        }
    }
}

impl ListenerState {
    /// Creates a listener state with normalized orientation vectors.
    pub fn new(position: Vec3, forward: Vec3, right: Vec3) -> Self {
        Self {
            position,
            forward: forward.normalize_or(Vec3::NEG_Z),
            right: right.normalize_or(Vec3::X),
        }
    }

    /// Derives a [`ListenerState`] from a [`CameraState`].
    pub fn from_camera(camera: &CameraState) -> Self {
        Self {
            position: camera.position,
            forward: camera.forward(),
            right: camera.right(),
        }
    }
}

/// Active voice playing an [`AudioClipData`] in either 2D or 3D spatial mode.
#[derive(Debug, Clone)]
pub struct PlayingVoice {
    pub id: u64,
    pub clip_name: String,
    pub cursor: f64,
    pub spatial_3d: bool,
    pub volume: f32,
    pub pitch: f32,
    pub looping: bool,
    pub position: Vec3,
    pub min_distance: f32,
    pub max_distance: f32,
    pub lowpass_state: f32,
    pub fade_in_samples: u32,
}

impl PlayingVoice {
    /// Creates a new 2D voice starting at sample index `0.0`.
    pub fn new_2d(
        id: u64,
        clip_name: impl Into<String>,
        volume: f32,
        pitch: f32,
        looping: bool,
    ) -> Self {
        Self {
            id,
            clip_name: clip_name.into(),
            cursor: 0.0,
            spatial_3d: false,
            volume: sanitize_gain(volume),
            pitch: sanitize_pitch(pitch),
            looping,
            position: Vec3::ZERO,
            min_distance: 1.0,
            max_distance: 50.0,
            lowpass_state: 0.0,
            fade_in_samples: 0,
        }
    }

    /// Creates a new 3D spatial voice starting at sample index `0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_3d(
        id: u64,
        clip_name: impl Into<String>,
        position: Vec3,
        volume: f32,
        pitch: f32,
        looping: bool,
        min_distance: f32,
        max_distance: f32,
    ) -> Self {
        Self {
            id,
            clip_name: clip_name.into(),
            cursor: 0.0,
            spatial_3d: true,
            volume: sanitize_gain(volume),
            pitch: sanitize_pitch(pitch),
            looping,
            position,
            min_distance,
            max_distance,
            lowpass_state: 0.0,
            fade_in_samples: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct SceneVoiceEntry {
    voice_id: u64,
    clip_name: String,
}

/// Computes `(left_gain, right_gain)` for a 3D sound source using inverse-distance
/// attenuation (clamped to `[min_dist, max_dist]`) and equal-power stereo panning
/// based on `dot(to_source, listener.right)`.
pub fn compute_spatial_gains(
    listener: &ListenerState,
    source_pos: Vec3,
    min_dist: f32,
    max_dist: f32,
) -> (f32, f32) {
    let min_d = if min_dist.is_finite() {
        min_dist.max(0.01)
    } else {
        1.0
    };
    let max_d = if max_dist.is_finite() {
        max_dist.max(min_d + 0.01)
    } else {
        min_d + 50.0
    };

    let delta = source_pos - listener.position;
    let dist = delta.length();
    if !dist.is_finite() {
        return (0.0, 0.0);
    }

    let attenuation = if dist <= min_d {
        1.0
    } else if dist >= max_d {
        0.0
    } else {
        let t = ((dist - min_d) / (max_d - min_d)).clamp(0.0, 1.0);
        (min_d / dist) * (1.0 - t)
    };

    let pan = if dist > 1e-4 {
        let to_source = delta / dist;
        let right = listener.right.normalize_or(Vec3::X);
        to_source.dot(right).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    // Map pan in [-1, 1] -> angle in [0, pi/2] for equal-power stereo panning.
    let theta = (pan + 1.0) * 0.5 * std::f32::consts::FRAC_PI_2;
    let left = attenuation * theta.cos();
    let right = attenuation * theta.sin();
    (left, right)
}

/// Thread-unsafe software mixer storing the loaded clip bank, active voices,
/// listener pose, and scene emitter synchronization state.
#[derive(Debug, Default)]
pub struct AudioMixer {
    clips: HashMap<String, AudioClipData>,
    voices: Vec<PlayingVoice>,
    listener: ListenerState,
    master_volume: f32,
    smoothed_master: f32,
    muted: bool,
    next_voice_id: u64,
    scene_voices: HashMap<EntityId, SceneVoiceEntry>,
}

impl AudioMixer {
    /// Creates a new empty [`AudioMixer`] with unity master volume (`1.0`).
    pub fn new() -> Self {
        Self {
            clips: HashMap::new(),
            voices: Vec::new(),
            listener: ListenerState::default(),
            master_volume: 1.0,
            smoothed_master: 0.0,
            muted: false,
            next_voice_id: 1,
            scene_voices: HashMap::new(),
        }
    }

    /// Registers (or replaces) an [`AudioClipData`] in the mixer's clip bank.
    pub fn register_clip(&mut self, clip: AudioClipData) {
        self.clips.insert(clip.name.clone(), clip);
    }

    /// Resolves a clip name, falling back to stripping a `.wav` extension if needed.
    pub fn resolve_clip_name(&self, name: &str) -> Option<String> {
        if self.clips.contains_key(name) {
            return Some(name.to_string());
        }
        if let Some(stem) = name.strip_suffix(".wav") {
            if self.clips.contains_key(stem) {
                return Some(stem.to_string());
            }
        }
        None
    }

    /// Returns a sorted list of all registered clip names.
    pub fn available_clips(&self) -> Vec<String> {
        let mut names: Vec<String> = self.clips.keys().cloned().collect();
        names.sort();
        names
    }

    /// Returns a reference to a clip by name, if registered.
    pub fn get_clip(&self, name: &str) -> Option<&AudioClipData> {
        self.clips.get(name)
    }

    /// Sets the master output volume multiplier (clamped to `[0.0, 2.0]`).
    pub fn set_master_volume(&mut self, volume: f32) {
        self.master_volume = if volume.is_finite() {
            volume.clamp(0.0, 2.0)
        } else {
            1.0
        };
    }

    /// Returns the current master volume multiplier.
    pub fn master_volume(&self) -> f32 {
        self.master_volume
    }

    /// Enables or disables global audio muting.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if muted {
            self.smoothed_master = 0.0;
        }
    }

    /// Returns whether global audio muting is enabled.
    pub fn is_muted(&self) -> bool {
        self.muted
    }

    /// Updates the 3D spatial listener pose.
    pub fn set_listener(&mut self, listener: ListenerState) {
        self.listener = ListenerState::new(listener.position, listener.forward, listener.right);
    }

    /// Returns the current 3D spatial listener pose.
    pub fn listener(&self) -> ListenerState {
        self.listener
    }

    /// Returns the number of currently active voices.
    pub fn active_voice_count(&self) -> usize {
        self.voices.len()
    }

    fn alloc_voice_id(&mut self) -> u64 {
        let id = self.next_voice_id.max(1);
        self.next_voice_id = id + 1;
        id
    }

    /// Spawns a 2D voice for `clip_name` and returns its voice ID, or `None` if not found.
    pub fn play_2d(
        &mut self,
        clip_name: &str,
        volume: f32,
        pitch: f32,
        looping: bool,
    ) -> Option<u64> {
        let resolved = self.resolve_clip_name(clip_name)?;
        let id = self.alloc_voice_id();
        self.voices
            .push(PlayingVoice::new_2d(id, resolved, volume, pitch, looping));
        Some(id)
    }

    /// Spawns a 3D spatial voice for `clip_name` and returns its voice ID, or `None` if not found.
    #[allow(clippy::too_many_arguments)]
    pub fn play_3d(
        &mut self,
        clip_name: &str,
        position: Vec3,
        volume: f32,
        pitch: f32,
        looping: bool,
        min_dist: f32,
        max_dist: f32,
    ) -> Option<u64> {
        let resolved = self.resolve_clip_name(clip_name)?;
        let id = self.alloc_voice_id();
        self.voices.push(PlayingVoice::new_3d(
            id, resolved, position, volume, pitch, looping, min_dist, max_dist,
        ));
        Some(id)
    }

    /// Stops all currently playing voices and clears scene emitter bindings.
    pub fn stop_all(&mut self) {
        self.voices.clear();
        self.scene_voices.clear();
    }

    /// Synchronizes active voices with all enabled [`scene::AudioComp`] emitters in `scene`.
    pub fn sync_scene(&mut self, scene: &SceneGraph) {
        // Remove entries whose entities were deleted, disabled, stopped, or had AudioComp removed.
        let mut stale_voice_ids = Vec::new();
        self.scene_voices.retain(|&entity_id, entry| {
            let keep = scene.is_effectively_enabled(entity_id)
                && scene
                    .get(entity_id)
                    .and_then(|n| n.audio.as_ref())
                    .is_some_and(|a| a.playing && !a.clip_name.is_empty());
            if !keep {
                stale_voice_ids.push(entry.voice_id);
            }
            keep
        });
        if !stale_voice_ids.is_empty() {
            self.voices.retain(|v| !stale_voice_ids.contains(&v.id));
        }

        // Collect scene audio state first so we don't borrow `self` across mutations.
        let mut desired: Vec<(EntityId, Vec3, &scene::AudioComp)> = Vec::new();
        for (&entity_id, node) in scene.nodes() {
            if !scene.is_effectively_enabled(entity_id) {
                continue;
            }
            if let Some(ref audio) = node.audio {
                if audio.playing && !audio.clip_name.is_empty() {
                    desired.push((entity_id, scene.world_position(entity_id), audio));
                }
            }
        }

        for (entity_id, world_pos, audio) in desired {
            let Some(resolved_clip) = self.resolve_clip_name(&audio.clip_name) else {
                continue;
            };

            if let Some(existing) = self.scene_voices.get(&entity_id).cloned() {
                if existing.clip_name == resolved_clip {
                    if let Some(voice) = self.voices.iter_mut().find(|v| v.id == existing.voice_id)
                    {
                        voice.volume = sanitize_gain(audio.volume);
                        voice.pitch = sanitize_pitch(audio.pitch);
                        voice.looping = audio.looping;
                        voice.spatial_3d = audio.spatial_3d;
                        voice.position = world_pos;
                        voice.min_distance = audio.min_distance;
                        voice.max_distance = audio.max_distance;
                    }
                    // If the voice is no longer in `self.voices`, it was a non-looping one-shot
                    // that finished while `audio.playing` stayed true; do not re-trigger until
                    // `audio.playing` is toggled or the clip name changes.
                    continue;
                }

                // Clip name changed while playing: stop old voice and start new one.
                self.voices.retain(|v| v.id != existing.voice_id);
                self.scene_voices.remove(&entity_id);
            }

            let voice_id = if audio.spatial_3d {
                self.play_3d(
                    &resolved_clip,
                    world_pos,
                    audio.volume,
                    audio.pitch,
                    audio.looping,
                    audio.min_distance,
                    audio.max_distance,
                )
            } else {
                self.play_2d(&resolved_clip, audio.volume, audio.pitch, audio.looping)
            };

            if let Some(voice_id) = voice_id {
                self.scene_voices.insert(
                    entity_id,
                    SceneVoiceEntry {
                        voice_id,
                        clip_name: resolved_clip,
                    },
                );
            }
        }
    }

    /// Mixes all active voices into an interleaved stereo float buffer `[L0, R0, L1, R1, ...]`
    /// at [`SAMPLE_RATE`] (44,100 Hz), advancing voice cursors and pruning finished voices.
    pub fn mix_frame(&mut self, out_stereo: &mut [f32]) {
        out_stereo.fill(0.0);
        let frame_count = out_stereo.len() / 2;
        if frame_count == 0 {
            return;
        }

        let target_master = if self.muted { 0.0 } else { self.master_volume };
        if self.muted || target_master <= 0.0 {
            self.smoothed_master = 0.0;
        }
        let listener = self.listener;

        let mut finished_ids = Vec::new();

        for voice in &mut self.voices {
            let Some(clip) = self.clips.get(&voice.clip_name) else {
                finished_ids.push(voice.id);
                continue;
            };
            let len = clip.samples_mono.len();
            if len == 0 || clip.sample_rate == 0 {
                finished_ids.push(voice.id);
                continue;
            }

            let step =
                (voice.pitch.max(0.01) as f64) * (clip.sample_rate as f64 / SAMPLE_RATE as f64);

            let (left_gain, right_gain, lp_alpha) = if voice.spatial_3d {
                let (gl, gr) = compute_spatial_gains(
                    &listener,
                    voice.position,
                    voice.min_distance,
                    voice.max_distance,
                );
                let min_d = voice.min_distance.max(0.01);
                let max_d = voice.max_distance.max(min_d + 0.01);
                let dist = (voice.position - listener.position).length();
                let t = ((dist - min_d) / (max_d - min_d)).clamp(0.0, 1.0);
                let alpha = (1.0 - 0.85 * t).clamp(0.05, 1.0);
                (voice.volume * gl, voice.volume * gr, alpha)
            } else {
                (voice.volume, voice.volume, 1.0)
            };

            if !voice.lowpass_state.is_finite() {
                voice.lowpass_state = 0.0;
            }

            let mut voice_done = false;
            for frame in 0..frame_count {
                let raw_sample = if voice.looping {
                    let wrapped = voice.cursor.rem_euclid(len as f64);
                    voice.cursor = wrapped;
                    let idx0 = wrapped.floor() as usize;
                    let idx1 = (idx0 + 1) % len;
                    let frac = (wrapped - idx0 as f64) as f32;
                    let s0 = clip.samples_mono[idx0];
                    let s1 = clip.samples_mono[idx1];
                    s0 + (s1 - s0) * frac
                } else {
                    if voice.cursor < 0.0 {
                        voice.cursor = 0.0;
                    }
                    let idx0 = voice.cursor.floor() as usize;
                    if idx0 >= len {
                        voice_done = true;
                        break;
                    }
                    let s0 = clip.samples_mono[idx0];
                    let s1 = if idx0 + 1 < len {
                        clip.samples_mono[idx0 + 1]
                    } else {
                        0.0
                    };
                    let frac = (voice.cursor - idx0 as f64) as f32;
                    s0 + (s1 - s0) * frac
                };

                voice.cursor += step;
                let fade = ((voice.fade_in_samples as f32) / 256.0).min(1.0);
                voice.fade_in_samples = voice.fade_in_samples.saturating_add(1);

                if target_master > 0.0 {
                    let filtered = if voice.spatial_3d {
                        voice.lowpass_state += lp_alpha * (raw_sample - voice.lowpass_state);
                        voice.lowpass_state
                    } else {
                        raw_sample
                    } * fade;

                    let base = frame * 2;
                    out_stereo[base] += filtered * left_gain;
                    out_stereo[base + 1] += filtered * right_gain;
                }
            }

            if !voice.looping && (voice_done || voice.cursor.floor() as usize >= len) {
                finished_ids.push(voice.id);
            }
        }

        if !finished_ids.is_empty() {
            self.voices.retain(|v| !finished_ids.contains(&v.id));
        }

        let slew = 1.0 / 256.0;
        for frame in 0..frame_count {
            self.smoothed_master += (target_master - self.smoothed_master) * slew;
            let gain = if target_master <= 0.0 || !self.smoothed_master.is_finite() {
                0.0
            } else {
                self.smoothed_master
            };
            let base = frame * 2;
            for ch in 0..2 {
                let s = out_stereo[base + ch];
                out_stereo[base + ch] = if !s.is_finite() || gain <= 0.0 {
                    0.0
                } else {
                    (s * gain).clamp(-1.0, 1.0)
                };
            }
        }
    }
}

#[inline]
fn sanitize_gain(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 4.0)
    } else {
        1.0
    }
}

#[inline]
fn sanitize_pitch(p: f32) -> f32 {
    if p.is_finite() {
        p.clamp(0.05, 8.0)
    } else {
        1.0
    }
}
