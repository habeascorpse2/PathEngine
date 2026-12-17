//! Dynamic `libpulse-simple.so.0` audio output backend with automatic silent fallback.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use glam::Vec3;
use libloading::{Library, Symbol};
use log::{info, warn};
use scene::SceneGraph;

use crate::mixer::{AudioClipData, AudioMixer, ListenerState, SAMPLE_RATE};
use crate::synth::register_builtin_clips;
use crate::wav::load_wav;

const PULSE_LIB_NAME: &str = "libpulse-simple.so.0";
const PA_STREAM_PLAYBACK: c_int = 1;
const PA_SAMPLE_S16LE: c_int = 3;
const OUTPUT_CHANNELS: u8 = 2;
const CHUNK_FRAMES: usize = 1024;

#[repr(C)]
struct PaSampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
struct PaBufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

type PaSimpleNewFn = unsafe extern "C" fn(
    server: *const c_char,
    name: *const c_char,
    dir: c_int,
    dev: *const c_char,
    stream_name: *const c_char,
    ss: *const PaSampleSpec,
    map: *const c_void,
    attr: *const PaBufferAttr,
    error: *mut c_int,
) -> *mut c_void;

type PaSimpleWriteFn = unsafe extern "C" fn(
    s: *mut c_void,
    data: *const c_void,
    bytes: usize,
    error: *mut c_int,
) -> c_int;

type PaSimpleFreeFn = unsafe extern "C" fn(s: *mut c_void);

struct PulseStream {
    handle: *mut c_void,
    pa_write: PaSimpleWriteFn,
    pa_free: PaSimpleFreeFn,
    // Kept last so the shared library remains loaded until after `pa_simple_free` runs in Drop.
    _lib: Library,
}

impl PulseStream {
    fn open() -> Result<Self, String> {
        let lib = unsafe { Library::new(PULSE_LIB_NAME) }
            .map_err(|e| format!("Failed to load {PULSE_LIB_NAME}: {e}"))?;

        let pa_new: PaSimpleNewFn = unsafe {
            let sym: Symbol<'_, PaSimpleNewFn> = lib
                .get(b"pa_simple_new\0")
                .map_err(|e| format!("Missing symbol pa_simple_new: {e}"))?;
            *sym
        };
        let pa_write: PaSimpleWriteFn = unsafe {
            let sym: Symbol<'_, PaSimpleWriteFn> = lib
                .get(b"pa_simple_write\0")
                .map_err(|e| format!("Missing symbol pa_simple_write: {e}"))?;
            *sym
        };
        let pa_free: PaSimpleFreeFn = unsafe {
            let sym: Symbol<'_, PaSimpleFreeFn> = lib
                .get(b"pa_simple_free\0")
                .map_err(|e| format!("Missing symbol pa_simple_free: {e}"))?;
            *sym
        };

        let ss = PaSampleSpec {
            format: PA_SAMPLE_S16LE,
            rate: SAMPLE_RATE,
            channels: OUTPUT_CHANNELS,
        };
        let frame_bytes = (CHUNK_FRAMES * OUTPUT_CHANNELS as usize * 2) as u32;
        let attr = PaBufferAttr {
            maxlength: u32::MAX,
            // ~70ms target buffer to prevent underrun crackle/buzz during heavy GPU initialization.
            tlength: frame_bytes * 3,
            prebuf: frame_bytes,
            minreq: frame_bytes,
            fragsize: u32::MAX,
        };
        let app_name: &CStr = c"PathGame";
        let stream_name: &CStr = c"Master";

        let mut err: c_int = 0;
        let handle = unsafe {
            pa_new(
                ptr::null(),
                app_name.as_ptr(),
                PA_STREAM_PLAYBACK,
                ptr::null(),
                stream_name.as_ptr(),
                &ss,
                ptr::null(),
                &attr,
                &mut err,
            )
        };
        if handle.is_null() {
            return Err(format!("pa_simple_new failed with error code {err}"));
        }

        Ok(Self {
            handle,
            pa_write,
            pa_free,
            _lib: lib,
        })
    }

    fn write_s16(&mut self, samples: &[i16]) -> Result<(), c_int> {
        let mut err: c_int = 0;
        let bytes = std::mem::size_of_val(samples);
        let rc = unsafe {
            (self.pa_write)(
                self.handle,
                samples.as_ptr().cast::<c_void>(),
                bytes,
                &mut err,
            )
        };
        if rc < 0 {
            Err(err)
        } else {
            Ok(())
        }
    }
}

impl Drop for PulseStream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.pa_free)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Top-level spatial audio engine owning the built-in sound bank, software [`AudioMixer`],
/// and optional background `libpulse-simple` playback thread.
pub struct AudioEngine {
    mixer: Arc<Mutex<AudioMixer>>,
    stop_flag: Arc<AtomicBool>,
    output_active: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl AudioEngine {
    /// Initializes the audio engine with all procedural sound effects registered.
    ///
    /// When `enable_output` is `true`, attempts to open `libpulse-simple.so.0` on a background
    /// thread; if PulseAudio/PipeWire is unavailable, silently degrades to headless mixing.
    pub fn new(enable_output: bool) -> Self {
        let mut mixer = AudioMixer::new();
        register_builtin_clips(&mut mixer);

        let mixer = Arc::new(Mutex::new(mixer));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let output_active = Arc::new(AtomicBool::new(false));

        let thread = if enable_output {
            let mixer_bg = Arc::clone(&mixer);
            let stop_bg = Arc::clone(&stop_flag);
            let active_bg = Arc::clone(&output_active);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<bool>(1);

            match thread::Builder::new()
                .name("pathgame-audio".to_string())
                .spawn(move || audio_thread_main(mixer_bg, stop_bg, active_bg, ready_tx))
            {
                Ok(handle) => {
                    let _ = ready_rx.recv();
                    Some(handle)
                }
                Err(e) => {
                    warn!("Failed to spawn audio thread ({e}); falling back to headless mode");
                    None
                }
            }
        } else {
            None
        };

        Self {
            mixer,
            stop_flag,
            output_active,
            thread,
        }
    }

    /// Returns `true` if the PulseAudio output thread is currently active.
    pub fn is_output_active(&self) -> bool {
        self.output_active.load(Ordering::Relaxed)
    }

    /// Sets the master output volume multiplier.
    pub fn set_master_volume(&self, volume: f32) {
        if let Ok(mut mixer) = self.mixer.lock() {
            mixer.set_master_volume(volume);
        }
    }

    /// Returns the current master output volume multiplier.
    pub fn master_volume(&self) -> f32 {
        self.mixer
            .lock()
            .map(|m| m.master_volume())
            .unwrap_or(1.0)
    }

    /// Enables or disables global audio muting.
    pub fn set_muted(&self, muted: bool) {
        if let Ok(mut mixer) = self.mixer.lock() {
            mixer.set_muted(muted);
        }
    }

    /// Returns whether global audio muting is enabled.
    pub fn is_muted(&self) -> bool {
        self.mixer.lock().map(|m| m.is_muted()).unwrap_or(false)
    }

    /// Updates the 3D spatial listener pose.
    pub fn set_listener(&self, listener: ListenerState) {
        if let Ok(mut mixer) = self.mixer.lock() {
            mixer.set_listener(listener);
        }
    }

    /// Returns the current 3D spatial listener pose.
    pub fn listener(&self) -> ListenerState {
        self.mixer
            .lock()
            .map(|m| m.listener())
            .unwrap_or_default()
    }

    /// Registers a custom [`AudioClipData`] in the engine's sound bank.
    pub fn register_clip(&self, clip: AudioClipData) {
        if let Ok(mut mixer) = self.mixer.lock() {
            mixer.register_clip(clip);
        }
    }

    /// Loads a WAV file from disk and registers it under `name`.
    pub fn load_wav_clip(&self, path: &Path, name: &str) -> Result<(), String> {
        let clip = load_wav(path, name)?;
        self.register_clip(clip);
        Ok(())
    }

    /// Plays a 2D non-spatialized sound effect by clip name.
    pub fn play_2d(&self, clip_name: &str, volume: f32, pitch: f32, looping: bool) -> Option<u64> {
        self.mixer
            .lock()
            .ok()
            .and_then(|mut m| m.play_2d(clip_name, volume, pitch, looping))
    }

    /// Plays a 3D spatialized sound effect by clip name at `position`.
    #[allow(clippy::too_many_arguments)]
    pub fn play_3d(
        &self,
        clip_name: &str,
        position: Vec3,
        volume: f32,
        pitch: f32,
        looping: bool,
        min_dist: f32,
        max_dist: f32,
    ) -> Option<u64> {
        self.mixer.lock().ok().and_then(|mut m| {
            m.play_3d(
                clip_name, position, volume, pitch, looping, min_dist, max_dist,
            )
        })
    }

    /// Synchronizes active voices with [`scene::AudioComp`] emitters in `scene`.
    pub fn sync_scene(&self, scene: &SceneGraph) {
        if let Ok(mut mixer) = self.mixer.lock() {
            mixer.sync_scene(scene);
        }
    }

    /// Stops all currently active voices.
    pub fn stop_all(&self) {
        if let Ok(mut mixer) = self.mixer.lock() {
            mixer.stop_all();
        }
    }

    /// Returns a sorted list of all clip names registered in the sound bank.
    pub fn available_clips(&self) -> Vec<String> {
        self.mixer
            .lock()
            .map(|m| m.available_clips())
            .unwrap_or_default()
    }

    /// Returns the number of currently active voices.
    pub fn active_voice_count(&self) -> usize {
        self.mixer
            .lock()
            .map(|m| m.active_voice_count())
            .unwrap_or(0)
    }

    /// Mixes the next interleaved stereo float frame buffer directly via the software mixer.
    pub fn mix_frame(&self, out_stereo: &mut [f32]) {
        if let Ok(mut mixer) = self.mixer.lock() {
            mixer.mix_frame(out_stereo);
        } else {
            out_stereo.fill(0.0);
        }
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn audio_thread_main(
    mixer: Arc<Mutex<AudioMixer>>,
    stop_flag: Arc<AtomicBool>,
    output_active: Arc<AtomicBool>,
    ready_tx: mpsc::SyncSender<bool>,
) {
    let mut stream = match PulseStream::open() {
        Ok(stream) => {
            info!("Audio output initialized via {PULSE_LIB_NAME} ({SAMPLE_RATE} Hz stereo)");
            output_active.store(true, Ordering::Relaxed);
            let _ = ready_tx.send(true);
            stream
        }
        Err(reason) => {
            warn!("PulseAudio unavailable ({reason}); running in silent fallback mode");
            output_active.store(false, Ordering::Relaxed);
            let _ = ready_tx.send(false);
            return;
        }
    };

    let sample_count = CHUNK_FRAMES * OUTPUT_CHANNELS as usize;
    let mut f32_buf = vec![0.0f32; sample_count];
    let mut i16_buf = vec![0i16; sample_count];

    // Prime the stream with two silence chunks to prevent DAC pop on startup.
    for _ in 0..2 {
        if stream.write_s16(&i16_buf).is_err() {
            return;
        }
    }

    while !stop_flag.load(Ordering::Relaxed) {
        if let Ok(mut guard) = mixer.lock() {
            guard.mix_frame(&mut f32_buf);
        } else {
            f32_buf.fill(0.0);
        }

        for (dst, &src) in i16_buf.iter_mut().zip(f32_buf.iter()) {
            let clamped = if src.is_finite() {
                src.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            *dst = (clamped * 32767.0).round() as i16;
        }

        if let Err(err) = stream.write_s16(&i16_buf) {
            warn!("PulseAudio write error ({err}); stopping audio output thread");
            break;
        }
    }

    output_active.store(false, Ordering::Relaxed);
}
