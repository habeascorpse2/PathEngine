//! Spatial audio engine for PathGame with procedural SFX synthesis, WAV loading,
//! 2D/3D software stereo mixing at 44,100 Hz, and dynamic `libpulse-simple.so.0` output.

pub mod mixer;
pub mod pulse_backend;
pub mod synth;
pub mod wav;

pub use engine_core;
pub use mixer::{
    compute_spatial_gains, AudioClipData, AudioMixer, ListenerState, PlayingVoice, SAMPLE_RATE,
};
pub use pulse_backend::AudioEngine;
pub use synth::{generate_builtin_clips, register_builtin_clips, BUILTIN_CLIP_NAMES};
pub use wav::{load_wav, parse_wav_bytes};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use scene::{AudioComp, SceneGraph};

    #[test]
    fn procedural_synth_clips_exist_non_silent_finite_and_bounded() {
        let clips = generate_builtin_clips();
        assert_eq!(clips.len(), BUILTIN_CLIP_NAMES.len());

        for expected in BUILTIN_CLIP_NAMES {
            let clip = clips
                .iter()
                .find(|c| c.name == expected)
                .unwrap_or_else(|| panic!("Missing procedural clip '{expected}'"));

            assert_eq!(clip.sample_rate, SAMPLE_RATE);
            assert!(
                !clip.samples_mono.is_empty(),
                "Clip '{expected}' must not be empty"
            );

            let mut max_abs = 0.0f32;
            for &s in &clip.samples_mono {
                assert!(s.is_finite(), "Clip '{expected}' produced non-finite sample");
                assert!(
                    (-1.0..=1.0).contains(&s),
                    "Clip '{expected}' sample {s} out of [-1.0, 1.0]"
                );
                max_abs = max_abs.max(s.abs());
            }

            assert!(
                max_abs > 1e-3,
                "Clip '{expected}' appears silent (max_abs={max_abs})"
            );
        }

        // Verify ambient_courtyard is 3 seconds and loops without a large discontinuity.
        let courtyard = clips
            .iter()
            .find(|c| c.name == "ambient_courtyard")
            .unwrap();
        assert_eq!(courtyard.samples_mono.len(), SAMPLE_RATE as usize * 3);
        let seam_diff =
            (courtyard.samples_mono.first().unwrap() - courtyard.samples_mono.last().unwrap()).abs();
        assert!(
            seam_diff < 0.05,
            "ambient_courtyard loop seam discontinuity too large: {seam_diff}"
        );
    }

    fn build_pcm16_wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let byte_rate = sample_rate * channels as u32 * 2;
        let block_align = channels * 2;
        let riff_size = 36 + data_len;

        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");

        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn parse_wav_bytes_decodes_pcm_16bit_mono_and_stereo() {
        let mono_pcm = [0i16, 16384, -16384, 32767, -32768];
        let wav_bytes = build_pcm16_wav(48_000, 1, &mono_pcm);

        let clip = parse_wav_bytes(&wav_bytes, "test_mono").expect("valid mono WAV");
        assert_eq!(clip.name, "test_mono");
        assert_eq!(clip.sample_rate, 48_000);
        assert_eq!(clip.samples_mono.len(), mono_pcm.len());
        assert!((clip.samples_mono[0] - 0.0).abs() < 1e-6);
        assert!((clip.samples_mono[1] - 0.5).abs() < 1e-4);
        assert!((clip.samples_mono[2] + 0.5).abs() < 1e-4);
        assert!((clip.samples_mono[3] - 1.0).abs() < 1e-4);
        assert!((clip.samples_mono[4] + 1.0).abs() < 1e-6);

        // Stereo downmix check: L = +16384 (+0.5), R = 0 -> mono = +0.25.
        let stereo_pcm = [16384i16, 0i16, -16384i16, 16384i16];
        let stereo_wav = build_pcm16_wav(44_100, 2, &stereo_pcm);
        let stereo_clip = parse_wav_bytes(&stereo_wav, "test_stereo").expect("valid stereo WAV");
        assert_eq!(stereo_clip.sample_rate, 44_100);
        assert_eq!(stereo_clip.samples_mono.len(), 2);
        assert!((stereo_clip.samples_mono[0] - 0.25).abs() < 1e-4);
        assert!((stereo_clip.samples_mono[1] - 0.0).abs() < 1e-4);
    }

    #[test]
    fn parse_wav_bytes_decodes_ieee_float_32bit() {
        let samples = [0.25f32, -0.75f32, 0.5f32, -0.5f32];
        let data_len = (samples.len() * 4) as u32;
        let riff_size = 36 + data_len;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
        bytes.extend_from_slice(&2u16.to_le_bytes()); // stereo
        bytes.extend_from_slice(&44_100u32.to_le_bytes());
        bytes.extend_from_slice(&(44_100u32 * 8).to_le_bytes());
        bytes.extend_from_slice(&8u16.to_le_bytes());
        bytes.extend_from_slice(&32u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let clip = parse_wav_bytes(&bytes, "float_stereo").expect("valid IEEE float WAV");
        assert_eq!(clip.sample_rate, 44_100);
        assert_eq!(clip.samples_mono.len(), 2);
        assert!((clip.samples_mono[0] - (-0.25)).abs() < 1e-6);
        assert!((clip.samples_mono[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn pulse_backend_initializes_or_degrades_cleanly() {
        let engine = AudioEngine::new(true);
        let mut buf = vec![0.0f32; 512 * 2];
        engine.play_2d("jump", 0.2, 1.0, false);
        engine.mix_frame(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn compute_spatial_gains_pans_left_right_and_attenuates_distance() {
        let listener = ListenerState {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            right: Vec3::X,
        };

        // Source on listener's left (-X)
        let (left_l, left_r) =
            compute_spatial_gains(&listener, Vec3::new(-3.0, 0.0, 0.0), 1.0, 20.0);
        assert!(
            left_l > left_r,
            "Expected left gain ({left_l}) > right gain ({left_r}) for source on left"
        );

        // Source on listener's right (+X)
        let (right_l, right_r) =
            compute_spatial_gains(&listener, Vec3::new(3.0, 0.0, 0.0), 1.0, 20.0);
        assert!(
            right_r > right_l,
            "Expected right gain ({right_r}) > left gain ({right_l}) for source on right"
        );

        // Distance attenuation: closer source is louder than farther source.
        let (near_l, near_r) =
            compute_spatial_gains(&listener, Vec3::new(0.0, 0.0, -2.0), 1.0, 20.0);
        let (far_l, far_r) =
            compute_spatial_gains(&listener, Vec3::new(0.0, 0.0, -10.0), 1.0, 20.0);
        let near_energy = near_l * near_l + near_r * near_r;
        let far_energy = far_l * far_l + far_r * far_r;
        assert!(
            near_energy > far_energy,
            "Expected near energy ({near_energy}) > far energy ({far_energy})"
        );

        // Beyond max_distance -> zero gain.
        let (beyond_l, beyond_r) =
            compute_spatial_gains(&listener, Vec3::new(0.0, 0.0, -25.0), 1.0, 20.0);
        assert_eq!(beyond_l, 0.0);
        assert_eq!(beyond_r, 0.0);
    }

    #[test]
    fn headless_audio_engine_mixes_2d_3d_and_scene_without_panic() {
        let engine = AudioEngine::new(false);
        assert!(!engine.is_output_active());

        let clips = engine.available_clips();
        for expected in BUILTIN_CLIP_NAMES {
            assert!(clips.iter().any(|c| c == expected));
        }

        engine.set_listener(ListenerState {
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            right: Vec3::X,
        });

        assert!(engine.play_2d("chime", 0.8, 1.0, false).is_some());
        assert!(engine
            .play_3d("footstep_metal", Vec3::new(2.0, 0.0, -1.0), 0.9, 1.1, false, 1.0, 20.0)
            .is_some());
        assert_eq!(engine.active_voice_count(), 2);

        let mut out_stereo = vec![0.0f32; 512 * 2];
        engine.mix_frame(&mut out_stereo);

        let energy: f32 = out_stereo.iter().map(|s| s * s).sum();
        assert!(energy > 0.0, "Mixed stereo output should be non-silent");
        assert!(out_stereo
            .iter()
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));

        // Muting produces silence.
        engine.set_muted(true);
        assert!(engine.is_muted());
        engine.mix_frame(&mut out_stereo);
        assert!(out_stereo.iter().all(|&s| s == 0.0));
        engine.set_muted(false);

        // Master volume adjustment.
        engine.set_master_volume(0.5);
        assert!((engine.master_volume() - 0.5).abs() < 1e-6);

        // SceneGraph synchronization with AudioComp.
        engine.stop_all();
        assert_eq!(engine.active_voice_count(), 0);

        let mut scene = SceneGraph::new();
        let node_id = scene.create_node("CourtyardAmbient", None);
        if let Some(node) = scene.get_mut(node_id) {
            node.local_transform.position = Vec3::new(-4.0, 0.0, 0.0);
            node.audio = Some(AudioComp {
                clip_name: "ambient_courtyard".to_string(),
                volume: 0.7,
                pitch: 1.0,
                looping: true,
                spatial_3d: true,
                min_distance: 1.0,
                max_distance: 30.0,
                playing: true,
            });
        }
        scene.propagate_transforms();

        engine.sync_scene(&scene);
        assert_eq!(engine.active_voice_count(), 1);
        engine.mix_frame(&mut out_stereo);
        let left_energy: f32 = out_stereo.iter().step_by(2).map(|s| s * s).sum();
        let right_energy: f32 = out_stereo.iter().skip(1).step_by(2).map(|s| s * s).sum();
        assert!(left_energy > right_energy);

        engine.stop_all();
        assert_eq!(engine.active_voice_count(), 0);
    }
}
