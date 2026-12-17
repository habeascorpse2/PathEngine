//! Procedural sound effects synthesizer populating the built-in sound bank at startup.

use std::f32::consts::TAU;

use crate::mixer::{AudioClipData, AudioMixer, SAMPLE_RATE};

/// Names of all built-in procedural audio clips generated at startup.
pub const BUILTIN_CLIP_NAMES: [&str; 19] = [
    "footstep_stone",
    "footstep_metal",
    "jump",
    "land",
    "char_switch",
    "physics_hit",
    "chime",
    "ambient_courtyard",
    "coin",
    "block_bump",
    "brick_break",
    "powerup_spawn",
    "powerup_get",
    "stomp",
    "fireball",
    "spring",
    "star_get",
    "hurt",
    "victory",
];

/// Registers all built-in procedural sound effects into `mixer`.
pub fn register_builtin_clips(mixer: &mut AudioMixer) {
    for clip in generate_builtin_clips() {
        mixer.register_clip(clip);
    }
}

/// Generates all built-in procedural sound effects at [`SAMPLE_RATE`] (44,100 Hz).
pub fn generate_builtin_clips() -> Vec<AudioClipData> {
    vec![
        synth_footstep_stone(),
        synth_footstep_metal(),
        synth_jump(),
        synth_land(),
        synth_char_switch(),
        synth_physics_hit(),
        synth_chime(),
        synth_ambient_courtyard(),
        synth_coin(),
        synth_block_bump(),
        synth_brick_break(),
        synth_powerup_spawn(),
        synth_powerup_get(),
        synth_stomp(),
        synth_fireball(),
        synth_spring(),
        synth_star_get(),
        synth_hurt(),
        synth_victory(),
    ]
}

/// Deterministic xorshift64 PRNG producing white noise in `[-1.0, 1.0]`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        // Map top 24 bits to [-1.0, 1.0].
        let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }
}

fn make_clip(name: &str, mut samples: Vec<f32>) -> AudioClipData {
    for s in &mut samples {
        *s = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    AudioClipData {
        name: name.to_string(),
        sample_rate: SAMPLE_RATE,
        samples_mono: samples,
    }
}

#[inline]
fn fade_in(t: f32, duration: f32) -> f32 {
    if duration <= 0.0 {
        1.0
    } else {
        (t / duration).clamp(0.0, 1.0)
    }
}

/// Short filtered noise + low thud (~90ms).
fn synth_footstep_stone() -> AudioClipData {
    let duration = 0.090;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut rng = Rng::new(0x570E_0001);
    let mut lp = 0.0f32;
    let mut hp_prev_in = 0.0f32;
    let mut hp_prev_out = 0.0f32;
    let mut phase = 0.0f32;
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let att = fade_in(t, 0.002);

        // Low body thud sweeping 145 Hz -> 52 Hz.
        let freq = 52.0 + 93.0 * (-t * 48.0).exp();
        phase += TAU * freq / SAMPLE_RATE as f32;
        let thud = phase.sin() * (-t * 40.0).exp() * 0.55;

        // Band-limited stone grit noise.
        let n = rng.next_f32();
        lp += 0.24 * (n - lp);
        let hp = 0.90 * (hp_prev_out + lp - hp_prev_in);
        hp_prev_in = lp;
        hp_prev_out = hp;
        let grit = hp * (-t * 45.0).exp() * 0.65;

        let tail = (1.0 - u).clamp(0.0, 1.0).powf(0.5);
        out.push((thud + grit) * att * tail);
    }

    make_clip("footstep_stone", out)
}

/// Metallic resonant ping + tap (~110ms).
fn synth_footstep_metal() -> AudioClipData {
    let duration = 0.110;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut rng = Rng::new(0xAE7A_0002);
    let mut lp = 0.0f32;
    let mut out = Vec::with_capacity(count);

    // Inharmonic modal partials characteristic of metal plate/grate contact.
    let partials = [
        (430.0f32, 0.28f32, 28.0f32),
        (715.0, 0.24, 32.0),
        (1180.0, 0.20, 38.0),
        (1890.0, 0.14, 46.0),
    ];

    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let att = fade_in(t, 0.001);

        let mut ping = 0.0f32;
        for &(freq, amp, decay) in &partials {
            ping += (TAU * freq * t).sin() * (-t * decay).exp() * amp;
        }

        // Crisp transient tap.
        let n = rng.next_f32();
        lp += 0.45 * (n - lp);
        let tap = lp * (-t * 140.0).exp() * 0.45;

        let tail = (1.0 - u).clamp(0.0, 1.0).powf(0.4);
        out.push((ping + tap) * att * tail);
    }

    make_clip("footstep_metal", out)
}

/// Upward whoosh/chirp (~160ms).
fn synth_jump() -> AudioClipData {
    let duration = 0.160;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut rng = Rng::new(0x10AF_0003);
    let mut lp = 0.0f32;
    let mut phase = 0.0f32;
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let env = (u * std::f32::consts::PI).sin().powf(0.75);

        // Upward pitch chirp 190 Hz -> 580 Hz.
        let freq = 190.0 + 390.0 * u.powf(1.3);
        phase += TAU * freq / SAMPLE_RATE as f32;
        let chirp = (phase.sin() + 0.25 * (2.0 * phase).sin()) * 0.35;

        // Air whoosh sweeping cutoff upward.
        let n = rng.next_f32();
        let alpha = 0.08 + 0.32 * u;
        lp += alpha * (n - lp);
        let whoosh = lp * 0.40;

        out.push((chirp + whoosh) * env);
    }

    make_clip("jump", out)
}

/// Bass thump + grit (~140ms).
fn synth_land() -> AudioClipData {
    let duration = 0.140;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut rng = Rng::new(0x1AAD_0004);
    let mut lp = 0.0f32;
    let mut phase = 0.0f32;
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let att = fade_in(t, 0.003);

        // Heavy sub-bass thump sweeping 115 Hz -> 40 Hz.
        let freq = 40.0 + 75.0 * (-t * 34.0).exp();
        phase += TAU * freq / SAMPLE_RATE as f32;
        let thump = phase.sin() * (-t * 24.0).exp() * 0.65;

        // Low-passed impact grit.
        let n = rng.next_f32();
        lp += 0.20 * (n - lp);
        let grit = lp * (-t * 38.0).exp() * 0.45;

        let tail = (1.0 - u).clamp(0.0, 1.0).powf(0.5);
        out.push((thump + grit) * att * tail);
    }

    make_clip("land", out)
}

/// Shimmering two-tone harmonic sweep (~280ms).
fn synth_char_switch() -> AudioClipData {
    let duration = 0.280;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut phase_a = 0.0f32;
    let mut phase_b = 0.0f32;
    let mut phase_shimmer = 0.0f32;
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let att = fade_in(t, 0.008);

        // Two-tone harmonic interval rising from A4/E5 toward D5/A5.
        let base_freq = if u < 0.42 {
            440.0 + 60.0 * (u / 0.42)
        } else {
            587.33 + 80.0 * ((u - 0.42) / 0.58)
        };
        let fifth_freq = base_freq * 1.5;
        let shimmer_freq = base_freq * 2.01;

        phase_a += TAU * base_freq / SAMPLE_RATE as f32;
        phase_b += TAU * fifth_freq / SAMPLE_RATE as f32;
        phase_shimmer += TAU * shimmer_freq / SAMPLE_RATE as f32;

        let env = (1.0 - u).powf(1.2) * (1.0 + 0.18 * (TAU * 18.0 * t).sin());
        let s = (phase_a.sin() * 0.40 + phase_b.sin() * 0.30 + phase_shimmer.sin() * 0.20)
            * att
            * env;
        out.push(s);
    }

    make_clip("char_switch", out)
}

/// Impact transient (~120ms).
fn synth_physics_hit() -> AudioClipData {
    let duration = 0.120;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut rng = Rng::new(0x4170_0006);
    let mut lp = 0.0f32;
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let att = fade_in(t, 0.001);

        // Dual resonant body knock + sharp click transient.
        let body = (TAU * 195.0 * t).sin() * (-t * 36.0).exp() * 0.45
            + (TAU * 330.0 * t).sin() * (-t * 48.0).exp() * 0.30;

        let n = rng.next_f32();
        lp += 0.35 * (n - lp);
        let crack = lp * (-t * 95.0).exp() * 0.55;

        let tail = (1.0 - u).clamp(0.0, 1.0).powf(0.4);
        out.push((body + crack) * att * tail);
    }

    make_clip("physics_hit", out)
}

/// Crystalline bell chord (~650ms).
fn synth_chime() -> AudioClipData {
    let duration = 0.650;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut out = Vec::with_capacity(count);

    // Bright C-major9-ish crystalline bell voices with subtle overtone partials.
    let voices = [
        (523.25f32, 0.26f32, 4.8f32),  // C5
        (659.25, 0.22, 5.2),           // E5
        (783.99, 0.20, 5.5),           // G5
        (1046.50, 0.16, 6.5),          // C6
        (1318.51, 0.10, 7.5),          // E6
        (1567.98 * 1.003, 0.08, 8.5),  // G6 slight detune shimmer
    ];

    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let att = fade_in(t, 0.004);
        let tail = (1.0 - u).clamp(0.0, 1.0).powf(0.6);

        let mut sum = 0.0f32;
        for &(freq, amp, decay) in &voices {
            let env = (-t * decay).exp();
            // Bell fundamental + faint 2.756x partial during initial strike.
            let overtone = (TAU * freq * 2.756 * t).sin() * (-t * 18.0).exp() * 0.18;
            sum += ((TAU * freq * t).sin() + overtone) * amp * env;
        }

        out.push(sum * att * tail);
    }

    make_clip("chime", out)
}

/// Seamless loopable 3-second gentle breeze + warm subtle harmonic pad.
fn synth_ambient_courtyard() -> AudioClipData {
    let duration_secs = 3usize;
    let count = SAMPLE_RATE as usize * duration_secs;
    let mut rng = Rng::new(0xC0A7_0008);

    // Generate raw white noise and circularly filter it twice so the IIR state at
    // sample 0 matches sample `count - 1` seamlessly across the loop boundary.
    let raw_noise: Vec<f32> = (0..count).map(|_| rng.next_f32()).collect();
    let mut breeze = vec![0.0f32; count];
    let mut lp_slow = 0.0f32;
    let mut lp_mid = 0.0f32;
    for pass in 0..2 {
        for (i, &n) in raw_noise.iter().enumerate() {
            lp_slow += 0.008 * (n - lp_slow);
            lp_mid += 0.022 * (n - lp_mid);
            if pass == 1 {
                // Gentle wind swell modulated at exact integer cycles per 3 seconds.
                let lfo = 0.65 + 0.35 * (TAU * (i as f32) / (count as f32)).sin();
                breeze[i] = (lp_mid - lp_slow * 0.6) * lfo * 0.045;
            }
        }
    }

    // Warm subtle harmonic pad using exact integer cycle counts over 3 seconds
    // so phase(0) == phase(count) mod 2*pi for zero-click looping.
    // Frequencies: 110 Hz (330 cycles), 165 Hz (495 cycles), 220 Hz (660 cycles),
    // ~277.33 Hz (832 cycles, warm major-ish third).
    let pad_cycles = [
        (330.0f32, 0.032f32),
        (495.0, 0.024),
        (660.0, 0.018),
        (832.0, 0.012),
    ];

    let mut out = Vec::with_capacity(count);
    for (i, &wind) in breeze.iter().enumerate() {
        let phase_unit = (i as f32) / (count as f32);
        let pad_swell = 0.80 + 0.20 * (TAU * 2.0 * phase_unit).cos();
        let mut pad = 0.0f32;
        for &(cycles, amp) in &pad_cycles {
            pad += (TAU * cycles * phase_unit).sin() * amp;
        }
        out.push(wind + pad * pad_swell);
    }

    make_clip("ambient_courtyard", out)
}

/// Crisp B5 -> E6 rising coin chime (~260ms).
fn synth_coin() -> AudioClipData {
    let duration = 0.260;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut out = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let freq = if t < 0.075 { 987.77 } else { 1318.51 }; // B5 -> E6
        phase += TAU * freq / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.002) * (-(t - if t < 0.075 { 0.0 } else { 0.075 }) * 14.0).exp();
        let s = (phase.sin() * 0.42 + (phase * 2.0).sin() * 0.12) * env;
        out.push(s);
    }
    make_clip("coin", out)
}

/// Hollow woody block bump (~110ms).
fn synth_block_bump() -> AudioClipData {
    let duration = 0.110;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let freq = 185.0 - 70.0 * (t / duration);
        let env = fade_in(t, 0.002) * (-t * 28.0).exp();
        out.push((TAU * freq * t).sin() * 0.55 * env);
    }
    make_clip("block_bump", out)
}

/// Crunchy brick shatter (~180ms).
fn synth_brick_break() -> AudioClipData {
    let duration = 0.180;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut rng = Rng::new(0xB1C4_0001);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.002) * (-t * 20.0).exp();
        let crunch = rng.next_f32() * 0.45 + (TAU * 130.0 * t).sin() * 0.25;
        out.push(crunch * env);
    }
    make_clip("brick_break", out)
}

/// Rising sprout arpeggio when a power-up emerges from a block (~340ms).
fn synth_powerup_spawn() -> AudioClipData {
    let duration = 0.340;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let notes = [392.0f32, 493.88, 587.33, 783.99]; // G4 B4 D5 G5
    let mut out = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let idx = ((t / duration) * notes.len() as f32).min(3.0) as usize;
        phase += TAU * notes[idx] / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.005) * (1.0 - t / duration).clamp(0.0, 1.0);
        out.push((phase.sin() * 0.35 + (phase * 2.0).sin() * 0.1) * env);
    }
    make_clip("powerup_spawn", out)
}

/// Ascending major fanfare when collecting a power-up (~420ms).
fn synth_powerup_get() -> AudioClipData {
    let duration = 0.420;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let notes = [523.25f32, 659.25, 783.99, 1046.50, 1318.51];
    let mut out = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let idx = ((t / duration) * notes.len() as f32).min(4.0) as usize;
        phase += TAU * notes[idx] / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.004) * (-t * 2.8).exp();
        out.push((phase.sin() * 0.4 + (phase * 1.5).sin() * 0.12) * env);
    }
    make_clip("powerup_get", out)
}

/// Bouncy enemy stomp squish-pop (~140ms).
fn synth_stomp() -> AudioClipData {
    let duration = 0.140;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut out = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let freq = 260.0 - 150.0 * u + if u > 0.45 { 240.0 * (u - 0.45) } else { 0.0 };
        phase += TAU * freq / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.002) * (-t * 19.0).exp();
        out.push(phase.sin() * 0.55 * env);
    }
    make_clip("stomp", out)
}

/// Fireball launch whoosh-pop (~150ms).
fn synth_fireball() -> AudioClipData {
    let duration = 0.150;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut rng = Rng::new(0xF1AE_0007);
    let mut out = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let freq = 620.0 - 380.0 * (t / duration);
        phase += TAU * freq / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.002) * (-t * 22.0).exp();
        out.push((phase.sin() * 0.42 + rng.next_f32() * 0.18) * env);
    }
    make_clip("fireball", out)
}

/// Boing spring launch sweep (~280ms).
fn synth_spring() -> AudioClipData {
    let duration = 0.280;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut out = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let freq = 220.0 + 480.0 * u + 45.0 * (TAU * 18.0 * t).sin();
        phase += TAU * freq / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.004) * (1.0 - u).clamp(0.0, 1.0).powf(0.5);
        out.push(phase.sin() * 0.48 * env);
    }
    make_clip("spring", out)
}

/// Sparkling green star emerald chord (~550ms).
fn synth_star_get() -> AudioClipData {
    let duration = 0.550;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let voices = [587.33f32, 739.99, 880.0, 1174.66, 1479.98];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.005) * (-t * 4.2).exp();
        let mut s = 0.0f32;
        for (vi, &f) in voices.iter().enumerate() {
            let delay = vi as f32 * 0.045;
            if t >= delay {
                s += (TAU * f * (t - delay)).sin() * 0.18;
            }
        }
        out.push(s * env);
    }
    make_clip("star_get", out)
}

/// Descending power-down hurt sweep (~320ms).
fn synth_hurt() -> AudioClipData {
    let duration = 0.320;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let mut out = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let u = t / duration;
        let freq = 520.0 * (-u * 1.4).exp() + 110.0;
        phase += TAU * freq / SAMPLE_RATE as f32;
        let env = fade_in(t, 0.004) * (1.0 - u).clamp(0.0, 1.0);
        out.push((phase.sin() * 0.35 + (phase * 0.5).sin() * 0.2) * env);
    }
    make_clip("hurt", out)
}

/// Celebratory flagpole victory fanfare (~950ms).
fn synth_victory() -> AudioClipData {
    let duration = 0.950;
    let count = (SAMPLE_RATE as f32 * duration) as usize;
    let notes = [
        (0.00f32, 0.13, 523.25f32),
        (0.13, 0.26, 659.25),
        (0.26, 0.39, 783.99),
        (0.39, 0.54, 1046.50),
        (0.54, 0.68, 783.99),
        (0.68, 0.95, 1046.50),
    ];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = i as f32 / SAMPLE_RATE as f32;
        let mut s = 0.0f32;
        for &(t0, t1, freq) in &notes {
            if t >= t0 && t < t1 {
                let local = t - t0;
                let len = (t1 - t0).max(0.01);
                let env = fade_in(local, 0.005) * (1.0 - local / len).clamp(0.0, 1.0).powf(0.4);
                s += ((TAU * freq * local).sin() * 0.35
                    + (TAU * freq * 1.5 * local).sin() * 0.10)
                    * env;
            }
        }
        out.push(s);
    }
    make_clip("victory", out)
}
