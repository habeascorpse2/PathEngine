//! Minimal RIFF/WAVE parser supporting PCM 16-bit and IEEE float 32-bit mono/stereo WAV files.

use std::path::Path;

use crate::mixer::AudioClipData;

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

#[derive(Debug, Clone, Copy)]
struct WavFormat {
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
}

/// Loads a WAV file from disk and parses it into a mono [`AudioClipData`].
pub fn load_wav(path: &Path, name: &str) -> Result<AudioClipData, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read WAV '{}': {e}", path.display()))?;
    parse_wav_bytes(&bytes, name)
}

/// Parses an in-memory RIFF/WAVE byte slice into a mono [`AudioClipData`].
///
/// Supports PCM 16-bit (`format == 1`) and IEEE float 32-bit (`format == 3`) in mono or stereo.
/// Stereo streams are downmixed to mono by averaging left and right channels.
pub fn parse_wav_bytes(bytes: &[u8], name: &str) -> Result<AudioClipData, String> {
    if bytes.len() < 12 {
        return Err("WAV data too short for RIFF header".to_string());
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Invalid WAV header (expected RIFF/WAVE)".to_string());
    }

    let mut fmt: Option<WavFormat> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or_else(|| "WAV chunk size overflow".to_string())?;
        if payload_end > bytes.len() {
            return Err("WAV chunk extends past end of buffer".to_string());
        }

        let payload = &bytes[payload_start..payload_end];
        if chunk_id == b"fmt " {
            fmt = Some(parse_fmt_chunk(payload)?);
        } else if chunk_id == b"data" && data_slice.is_none() {
            data_slice = Some(payload);
        }

        // RIFF chunks are padded to 16-bit word boundaries.
        offset = payload_end + (chunk_size & 1);
    }

    let fmt = fmt.ok_or_else(|| "Missing 'fmt ' chunk in WAV".to_string())?;
    let data = data_slice.ok_or_else(|| "Missing 'data' chunk in WAV".to_string())?;

    if fmt.sample_rate == 0 {
        return Err("WAV sample rate must be non-zero".to_string());
    }
    if fmt.channels != 1 && fmt.channels != 2 {
        return Err(format!(
            "Unsupported WAV channel count {} (expected 1 or 2)",
            fmt.channels
        ));
    }

    let samples_mono = match (fmt.audio_format, fmt.bits_per_sample) {
        (WAVE_FORMAT_PCM, 16) => decode_pcm_s16le(data, fmt.channels as usize)?,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => decode_ieee_f32le(data, fmt.channels as usize)?,
        (fmt_code, bits) => {
            return Err(format!(
                "Unsupported WAV format (format={fmt_code}, bits_per_sample={bits}; expected PCM 16-bit or IEEE float 32-bit)"
            ));
        }
    };

    Ok(AudioClipData {
        name: name.to_string(),
        sample_rate: fmt.sample_rate,
        samples_mono,
    })
}

fn parse_fmt_chunk(payload: &[u8]) -> Result<WavFormat, String> {
    if payload.len() < 16 {
        return Err("WAV 'fmt ' chunk too short".to_string());
    }

    let mut audio_format = u16::from_le_bytes([payload[0], payload[1]]);
    let channels = u16::from_le_bytes([payload[2], payload[3]]);
    let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

    if audio_format == WAVE_FORMAT_EXTENSIBLE {
        if payload.len() < 40 {
            return Err("WAV extensible 'fmt ' chunk too short".to_string());
        }
        // SubFormat GUID starts at byte 24; first two bytes encode the underlying format tag.
        audio_format = u16::from_le_bytes([payload[24], payload[25]]);
    }

    Ok(WavFormat {
        audio_format,
        channels,
        sample_rate,
        bits_per_sample,
    })
}

fn decode_pcm_s16le(data: &[u8], channels: usize) -> Result<Vec<f32>, String> {
    let frame_bytes = 2 * channels;
    let frame_count = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(frame_count);

    for frame in data.chunks_exact(frame_bytes) {
        if channels == 1 {
            let s = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
            out.push(s.clamp(-1.0, 1.0));
        } else {
            let l = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
            let r = i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0;
            out.push(((l + r) * 0.5).clamp(-1.0, 1.0));
        }
    }

    Ok(out)
}

fn decode_ieee_f32le(data: &[u8], channels: usize) -> Result<Vec<f32>, String> {
    let frame_bytes = 4 * channels;
    let frame_count = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(frame_count);

    for frame in data.chunks_exact(frame_bytes) {
        if channels == 1 {
            let s = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
            out.push(if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            });
        } else {
            let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
            let r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
            let l = if l.is_finite() { l } else { 0.0 };
            let r = if r.is_finite() { r } else { 0.0 };
            out.push(((l + r) * 0.5).clamp(-1.0, 1.0));
        }
    }

    Ok(out)
}
