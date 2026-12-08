use std::fs::File;
use std::io::Cursor;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::{Error, Result};
use crate::model::MelConfig;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Peak amplitude threshold corresponding to -60 dBFS (10^(-60/20)).
pub const SILENCE_PEAK_THRESHOLD: f32 = 1e-3;

/// Returns true if the audio slice is empty or its peak amplitude is below -60 dBFS.
pub fn is_silent(samples: &[f32]) -> bool {
    if samples.is_empty() {
        return true;
    }
    let mut peak = 0.0f32;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    peak < SILENCE_PEAK_THRESHOLD
}

/// Decode wav, flac, mp3, ogg, or m4a/aac from disk into 16 kHz mono float samples in [-1, 1).
pub fn read_audio(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let ext = path.extension().and_then(|e| e.to_str());
    if matches!(ext.map(|s| s.to_ascii_lowercase()).as_deref(), Some("pcm" | "raw")) {
        let bytes = std::fs::read(path)?;
        return Ok(decode_pcm_s16le(&bytes));
    }
    let file = File::open(path)?;
    decode_media_source(Box::new(file), ext, &path.display().to_string())
}

/// Decode audio bytes in memory (wav, flac, mp3, ogg, m4a/aac, or raw s16le 16 kHz pcm)
/// into 16 kHz mono float samples in [-1, 1).
pub fn read_audio_bytes(
    bytes: Vec<u8>,
    filename_or_ext: Option<&str>,
    content_type: Option<&str>,
) -> Result<Vec<f32>> {
    if bytes.is_empty() {
        return Err(Error::Audio("empty audio payload".into()));
    }
    let ext = extract_extension(filename_or_ext)
        .or_else(|| ext_from_content_type(content_type))
        .or_else(|| sniff_extension(&bytes));

    if matches!(ext, Some("pcm" | "raw")) {
        return Ok(decode_pcm_s16le(&bytes));
    }

    let label = filename_or_ext.unwrap_or("uploaded audio");
    decode_media_source(Box::new(Cursor::new(bytes)), ext, label)
}

fn decode_pcm_s16le(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut out = Vec::with_capacity(n);
    for pair in bytes.chunks_exact(2) {
        let s = i16::from_le_bytes([pair[0], pair[1]]);
        out.push(s as f32 / 32768.0);
    }
    out
}

fn extract_extension(filename_or_ext: Option<&str>) -> Option<&str> {
    let s = filename_or_ext?.trim();
    if s.is_empty() {
        return None;
    }
    let ext = match s.rsplit_once('.') {
        Some((_, e)) => e,
        None => s,
    };
    match ext.to_ascii_lowercase().as_str() {
        "wav" | "wave" => Some("wav"),
        "flac" => Some("flac"),
        "mp3" => Some("mp3"),
        "ogg" | "oga" => Some("ogg"),
        "m4a" | "mp4" | "aac" => Some("m4a"),
        "pcm" => Some("pcm"),
        "raw" => Some("raw"),
        _ => None,
    }
}

fn ext_from_content_type(ct: Option<&str>) -> Option<&'static str> {
    let ct = ct?.split(';').next()?.trim().to_ascii_lowercase();
    match ct.as_str() {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => Some("wav"),
        "audio/flac" | "audio/x-flac" => Some("flac"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/ogg" | "application/ogg" => Some("ogg"),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" | "audio/aac" => Some("m4a"),
        "audio/pcm" | "audio/l16" => Some("pcm"),
        _ => None,
    }
}

fn sniff_extension(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Some("wav");
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        return Some("flac");
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        return Some("ogg");
    }
    if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
        return Some("mp3");
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0 {
        return Some("mp3");
    }
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        return Some("m4a");
    }
    None
}

fn decode_media_source(
    source: Box<dyn MediaSource>,
    ext_hint: Option<&str>,
    label: &str,
) -> Result<Vec<f32>> {
    let mss = MediaSourceStream::new(source, Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = ext_hint {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| Error::Audio(format!("failed to probe {label}: {e}")))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| Error::Audio(format!("no audio track in {label}")))?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| Error::Audio("unknown sample rate".into()))?;
    let channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(1);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| Error::Audio(format!("unsupported codec: {e}")))?;

    let mut mono = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(Error::Audio(format!("read error: {e}"))),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(Error::Audio(format!("decode error: {e}"))),
        };
        let spec = *decoded.spec();
        let ch = spec.channels.count().max(channels);
        let frames = decoded.frames();
        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if buf.capacity() < frames * ch {
            *buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        buf.copy_interleaved_ref(decoded);
        let samples = buf.samples();
        if ch == 1 {
            mono.extend_from_slice(samples);
        } else {
            let inv = 1.0 / ch as f32;
            for frame in samples.chunks_exact(ch) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * inv);
            }
        }
    }

    if sample_rate == TARGET_SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, sample_rate, TARGET_SAMPLE_RATE))
    }
}

fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() {
        return Vec::new();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input[idx.min(input.len() - 1)];
        let b = input[(idx + 1).min(input.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub struct AudioChunk<'a> {
    pub samples: &'a [f32],
    pub start_sample: usize,
}

/// Find the quietest energy window in the middle 50% of a slice for recovery splitting.
pub fn find_quiet_split(samples: &[f32], window: usize) -> usize {
    let n = samples.len();
    if n <= 2 {
        return n / 2;
    }
    let start = n / 4;
    let end = (n * 3) / 4;
    let win = window.max(1);
    if end <= start + win {
        return n / 2;
    }
    let mut best = f32::INFINITY;
    let mut split = n / 2;
    let mut i = start;
    while i + win <= end {
        let mut e = 0.0f32;
        for &v in &samples[i..i + win] {
            e += v * v;
        }
        if e < best {
            best = e;
            split = i + win / 2;
        }
        i += win;
    }
    split.clamp(1, n - 1)
}

/// Split long audio at quietest energy windows near each max_clip_s boundary, preserving sample offsets.
pub fn split_audio_chunks<'a>(audio: &'a [f32], cfg: &MelConfig) -> Vec<AudioChunk<'a>> {
    let limit = ((cfg.max_clip_s - cfg.overlap_s) * TARGET_SAMPLE_RATE as f64) as usize;
    if audio.len() <= limit {
        return vec![AudioChunk {
            samples: audio,
            start_sample: 0,
        }];
    }
    let chunk = (cfg.max_clip_s * TARGET_SAMPLE_RATE as f64).round() as usize;
    let context = (cfg.overlap_s * TARGET_SAMPLE_RATE as f64).round() as usize;
    let win = cfg.min_energy_window;
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < audio.len() {
        if idx + chunk >= audio.len() {
            out.push(AudioChunk {
                samples: &audio[idx..],
                start_sample: idx,
            });
            break;
        }
        let start = (idx + chunk).saturating_sub(context).max(idx);
        let end = (idx + chunk).min(audio.len());
        let mut split = idx + chunk;
        if end > start {
            if end - start <= win {
                split = (start + end) / 2;
            } else {
                let mut best = f32::INFINITY;
                split = start;
                let mut i = 0usize;
                while i < end - start - win {
                    let mut e = 0.0f32;
                    for j in 0..win {
                        let v = audio[start + i + j];
                        e += v * v;
                    }
                    e = (e / win as f32).sqrt();
                    if e < best {
                        best = e;
                        split = start + i;
                    }
                    i += win;
                }
            }
        }
        split = split.max(idx + 1).min(audio.len());
        out.push(AudioChunk {
            samples: &audio[idx..split],
            start_sample: idx,
        });
        idx = split;
    }
    out
}

/// Split long audio at quietest energy windows near each max_clip_s boundary, matching Cohere's feature extractor.
pub fn split_audio<'a>(audio: &'a [f32], cfg: &MelConfig) -> Vec<&'a [f32]> {
    split_audio_chunks(audio, cfg).into_iter().map(|c| c.samples).collect()
}
