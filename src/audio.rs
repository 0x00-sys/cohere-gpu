use std::fs::File;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::{Error, Result};
use crate::model::MelConfig;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Decode wav, flac, mp3, ogg, or m4a/aac into 16 kHz mono float samples in [-1, 1).
pub fn read_audio(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| Error::Audio(format!("failed to probe {}: {e}", path.display())))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| Error::Audio(format!("no audio track in {}", path.display())))?;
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

/// Split long audio at quietest energy windows near each max_clip_s boundary, matching Cohere's feature extractor.
pub fn split_audio<'a>(audio: &'a [f32], cfg: &MelConfig) -> Vec<&'a [f32]> {
    let limit = ((cfg.max_clip_s - cfg.overlap_s) * TARGET_SAMPLE_RATE as f64) as usize;
    if audio.len() <= limit {
        return vec![audio];
    }
    let chunk = (cfg.max_clip_s * TARGET_SAMPLE_RATE as f64).round() as usize;
    let context = (cfg.overlap_s * TARGET_SAMPLE_RATE as f64).round() as usize;
    let win = cfg.min_energy_window;
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < audio.len() {
        if idx + chunk >= audio.len() {
            out.push(&audio[idx..]);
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
        out.push(&audio[idx..split]);
        idx = split;
    }
    out
}
