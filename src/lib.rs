pub mod audio;
pub mod backend;
pub mod error;
pub mod model;
pub mod server;
pub mod tokenizer;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::audio::{find_quiet_split, is_silent, split_audio_chunks, AudioChunk, TARGET_SAMPLE_RATE};
use crate::backend::common::QuantMode;
use crate::backend::{create_backend, Backend, BackendKind, ChunkTiming, DeviceInfo};
use crate::error::Result;
use crate::model::Model;
use crate::tokenizer::Detokenizer;

/// Minimum chunk length (8 s) eligible for halving during loop recovery (each half >= 4 s).
const MIN_RECOVERY_SAMPLES: usize = 8 * TARGET_SAMPLE_RATE as usize;
const MAX_RECOVERY_DEPTH: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscribeMode {
    Clean,
    Verbatim,
}

impl TranscribeMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Verbatim => "verbatim",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub backend: BackendKind,
    pub quant: QuantMode,
    pub device_index: Option<usize>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            backend: BackendKind::Auto,
            quant: QuantMode::Int4,
            device_index: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    pub mode: TranscribeMode,
    pub language: String,
    pub silence_gate: bool,
    pub loop_recovery: bool,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            mode: TranscribeMode::Clean,
            language: "en".into(),
            silence_gate: true,
            loop_recovery: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TranscriptSegment {
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct TranscribeResult {
    pub text: String,
    pub token_ids: Vec<i32>,
    pub timing: ChunkTiming,
    pub duration_s: f64,
    pub language: String,
    pub segments: Vec<TranscriptSegment>,
}

/// Detect greedy repetition loops or decode-cap exhaustion without EOS.
pub fn has_repetition_loop(ids: &[i32], max_tokens: usize, eos: i32) -> bool {
    let trimmed = if ids.last() == Some(&eos) {
        &ids[..ids.len() - 1]
    } else {
        if max_tokens > 0 && ids.len() >= max_tokens {
            return true;
        }
        ids
    };
    let n = trimmed.len();
    if n < 8 {
        return false;
    }

    // Consecutive identical n-gram repetition check (phrase length 1..=24)
    let max_p = 24.min(n / 4);
    for p in 1..=max_p {
        let min_reps = match p {
            1 => 8,
            2..=3 => 6,
            _ => 4,
        };
        let mut run = 1usize;
        let mut i = p;
        while i + p <= n {
            if trimmed[i..i + p] == trimmed[i - p..i] {
                run += 1;
                if run >= min_reps {
                    return true;
                }
                i += p;
            } else {
                run = 1;
                i += 1;
            }
        }
    }

    // Dominant n-gram check over the tail half for oscillating phrase loops
    if n >= 40 {
        let tail = &trimmed[n / 2..];
        let m = tail.len();
        for p in [4usize, 6, 8, 12] {
            if m < p * 4 {
                continue;
            }
            let mut counts: HashMap<&[i32], usize> = HashMap::new();
            let mut best = 0usize;
            for win in tail.windows(p) {
                let c = counts.entry(win).or_insert(0);
                *c += 1;
                if *c > best {
                    best = *c;
                }
            }
            // Non-overlapping coverage upper bound: best * p >= 45% of tail tokens
            if best >= 4 && best * p * 100 >= m * 45 {
                return true;
            }
        }
    }

    false
}

fn join_chunk_texts(parts: &[String], language: &str) -> String {
    if matches!(language, "zh" | "ja") {
        parts.concat()
    } else {
        parts.join(" ")
    }
}

pub struct Engine {
    model: Arc<Model>,
    detok: Detokenizer,
    backend: Box<dyn Backend>,
}

impl Engine {
    pub fn load(folder: impl AsRef<Path>, opts: EngineOptions) -> Result<Self> {
        let model = Arc::new(Model::load(&folder)?);
        let detok = Detokenizer::load(&folder)?;
        let backend = create_backend(opts.backend, Arc::clone(&model), opts.quant, opts.device_index)?;
        Ok(Self {
            model,
            detok,
            backend,
        })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn device_info(&self) -> &DeviceInfo {
        self.backend.device_info()
    }

    pub fn backend_kind(&self) -> BackendKind {
        self.backend.kind()
    }

    pub fn transcribe(&mut self, audio: &[f32], mode: TranscribeMode, language: &str) -> Result<TranscribeResult> {
        let opts = TranscribeOptions {
            mode,
            language: language.to_string(),
            ..Default::default()
        };
        self.transcribe_with_options(audio, &opts)
    }

    pub fn transcribe_with_options(
        &mut self,
        audio: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<TranscribeResult> {
        let (language, prompt) =
            self.model
                .resolve_prompt(&opts.language, opts.mode.as_str(), |p| self.detok.token_id(p))?;
        let duration_s = audio.len() as f64 / TARGET_SAMPLE_RATE as f64;
        if audio.is_empty() || (opts.silence_gate && is_silent(audio)) {
            return Ok(TranscribeResult {
                text: String::new(),
                token_ids: Vec::new(),
                timing: ChunkTiming::default(),
                duration_s,
                language,
                segments: Vec::new(),
            });
        }

        let chunks = split_audio_chunks(audio, &self.model.config.mel);
        let mut texts = Vec::with_capacity(chunks.len());
        let mut all_ids = Vec::new();
        let mut segments = Vec::with_capacity(chunks.len());
        let mut total = ChunkTiming::default();

        for chunk in chunks {
            self.decode_chunk_recursive(
                chunk,
                &prompt,
                opts,
                0,
                &mut texts,
                &mut all_ids,
                &mut segments,
                &mut total,
            )?;
        }

        Ok(TranscribeResult {
            text: join_chunk_texts(&texts, &language),
            token_ids: all_ids,
            timing: total,
            duration_s,
            language,
            segments,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_chunk_recursive(
        &mut self,
        chunk: AudioChunk<'_>,
        prompt: &[i32],
        opts: &TranscribeOptions,
        depth: usize,
        texts: &mut Vec<String>,
        all_ids: &mut Vec<i32>,
        segments: &mut Vec<TranscriptSegment>,
        total: &mut ChunkTiming,
    ) -> Result<()> {
        if chunk.samples.is_empty() || (opts.silence_gate && is_silent(chunk.samples)) {
            return Ok(());
        }

        let out = self.backend.transcribe_chunk(chunk.samples, prompt)?;
        let max_tokens = self.model.config.max_length.saturating_sub(prompt.len());
        if opts.loop_recovery
            && depth < MAX_RECOVERY_DEPTH
            && chunk.samples.len() >= MIN_RECOVERY_SAMPLES
            && has_repetition_loop(&out.token_ids, max_tokens, self.model.config.eos)
        {
            let split = find_quiet_split(chunk.samples, self.model.config.mel.min_energy_window);
            let left = AudioChunk {
                samples: &chunk.samples[..split],
                start_sample: chunk.start_sample,
            };
            let right = AudioChunk {
                samples: &chunk.samples[split..],
                start_sample: chunk.start_sample + split,
            };
            self.decode_chunk_recursive(left, prompt, opts, depth + 1, texts, all_ids, segments, total)?;
            self.decode_chunk_recursive(right, prompt, opts, depth + 1, texts, all_ids, segments, total)?;
            return Ok(());
        }

        total.mel_s += out.timing.mel_s;
        total.encoder_s += out.timing.encoder_s;
        total.decoder_s += out.timing.decoder_s;
        total.total_s += out.timing.total_s;
        total.tokens += out.timing.tokens;
        total.steps += out.timing.steps;

        let text = self.detok.decode(&out.token_ids);
        all_ids.extend_from_slice(&out.token_ids);
        if !text.is_empty() {
            let start_s = chunk.start_sample as f64 / TARGET_SAMPLE_RATE as f64;
            let end_s = (chunk.start_sample + chunk.samples.len()) as f64 / TARGET_SAMPLE_RATE as f64;
            segments.push(TranscriptSegment {
                start_s,
                end_s,
                text: text.clone(),
            });
            texts.push(text);
        }
        Ok(())
    }

    /// Warm up GPU graphs and shaders with a brief non-silent synthetic pulse so the first real request has minimal latency.
    pub fn warmup(&mut self, mode: TranscribeMode, language: &str) -> Result<()> {
        let mut pulse = vec![0.0f32; TARGET_SAMPLE_RATE as usize];
        for (i, s) in pulse.iter_mut().enumerate().take(1600) {
            *s = 0.01 * ((i as f32) * 0.05).sin();
        }
        let opts = TranscribeOptions {
            mode,
            language: language.to_string(),
            silence_gate: false,
            loop_recovery: false,
        };
        let _ = self.transcribe_with_options(&pulse, &opts)?;
        Ok(())
    }

    pub fn step_cost(&mut self, steps: usize, enc_frames: usize, idle: bool) -> Result<f64> {
        self.backend.step_cost(steps, enc_frames, idle)
    }

    pub fn profile(&mut self, audio: &[f32], mode: TranscribeMode, language: &str) -> Result<Vec<(String, f64, usize)>> {
        let (_lang, prompt) =
            self.model
                .resolve_prompt(language, mode.as_str(), |p| self.detok.token_id(p))?;
        let chunks = split_audio_chunks(audio, &self.model.config.mel);
        if chunks.is_empty() || chunks[0].samples.is_empty() {
            return Ok(Vec::new());
        }
        self.backend.profile_chunk(chunks[0].samples, &prompt)
    }
}
