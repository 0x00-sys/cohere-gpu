pub mod audio;
pub mod backend;
pub mod error;
pub mod model;
pub mod tokenizer;

use std::path::Path;
use std::sync::Arc;

use crate::audio::split_audio;
use crate::backend::common::QuantMode;
use crate::backend::{create_backend, Backend, BackendKind, ChunkTiming, DeviceInfo};
use crate::error::Result;
use crate::model::Model;
use crate::tokenizer::Detokenizer;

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

#[derive(Debug, Clone, Default)]
pub struct TranscribeResult {
    pub text: String,
    pub token_ids: Vec<i32>,
    pub timing: ChunkTiming,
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
        let prompt = self.model.prompt(language, mode.as_str())?.to_vec();
        let chunks = split_audio(audio, &self.model.config.mel);
        let mut texts = Vec::with_capacity(chunks.len());
        let mut all_ids = Vec::new();
        let mut total = ChunkTiming::default();

        for chunk in chunks {
            let out = self.backend.transcribe_chunk(chunk, &prompt)?;
            total.mel_s += out.timing.mel_s;
            total.encoder_s += out.timing.encoder_s;
            total.decoder_s += out.timing.decoder_s;
            total.total_s += out.timing.total_s;
            total.tokens += out.timing.tokens;
            total.steps += out.timing.steps;
            let text = self.detok.decode(&out.token_ids);
            all_ids.extend_from_slice(&out.token_ids);
            if !text.is_empty() {
                texts.push(text);
            }
        }

        Ok(TranscribeResult {
            text: texts.join(" "),
            token_ids: all_ids,
            timing: total,
        })
    }

    pub fn step_cost(&mut self, steps: usize, enc_frames: usize, idle: bool) -> Result<f64> {
        self.backend.step_cost(steps, enc_frames, idle)
    }

    pub fn profile(&mut self, audio: &[f32], mode: TranscribeMode, language: &str) -> Result<Vec<(String, f64, usize)>> {
        let prompt = self.model.prompt(language, mode.as_str())?.to_vec();
        let chunks = split_audio(audio, &self.model.config.mel);
        self.backend.profile_chunk(chunks[0], &prompt)
    }
}
