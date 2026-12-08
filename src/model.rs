use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use half::f16;
use memmap2::Mmap;
use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Deserialize)]
pub struct MelConfig {
    pub n_fft: usize,
    pub hop: usize,
    pub win: usize,
    pub bins: usize,
    pub preemphasis: f64,
    pub log_guard: f64,
    pub norm_eps: f64,
    pub max_clip_s: f64,
    pub overlap_s: f64,
    pub min_energy_window: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub ffn: usize,
    pub conv_kernel: usize,
    #[serde(default = "default_sub_channels")]
    pub sub_channels: usize,
    #[serde(default = "default_sub_freq_out")]
    pub sub_freq_out: usize,
    pub eps: f64,
    pub rope_theta: f64,
}

fn default_sub_channels() -> usize {
    256
}

fn default_sub_freq_out() -> usize {
    16
}

impl EncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    #[serde(default)]
    pub cross_kv_heads: Option<usize>,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub eps: f64,
    pub rope_theta: f64,
    pub max_positions: usize,
}

impl DecoderConfig {
    pub fn cross_kv_heads(&self) -> usize {
        self.cross_kv_heads.unwrap_or(self.heads)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub model: String,
    pub mel: MelConfig,
    pub encoder: EncoderConfig,
    pub decoder: DecoderConfig,
    pub eos: i32,
    pub max_length: usize,
    pub prompts: HashMap<String, Vec<i32>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntry {
    pub offset: usize,
    pub shape: Vec<usize>,
    pub dtype: String,
}

impl TensorEntry {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn byte_len(&self) -> usize {
        let elem = match self.dtype.as_str() {
            "f16" => 2,
            "f32" => 4,
            _ => 0,
        };
        self.numel() * elem
    }
}

#[derive(Debug, Deserialize)]
struct IndexFile {
    config: ModelConfig,
    tensors: HashMap<String, TensorEntry>,
}

pub struct Model {
    pub config: ModelConfig,
    pub entries: HashMap<String, TensorEntry>,
    pub folder: PathBuf,
    mmap: Mmap,
}

impl Model {
    pub fn default_folder(preset: &str) -> PathBuf {
        if let Ok(env) = std::env::var("COHERE_GPU_DIR") {
            if !env.is_empty() {
                return PathBuf::from(env);
            }
        }
        let base = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".cache")
            .join("cohere-gpu");
        base.join(preset)
    }

    pub fn load(folder: impl AsRef<Path>) -> Result<Self> {
        let folder = folder.as_ref().to_path_buf();
        let index_path = folder.join("index.json");
        let weights_path = folder.join("weights.bin");
        if !index_path.exists() {
            return Err(Error::MissingModel(folder.display().to_string()));
        }
        let index_text = std::fs::read_to_string(&index_path)?;
        let index: IndexFile = serde_json::from_str(&index_text)?;

        let file = File::open(&weights_path)
            .map_err(|_| Error::MissingModel(weights_path.display().to_string()))?;
        let mmap = unsafe { Mmap::map(&file)? };

        // Validate basic shape invariants
        let enc = &index.config.encoder;
        if enc.dim % enc.heads != 0 {
            return Err(Error::InvalidModel("encoder dim not divisible by heads".into()));
        }
        if index.config.decoder.dim != index.config.decoder.heads * index.config.decoder.head_dim {
            return Err(Error::InvalidModel("decoder dim != heads * head_dim".into()));
        }
        if index.config.decoder.heads % index.config.decoder.kv_heads != 0 {
            return Err(Error::InvalidModel("decoder heads not divisible by kv_heads".into()));
        }

        for (name, e) in &index.tensors {
            if e.offset + e.byte_len() > mmap.len() {
                return Err(Error::InvalidModel(format!(
                    "tensor {name} exceeds weights.bin length"
                )));
            }
        }

        Ok(Self {
            config: index.config,
            entries: index.tensors,
            folder,
            mmap,
        })
    }

    pub fn weights_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn entry(&self, name: &str) -> Result<&TensorEntry> {
        self.entries
            .get(name)
            .ok_or_else(|| Error::InvalidModel(format!("missing tensor: {name}")))
    }

    pub fn offset(&self, name: &str) -> Result<usize> {
        Ok(self.entry(name)?.offset)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let e = self.entry(name)?;
        Ok(&self.mmap[e.offset..e.offset + e.byte_len()])
    }

    pub fn f32_slice(&self, name: &str) -> Result<&[f32]> {
        let e = self.entry(name)?;
        if e.dtype != "f32" {
            return Err(Error::InvalidModel(format!("tensor {name} is {}, expected f32", e.dtype)));
        }
        let bytes = &self.mmap[e.offset..e.offset + e.byte_len()];
        let (prefix, floats, suffix) = unsafe { bytes.align_to::<f32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            return Err(Error::InvalidModel(format!("tensor {name} is misaligned for f32")));
        }
        Ok(floats)
    }

    pub fn f16_slice(&self, name: &str) -> Result<&[f16]> {
        let e = self.entry(name)?;
        if e.dtype != "f16" {
            return Err(Error::InvalidModel(format!("tensor {name} is {}, expected f16", e.dtype)));
        }
        let bytes = &self.mmap[e.offset..e.offset + e.byte_len()];
        let (prefix, halves, suffix) = unsafe { bytes.align_to::<f16>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            return Err(Error::InvalidModel(format!("tensor {name} is misaligned for f16")));
        }
        Ok(halves)
    }

    pub fn prompt(&self, language: &str, mode: &str) -> Result<&[i32]> {
        let key = format!("{language}:{mode}");
        if let Some(p) = self.config.prompts.get(&key) {
            return Ok(p.as_slice());
        }
        if language == "en" {
            if let Some(p) = self.config.prompts.get(mode) {
                return Ok(p.as_slice());
            }
        }
        Err(Error::InvalidInput(format!(
            "prompt for language='{language}' mode='{mode}' not found in index.json (re-export with --languages {language})"
        )))
    }

    /// Resolve the decoder prompt for any of the 14 supported Cohere languages or "auto".
    /// Falls back to swapping the final language token via `vocab.json` so older English-only
    /// exports support all languages and auto-detection without re-exporting.
    pub fn resolve_prompt(
        &self,
        raw_language: &str,
        mode: &str,
        token_lookup: impl Fn(&str) -> Option<i32>,
    ) -> Result<(String, Vec<i32>)> {
        let lang = normalize_language(raw_language);
        if !is_supported_language(&lang) {
            return Err(Error::InvalidInput(format!(
                "unsupported language '{raw_language}' (supported: auto, {})",
                SUPPORTED_LANGUAGES.join(", ")
            )));
        }

        let key = format!("{lang}:{mode}");
        if let Some(p) = self.config.prompts.get(&key) {
            return Ok((lang, p.clone()));
        }
        if lang == "en" {
            if let Some(p) = self.config.prompts.get(mode) {
                return Ok((lang, p.clone()));
            }
        }

        let base = self
            .config
            .prompts
            .get(&format!("en:{mode}"))
            .or_else(|| self.config.prompts.get(mode))
            .or_else(|| {
                let suffix = format!(":{mode}");
                self.config
                    .prompts
                    .iter()
                    .find(|(k, _)| k.ends_with(&suffix))
                    .map(|(_, v)| v)
            })
            .ok_or_else(|| Error::InvalidModel(format!("no base prompt found for mode '{mode}'")))?;

        let piece = if lang == "auto" {
            "<|unklang|>".to_string()
        } else {
            format!("<|{lang}|>")
        };
        let tok_id = token_lookup(&piece).ok_or_else(|| {
            Error::InvalidModel(format!(
                "language token {piece} missing from vocab.json (re-export with --languages all)"
            ))
        })?;
        let mut seq = base.clone();
        if let Some(last) = seq.last_mut() {
            *last = tok_id;
        } else {
            return Err(Error::InvalidModel("base prompt is empty".into()));
        }
        Ok((lang, seq))
    }
}

/// The 14 languages natively supported by Cohere Transcribe 2.0.
pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "zh", "ja", "ko", "vi", "ar",
];

pub fn is_supported_language(lang: &str) -> bool {
    lang == "auto" || SUPPORTED_LANGUAGES.contains(&lang)
}

/// Normalize ISO-639-1, BCP-47 tags (`en-US`, `zh-Hans`, `pt_BR`), full language names,
/// or empty/"auto" into canonical Cohere language codes.
pub fn normalize_language(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "auto" || trimmed == "detect" || trimmed == "unk" || trimmed == "none" {
        return "auto".into();
    }
    let base = trimmed.split(['-', '_']).next().unwrap_or(&trimmed);
    match base {
        "english" | "eng" => "en".into(),
        "french" | "fra" | "fre" => "fr".into(),
        "german" | "deu" | "ger" => "de".into(),
        "italian" | "ita" => "it".into(),
        "spanish" | "spa" => "es".into(),
        "portuguese" | "por" => "pt".into(),
        "greek" | "ell" | "gre" => "el".into(),
        "dutch" | "nld" | "dut" => "nl".into(),
        "polish" | "pol" => "pl".into(),
        "chinese" | "mandarin" | "zho" | "chi" | "cmn" => "zh".into(),
        "japanese" | "jpn" => "ja".into(),
        "korean" | "kor" => "ko".into(),
        "vietnamese" | "vie" => "vi".into(),
        "arabic" | "ara" => "ar".into(),
        other => other.into(),
    }
}
