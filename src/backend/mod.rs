pub mod common;
pub mod cpu;
pub mod cuda;
pub mod vulkan;

use std::fmt;
use std::sync::Arc;

use crate::backend::common::QuantMode;
use crate::error::{Error, Result};
use crate::model::Model;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Auto,
    Cuda,
    Vulkan,
    Cpu,
}

impl std::str::FromStr for BackendKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cuda" | "nvidia" => Ok(Self::Cuda),
            "vulkan" | "vk" | "amd" | "intel" => Ok(Self::Vulkan),
            "cpu" => Ok(Self::Cpu),
            _ => Err(format!("unknown backend '{s}' (expected auto, cuda, vulkan, or cpu)")),
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cuda => f.write_str("cuda"),
            Self::Vulkan => f.write_str("vulkan"),
            Self::Cpu => f.write_str("cpu"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub backend: BackendKind,
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub vram_bytes: u64,
    pub details: String,
}

#[derive(Debug, Clone, Default)]
pub struct ChunkTiming {
    pub mel_s: f64,
    pub encoder_s: f64,
    pub decoder_s: f64,
    pub total_s: f64,
    pub tokens: usize,
    pub steps: usize,
}

#[derive(Debug, Clone)]
pub struct ChunkOutput {
    pub token_ids: Vec<i32>,
    pub timing: ChunkTiming,
}

/// Core trait implemented by every compute backend (CUDA, Vulkan, CPU, or future backends).
/// Each backend manages its own device buffers, compiled kernels/graphs, and execution schedule.
pub trait Backend: Send {
    fn kind(&self) -> BackendKind;
    fn device_info(&self) -> &DeviceInfo;
    fn transcribe_chunk(&mut self, audio: &[f32], prompt: &[i32]) -> Result<ChunkOutput>;

    /// Optional microbenchmark returning milliseconds per decoder step.
    fn step_cost(&mut self, _steps: usize, _enc_frames: usize, _idle: bool) -> Result<f64> {
        Err(Error::BackendUnavailable(format!(
            "step_cost benchmark not implemented for {}",
            self.kind()
        )))
    }

    /// Optional per-stage GPU profiler returning (stage_name, total_us, call_count).
    fn profile_chunk(&mut self, _audio: &[f32], _prompt: &[i32]) -> Result<Vec<(String, f64, usize)>> {
        Err(Error::BackendUnavailable(format!(
            "profile not implemented for {}",
            self.kind()
        )))
    }
}

/// Enumerate all compute devices available across CUDA, Vulkan, and CPU backends.
pub fn enumerate_devices() -> Vec<DeviceInfo> {
    let mut devices = Vec::new();
    devices.extend(cuda::enumerate_devices());
    devices.extend(vulkan::enumerate_devices());
    devices.extend(cpu::enumerate_devices());
    devices
}

/// Construct a backend instance, auto-selecting CUDA -> Vulkan -> CPU when `kind == BackendKind::Auto`.
pub fn create_backend(
    kind: BackendKind,
    model: Arc<Model>,
    quant: QuantMode,
    device_index: Option<usize>,
) -> Result<Box<dyn Backend>> {
    match kind {
        BackendKind::Cuda => Ok(Box::new(cuda::CudaBackend::new(model, quant, device_index.unwrap_or(0))?)),
        BackendKind::Vulkan => Ok(Box::new(vulkan::VulkanBackend::new(model, quant, device_index)?)),
        BackendKind::Cpu => Ok(Box::new(cpu::CpuBackend::new(model, quant)?)),
        BackendKind::Auto => {
            if let Ok(b) = cuda::CudaBackend::new(Arc::clone(&model), quant, device_index.unwrap_or(0)) {
                return Ok(Box::new(b));
            }
            if let Ok(b) = vulkan::VulkanBackend::new(Arc::clone(&model), quant, device_index) {
                // Avoid auto-selecting a software Vulkan rasterizer like llvmpipe over native multi-threaded CPU
                if !b.device_info().details.contains("software") {
                    return Ok(Box::new(b));
                }
            }
            Ok(Box::new(cpu::CpuBackend::new(model, quant)?))
        }
    }
}
