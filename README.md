# cohere-gpu

Native GPU inference engine for [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M) and [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) written in Rust with modular **CUDA**, **Vulkan**, and **CPU** backends.

No Python, PyTorch, ONNX Runtime, CUDA Toolkit, or Vulkan SDK is required at runtime or build time. The CUDA backend embeds precompiled PTX and dynamically loads `nvcuda.dll` / `libcuda.so.1`; the Vulkan backend compiles WGSL shaders to SPIR-V at runtime via `naga` and dynamically loads `vulkan-1.dll` / `libvulkan.so.1` for AMD, Intel, and NVIDIA GPUs.

Inspired by [cohere-metal](https://github.com/BradleyFarquharson/cohere-metal). This is an independent implementation and is not affiliated with Cohere.

## Benchmarks

Measured on **LibriSpeech test-clean** (2,620 clips, 5.4 hours of English speech, one clip at a time, batch size 1) on an Intel i7-13700K + NVIDIA RTX 4090 (24 GB, WSL2). Timing covers audio samples in memory through mel extraction, GPU inference, and detokenization.

### Full LibriSpeech test-clean (2,620 clips)

| Model / Engine | Mode | WER | Speed (RTFx) | Median | p95 |
|---|---|---:|---:|---:|---:|
| **Nano 450M** (`cohere-gpu`, CUDA int4) | verbatim | **1.77%** | **1,042x** | **6.3 ms** | **13.5 ms** |
| **Nano 450M** (`cohere-gpu`, CUDA int4) | clean | **1.82%** | **1,025x** | **6.4 ms** | **13.6 ms** |
| **Nano 450M** (`cohere-gpu`, CUDA int8) | verbatim | **1.77%** | **705x** | **8.8 ms** | **22.3 ms** |
| **Full 2B** (`cohere-gpu`, CUDA int4) | verbatim | **1.50%** | **335x** | **19.4 ms** | **38.6 ms** |
| **Full 2B** (`cohere-gpu`, CUDA int4) | clean | **1.55%** | **310x** | **20.6 ms** | **45.4 ms** |

### Same-slice comparison vs. stock PyTorch (`transformers`, CUDA bf16, same RTX 4090)

| Model | Engine | Clips | WER | Speed (RTFx) | Median | Speedup |
|---|---|---:|---:|---:|---:|---:|
| **Nano 450M** | `cohere-gpu` (CUDA int4) | 200 | 1.82% | **1,184x** | **6.9 ms** | **44x** |
| **Nano 450M** | PyTorch `transformers` (CUDA bf16) | 200 | 1.65% | 27x | 279.0 ms | 1x |
| **Full 2B** | `cohere-gpu` (CUDA int4) | 100 | 1.15% | **376x** | **20.9 ms** | **29x** |
| **Full 2B** | PyTorch `transformers` (CUDA bf16) | 100 | 1.15% | 13x | 627.4 ms | 1x |

WER is scored with Whisper's `EnglishTextNormalizer` (Open ASR Leaderboard convention).

## Quick Start

### 1. Export weights (one-time)

Requires Python 3.10+ for the one-time export from Hugging Face:

```bash
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt

# Export Nano (~845 MiB -> ~/.cache/cohere-gpu/nano; includes all 14 languages + auto)
.venv/bin/python tools/export.py --model nano

# Or export the full 2B model (~4.0 GiB -> ~/.cache/cohere-gpu/2b)
.venv/bin/python tools/export.py --model 2b
```

### 2. Build and transcribe

Requires only a Rust toolchain (`cargo build --release` works on Windows and Linux without CUDA Toolkit or Vulkan SDK):

```bash
cargo build --release

# List detected CUDA, Vulkan, and CPU devices
./target/release/cohere-gpu devices

# Transcribe audio (wav, flac, mp3, m4a, ogg, or '-' for stdin; auto-selects CUDA -> Vulkan -> CPU)
./target/release/cohere-gpu transcribe recording.wav --timing

# Auto-detect language across all 14 supported languages (en, fr, de, es, it, pt, el, nl, pl, zh, ja, ko, vi, ar)
./target/release/cohere-gpu transcribe -l auto recording.wav

# Run the full 2B model, or pick a specific backend / quantization
./target/release/cohere-gpu --model 2b transcribe recording.wav --timing
./target/release/cohere-gpu --backend vulkan transcribe recording.wav --timing
./target/release/cohere-gpu --backend cpu --quant int4 transcribe recording.wav
```

On Windows, run `target\release\cohere-gpu.exe` with the same flags.

## Local HTTP Server (OpenAI & whisper.cpp compatible)

`cohere-gpu serve` keeps the model warm in VRAM and exposes both the **OpenAI Audio Transcriptions API** (`/v1/audio/transcriptions`) and **`whisper.cpp` `whisper-server`** (`/inference`), making it a drop-in local STT backend for OpenAI-compatible dictation clients, scripts, and SDKs:

```bash
# Start on 127.0.0.1:8080 (defaults to --language auto, clean mode, -60 dBFS silence gating)
./target/release/cohere-gpu serve

# Or serve the full 2B model on a custom port with an optional Bearer key
./target/release/cohere-gpu --model 2b serve --port 8080 --api-key local-secret
```

Test with `curl` (OpenAI or `whisper.cpp` endpoint):

```bash
# OpenAI-compatible (/v1/audio/transcriptions)
curl -F file=@recording.wav -F model=whisper-1 http://127.0.0.1:8080/v1/audio/transcriptions

# whisper.cpp-compatible (/inference)
curl -F file=@recording.wav -F response_format=json http://127.0.0.1:8080/inference
```

With the OpenAI Python SDK or any OpenAI-compatible app, set the base URL to `http://127.0.0.1:8080/v1` and model to `whisper-1` (or `cohere-transcribe-2.0-nano` / `cohere-transcribe-2.0`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
with open("recording.wav", "rb") as f:
    res = client.audio.transcriptions.create(model="whisper-1", file=f)
print(res.text)
```

Supported endpoints and options:
- `POST /v1/audio/transcriptions`, `POST /audio/transcriptions`, `POST /inference` — accepts `multipart/form-data` (`file` or `audio`, `model`, `language`, `mode=clean|verbatim`, `response_format=json|text|verbose_json|srt|vtt`) or raw audio bytes with query parameters.
- `GET /v1/models` — advertises the loaded model ID and `whisper-1`.
- `GET /health` — returns backend, device, model, and default settings.
- Dictation safeguards enabled by default: `-60 dBFS` silence gating (skips dead air before GPU dispatch) and automatic greedy repetition-loop / decode-cap recovery via quiet-point chunk splitting.

> Note: Desktop apps like Handy and Hex currently load local `.gguf` files in-process through `transcribe.cpp` rather than calling an external HTTP STT endpoint, so they cannot run `cohere-gpu` via their custom-model picker without an external-endpoint adapter. Any voice-to-text app, hotkey script, or client that supports a custom OpenAI Whisper or `whisper-server` URL can connect directly to `cohere-gpu serve`.

## Library Usage

```rust
use cohere_gpu::audio::read_audio;
use cohere_gpu::backend::common::QuantMode;
use cohere_gpu::backend::BackendKind;
use cohere_gpu::model::Model;
use cohere_gpu::{Engine, EngineOptions, TranscribeMode};

let mut engine = Engine::load(
    Model::default_folder("nano"),
    EngineOptions {
        backend: BackendKind::Auto, // CUDA -> Vulkan -> CPU
        quant: QuantMode::Int4,     // Int4, Int8, or Fp16
        device_index: None,
    },
)?;
let samples = read_audio("clip.wav")?;
let result = engine.transcribe(&samples, TranscribeMode::Clean, "en")?;
println!("{}", result.text);
```

## Architecture

Every backend implements the `Backend` trait in `src/backend/mod.rs` and shares the same weight format, tokenizer, audio pipeline, and quantization layouts:

- **CUDA (`src/backend/cuda/`, `kernels/cuda/cohere.cu`):** Dynamically loads the NVIDIA driver (`nvcuda.dll` / `libcuda.so.1`) with embedded `sm_80` and `sm_75` PTX. Uses a 512-point real FFT GPU mel frontend with sparse filter ranges, M-major 2-stage `cp.async` + `ldmatrix` Tensor Core GEMMs (`mma.sync.aligned.m16n8k16`) with Split-K residual projections and fused epilogues, Tensor Core FlashAttention-2 (`HD = 96` and `HD = 160`) with `exp2` online softmax, single-barrier `half2` 4-bit fused-RMSNorm decoder GEMVs with fused argmax, merged head-first cross-attention KV projections, and bucketed encoder + CUDA 12.4+ conditional `WHILE` decoder graphs (with automatic multi-step graph fallback on older drivers).
- **Vulkan (`src/backend/vulkan/`):** Dynamically loads `vulkan-1.dll` / `libvulkan.so.1` via `ash` and compiles WGSL compute shaders to SPIR-V 1.3 via `naga`. Packs fp16 weights and activations as `u32` pairs (`unpack2x16float` / `pack2x16float`) without requiring optional 16-bit storage extensions, uses M-major tiled GEMMs, prompt-prefill weight reuse, `exp2` online softmax, subgroup-size-independent shared-memory reductions (compatible with AMD Wave64/Wave32, Intel Xe/Arc, and NVIDIA Warp32), and chunks weights into <=1 GiB slabs so the 4 GiB 2B model stays within `maxStorageBufferRange`.
- **CPU (`src/backend/cpu.rs`):** Multi-threaded Rayon fallback supporting Int4, Int8, and Fp16.

### Export-time weight folds (`tools/export.py`)

- Eval BatchNorm is folded into each encoder layer's depthwise convolution.
- Q/K/V and SwiGLU gate/up projections are concatenated into single matrices.
- The linear encoder-to-decoder bridge is absorbed into cross-attention K/V projections.
- Timestamp heads are omitted (transcription only).

## CLI Commands

- `cohere-gpu devices` — list all detected CUDA, Vulkan, and CPU devices
- `cohere-gpu transcribe [--verbatim] [-l|--language en|auto|...] [--timing] [--tokens] [--no-silence-gate] [--no-loop-recovery] <files...>`
- `cohere-gpu serve [--host 127.0.0.1] [-p|--port 8080] [--verbatim] [-l|--language auto] [--api-key KEY] [--max-upload-mb 128]`
- `cohere-gpu bench <audio> [iters]` — median and minimum latency over repeated runs
- `cohere-gpu eval --manifest <m.jsonl> --out <r.jsonl> [--verbatim] [-l|--language en] [--limit N]`
- `cohere-gpu profile <audio>` — per-stage GPU kernel timing breakdown (CUDA)
- `cohere-gpu stepbench` — active vs. idle per-step decoder latency

To recompile CUDA PTX after editing `kernels/cuda/cohere.cu`:

```bash
.venv/bin/python tools/compile_cuda.py
```

To verify exported weights against Hugging Face `transformers`:

```bash
.venv/bin/python tools/reference.py --dir ~/.cache/cohere-gpu/nano check sample.wav
```

## Layout

```
src/
  lib.rs              public Engine API, silence gating, and loop recovery
  main.rs             CLI
  server.rs           OpenAI and whisper.cpp compatible HTTP/1.1 server
  model.rs            mmap weight loader, config parser, and multilingual prompts
  audio.rs            symphonia audio decoding, resampling, silence check, and chunking
  tokenizer.rs        vocab loader and SentencePiece/byte-fallback detokenizer
  backend/
    mod.rs            Backend trait, device enumeration, and auto-selection
    common.rs         shared DFT/RoPE tables and Q4/Q8 quantization
    cuda/             dynamic CUDA driver loader, CUDA Graphs, and dispatch
    vulkan/           dynamic Vulkan 1.2 loader, WGSL shaders, and SPIR-V pipelines
    cpu.rs            Rayon multi-threaded CPU fallback
kernels/cuda/         CUDA kernel source and precompiled PTX (sm_80, sm_75)
tools/                weight exporter, fp32 PyTorch reference, and PTX compiler
bench/                LibriSpeech prep, PyTorch baseline runner, and WER/RTFx scorer
```

## License

Code is licensed under the [MIT License](LICENSE). Model weights are released by Cohere Labs under Apache 2.0.
