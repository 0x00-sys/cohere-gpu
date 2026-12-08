use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use serde_json::{json, Value};

use cohere_gpu::audio::{read_audio, read_audio_bytes};
use cohere_gpu::backend::common::QuantMode;
use cohere_gpu::backend::{enumerate_devices, BackendKind};
use cohere_gpu::model::Model;
use cohere_gpu::server::{serve, ServerConfig};
use cohere_gpu::{Engine, EngineOptions, TranscribeMode, TranscribeOptions};

#[derive(Parser)]
#[command(name = "cohere-gpu", about = "Native GPU inference engine for Cohere Transcribe 2.0 (CUDA, Vulkan, CPU)")]
struct Cli {
    /// Model directory (defaults to $COHERE_GPU_DIR or ~/.cache/cohere-gpu/<model>)
    #[arg(long, global = true)]
    model_dir: Option<PathBuf>,

    /// Model preset when --model-dir is not set: nano or 2b
    #[arg(long, global = true, default_value = "nano")]
    model: String,

    /// Compute backend: auto, cuda, vulkan, cpu
    #[arg(long, global = true, default_value = "auto")]
    backend: BackendKind,

    /// Decoder weight quantization: int4, int8, fp16
    #[arg(long, global = true, default_value = "int4")]
    quant: QuantMode,

    /// GPU device index (see `cohere-gpu devices`)
    #[arg(long, global = true)]
    device: Option<usize>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List available CUDA, Vulkan, and CPU devices
    Devices,

    /// Transcribe one or more audio files (wav, flac, mp3, m4a, ogg; or '-' for stdin)
    Transcribe {
        #[arg(long)]
        verbatim: bool,
        /// Language code (en, fr, de, es, it, pt, el, nl, pl, zh, ja, ko, vi, ar) or 'auto'
        #[arg(short = 'l', long, default_value = "en")]
        language: String,
        #[arg(long)]
        timing: bool,
        #[arg(long)]
        tokens: bool,
        /// Disable -60 dBFS silence gating
        #[arg(long)]
        no_silence_gate: bool,
        /// Disable repetition-loop chunk splitting recovery
        #[arg(long)]
        no_loop_recovery: bool,
        files: Vec<PathBuf>,
    },

    /// Start an OpenAI (/v1/audio/transcriptions) and whisper.cpp (/inference) compatible HTTP server
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short = 'p', long, default_value_t = 8080)]
        port: u16,
        #[arg(long)]
        verbatim: bool,
        /// Default language when requests omit one (14 Cohere languages or 'auto')
        #[arg(short = 'l', long, default_value = "auto")]
        language: String,
        /// Optional Bearer API key (falls back to $COHERE_GPU_API_KEY if unset)
        #[arg(long)]
        api_key: Option<String>,
        /// Maximum upload size in MiB
        #[arg(long, default_value_t = 128)]
        max_upload_mb: usize,
        /// Override advertised model ID in /v1/models
        #[arg(long)]
        model_name: Option<String>,
        /// Disable -60 dBFS silence gating
        #[arg(long)]
        no_silence_gate: bool,
        /// Disable repetition-loop chunk splitting recovery
        #[arg(long)]
        no_loop_recovery: bool,
    },

    /// Benchmark a single audio file over N iterations
    Bench {
        audio: PathBuf,
        #[arg(default_value_t = 20)]
        iters: usize,
        #[arg(long)]
        verbatim: bool,
        #[arg(short = 'l', long, default_value = "en")]
        language: String,
    },

    /// Evaluate a JSONL manifest ({"id", "wav"}) and write predictions + meta.json
    Eval {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        verbatim: bool,
        #[arg(short = 'l', long, default_value = "en")]
        language: String,
        #[arg(long, default_value_t = 0)]
        limit: usize,
    },

    /// Measure raw per-step decoder latency (GPU ms/step)
    Stepbench {
        #[arg(long, default_value_t = 60)]
        steps: usize,
        #[arg(long, default_value_t = 138)]
        frames: usize,
    },

    /// Profile GPU time per stage on an audio file
    Profile {
        audio: PathBuf,
        #[arg(long)]
        verbatim: bool,
        #[arg(short = 'l', long, default_value = "en")]
        language: String,
    },
}

fn resolve_dir(cli: &Cli) -> PathBuf {
    cli.model_dir.clone().unwrap_or_else(|| Model::default_folder(&cli.model))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> cohere_gpu::error::Result<()> {
    let cli = Cli::parse();

    if matches!(cli.cmd, Cmd::Devices) {
        let devs = enumerate_devices();
        if devs.is_empty() {
            println!("No devices found.");
            return Ok(());
        }
        for d in devs {
            let mem = if d.vram_bytes > 0 {
                format!("{:.1} GiB", d.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            } else {
                "-".into()
            };
            println!(
                "[{:<6} #{}] {:<36} vendor={:<10} mem={:<10} {}",
                d.backend.to_string(),
                d.index,
                d.name,
                d.vendor,
                mem,
                d.details
            );
        }
        return Ok(());
    }

    let model_dir = resolve_dir(&cli);
    let opts = EngineOptions {
        backend: cli.backend,
        quant: cli.quant,
        device_index: cli.device,
    };

    match cli.cmd {
        Cmd::Devices => unreachable!(),
        Cmd::Transcribe {
            verbatim,
            language,
            timing,
            tokens,
            no_silence_gate,
            no_loop_recovery,
            files,
        } => {
            if files.is_empty() {
                eprintln!("no audio files provided");
                std::process::exit(2);
            }
            let t_load = Instant::now();
            let mut engine = Engine::load(&model_dir, opts)?;
            let load_s = t_load.elapsed().as_secs_f64();
            let mode = if verbatim { TranscribeMode::Verbatim } else { TranscribeMode::Clean };
            let tx_opts = TranscribeOptions {
                mode,
                language,
                silence_gate: !no_silence_gate,
                loop_recovery: !no_loop_recovery,
            };
            if timing {
                let d = engine.device_info();
                eprintln!("loaded on {} [{}] in {:.2} s", d.name, d.backend, load_s);
            }
            let multi = files.len() > 1;
            for path in &files {
                let audio = if path.as_os_str() == "-" {
                    let mut buf = Vec::new();
                    std::io::stdin().read_to_end(&mut buf)?;
                    read_audio_bytes(buf, None, None)?
                } else {
                    read_audio(path)?
                };
                let res = engine.transcribe_with_options(&audio, &tx_opts)?;
                if multi {
                    println!("{}: {}", path.display(), res.text);
                } else {
                    println!("{}", res.text);
                }
                if tokens {
                    eprintln!("  tokens: {:?}", res.token_ids);
                }
                if timing {
                    let dur = audio.len() as f64 / 16000.0;
                    let rtfx = dur / res.timing.total_s.max(1e-9);
                    eprintln!(
                        "  {:.2} s audio in {:.2} ms ({:.0}x RT | mel {:.2}, enc {:.2}, dec {:.2}; {} tokens, {} steps)",
                        dur,
                        res.timing.total_s * 1000.0,
                        rtfx,
                        res.timing.mel_s * 1000.0,
                        res.timing.encoder_s * 1000.0,
                        res.timing.decoder_s * 1000.0,
                        res.timing.tokens,
                        res.timing.steps,
                    );
                }
            }
        }
        Cmd::Serve {
            host,
            port,
            verbatim,
            language,
            api_key,
            max_upload_mb,
            model_name,
            no_silence_gate,
            no_loop_recovery,
        } => {
            let t_load = Instant::now();
            let mut engine = Engine::load(&model_dir, opts)?;
            let load_s = t_load.elapsed().as_secs_f64();
            let mode = if verbatim { TranscribeMode::Verbatim } else { TranscribeMode::Clean };
            eprintln!(
                "loaded {} on {} [{}] in {:.2} s; warming up...",
                engine.model().config.model,
                engine.device_info().name,
                engine.device_info().backend,
                load_s
            );
            engine.warmup(mode, &language)?;

            let advertised = model_name.unwrap_or_else(|| {
                engine
                    .model()
                    .config
                    .model
                    .rsplit('/')
                    .next()
                    .unwrap_or(&cli.model)
                    .to_string()
            });
            let resolved_key = api_key.or_else(|| {
                std::env::var("COHERE_GPU_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
            let cfg = ServerConfig {
                host,
                port,
                default_mode: mode,
                default_language: language,
                silence_gate: !no_silence_gate,
                loop_recovery: !no_loop_recovery,
                api_key: resolved_key,
                max_upload_bytes: max_upload_mb.max(1) * 1024 * 1024,
                model_name: advertised,
                quant_label: format!("{:?}", cli.quant).to_lowercase(),
            };
            serve(engine, cfg)?;
        }
        Cmd::Bench {
            audio: audio_path,
            iters,
            verbatim,
            language,
        } => {
            let t_load = Instant::now();
            let mut engine = Engine::load(&model_dir, opts)?;
            let load_s = t_load.elapsed().as_secs_f64();
            let audio = read_audio(&audio_path)?;
            let dur = audio.len() as f64 / 16000.0;
            let mode = if verbatim { TranscribeMode::Verbatim } else { TranscribeMode::Clean };

            // Warm-up
            let warm = engine.transcribe(&audio, mode, &language)?;
            let mut totals = Vec::with_capacity(iters);
            let mut last = warm.timing;
            for _ in 0..iters {
                let res = engine.transcribe(&audio, mode, &language)?;
                totals.push(res.timing.total_s);
                last = res.timing;
            }
            totals.sort_by(|a, b| a.total_cmp(b));
            let p50 = totals[totals.len() / 2];
            let min = totals[0];
            let d = engine.device_info();
            println!(
                "{} [{}] (load {:.2} s) | {:.2} s audio: p50 {:.2} ms ({:.0}x RT), min {:.2} ms ({:.0}x RT) [enc {:.2}, dec {:.2}; {} tok]",
                d.name,
                d.backend,
                load_s,
                dur,
                p50 * 1000.0,
                dur / p50.max(1e-9),
                min * 1000.0,
                dur / min.max(1e-9),
                last.encoder_s * 1000.0,
                last.decoder_s * 1000.0,
                last.tokens,
            );
        }
        Cmd::Eval {
            manifest,
            out,
            verbatim,
            language,
            limit,
        } => {
            let t_load = Instant::now();
            let mut engine = Engine::load(&model_dir, opts)?;
            let load_s = t_load.elapsed().as_secs_f64();
            let d = engine.device_info().clone();
            println!("loaded on {} [{}] in {:.2} s", d.name, d.backend, load_s);

            let mode = if verbatim { TranscribeMode::Verbatim } else { TranscribeMode::Clean };
            let file = File::open(&manifest)?;
            let mut clips: Vec<Value> = BufReader::new(file)
                .lines()
                .map_while(|l| l.ok())
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(&l).expect("valid manifest json"))
                .collect();
            if limit > 0 && clips.len() > limit {
                clips.truncate(limit);
            }

            if let Some(first) = clips.first() {
                if let Some(wav) = first.get("wav").and_then(|v| v.as_str()) {
                    let _ = engine.transcribe(&read_audio(wav)?, mode, &language);
                }
            }

            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let mut writer = BufWriter::new(File::create(&out)?);
            let mut failed = 0usize;
            let mut audio_s = 0.0f64;
            let mut proc_s = 0.0f64;

            for (idx, clip) in clips.iter().enumerate() {
                let id = clip.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let wav = clip.get("wav").and_then(|v| v.as_str()).unwrap_or("");
                let row = match read_audio(wav) {
                    Ok(samples) => {
                        let dur = samples.len() as f64 / 16000.0;
                        let t0 = Instant::now();
                        match engine.transcribe(&samples, mode, &language) {
                            Ok(res) => {
                                let elapsed = t0.elapsed().as_secs_f64();
                                audio_s += dur;
                                proc_s += elapsed;
                                json!({"id": id, "hyp": res.text, "proc_s": elapsed, "dur": dur})
                            }
                            Err(e) => {
                                failed += 1;
                                json!({"id": id, "error": e.to_string()})
                            }
                        }
                    }
                    Err(e) => {
                        failed += 1;
                        json!({"id": id, "error": e.to_string()})
                    }
                };
                writeln!(writer, "{row}")?;
                if (idx + 1) % 100 == 0 || idx + 1 == clips.len() {
                    println!("{}/{} done", idx + 1, clips.len());
                }
            }
            writer.flush()?;

            let meta = json!({
                "engine": format!("cohere-gpu-{}", d.backend),
                "device": d.name,
                "vendor": d.vendor,
                "model": engine.model().config.model,
                "mode": mode.as_str(),
                "language": language,
                "quant": format!("{:?}", cli.quant).to_lowercase(),
                "load_s": load_s,
                "clips": clips.len(),
                "failed": failed,
                "audio_s": audio_s,
                "proc_s": proc_s,
            });
            let meta_path = format!("{}.meta.json", out.display());
            std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)? + "\n")?;
            println!(
                "{:.1} s of audio in {:.2} s: {:.0}x real time",
                audio_s,
                proc_s,
                audio_s / proc_s.max(1e-9)
            );
        }
        Cmd::Stepbench { steps, frames } => {
            let mut engine = Engine::load(&model_dir, opts)?;
            let mut best_active = f64::INFINITY;
            let mut best_idle = f64::INFINITY;
            for _ in 0..5 {
                best_active = best_active.min(engine.step_cost(steps, frames, false)?);
                best_idle = best_idle.min(engine.step_cost(steps, frames, true)?);
            }
            println!(
                "{} [{}]: active {:.1} us/step, idle {:.1} us/step",
                engine.device_info().name,
                engine.device_info().backend,
                best_active * 1000.0,
                best_idle * 1000.0
            );
        }
        Cmd::Profile {
            audio: audio_path,
            verbatim,
            language,
        } => {
            let mut engine = Engine::load(&model_dir, opts)?;
            let audio = read_audio(&audio_path)?;
            let mode = if verbatim { TranscribeMode::Verbatim } else { TranscribeMode::Clean };
            // Warm up
            let _ = engine.transcribe(&audio, mode, &language)?;
            let _ = engine.transcribe(&audio, mode, &language)?;
            let mut rows = engine.profile(&audio, mode, &language)?;
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            let total: f64 = rows.iter().map(|r| r.1).sum();
            println!(
                "{} [{}] | {:.2} s audio | total GPU kernel time: {:.2} ms",
                engine.device_info().name,
                engine.device_info().backend,
                audio.len() as f64 / 16000.0,
                total / 1000.0
            );
            for (name, us, count) in rows {
                println!("  {:<24} {:8.1} us  {:5.1}%  x{}", name, us, us / total.max(1e-9) * 100.0, count);
            }
        }
    }

    Ok(())
}
