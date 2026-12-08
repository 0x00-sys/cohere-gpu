use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;

use crate::audio::read_audio_bytes;
use crate::error::{Error, Result};
use crate::model::normalize_language;
use crate::{Engine, TranscribeMode, TranscribeOptions, TranscribeResult};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub default_mode: TranscribeMode,
    pub default_language: String,
    pub silence_gate: bool,
    pub loop_recovery: bool,
    pub api_key: Option<String>,
    pub max_upload_bytes: usize,
    pub model_name: String,
    pub quant_label: String,
}

#[derive(Debug, Clone)]
struct ServerMeta {
    model_id: String,
    advertised_model: String,
    backend: String,
    device: String,
    quant: String,
    default_mode: TranscribeMode,
    default_language: String,
    silence_gate: bool,
    loop_recovery: bool,
    api_key: Option<String>,
    max_upload_bytes: usize,
}

struct TranscribeJob {
    samples: Vec<f32>,
    options: TranscribeOptions,
    reply: mpsc::SyncSender<Result<TranscribeResult>>,
}

/// Start the OpenAI / whisper.cpp-compatible HTTP server, running inference on the current thread
/// so GPU driver contexts (such as CUDA's thread-local context) remain bound to their creating thread.
pub fn serve(engine: Engine, cfg: ServerConfig) -> Result<()> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)?;
    let bound = listener.local_addr()?;
    eprintln!(
        "cohere-gpu server listening on http://{} (model={}, backend={}, device={}, default_mode={}, default_language={})",
        bound,
        cfg.model_name,
        engine.device_info().backend,
        engine.device_info().name,
        cfg.default_mode.as_str(),
        cfg.default_language,
    );
    eprintln!("  POST /v1/audio/transcriptions  (OpenAI-compatible)");
    eprintln!("  POST /inference                (whisper.cpp-compatible)");
    eprintln!("  GET  /v1/models");
    eprintln!("  GET  /health");
    let shutdown = Arc::new(AtomicBool::new(false));
    serve_with_listener(engine, listener, cfg, shutdown)
}

/// Run the HTTP server on a pre-bound listener until `shutdown` becomes true.
pub fn serve_with_listener(
    mut engine: Engine,
    listener: TcpListener,
    cfg: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let meta = Arc::new(ServerMeta {
        model_id: engine.model().config.model.clone(),
        advertised_model: cfg.model_name,
        backend: engine.device_info().backend.to_string(),
        device: engine.device_info().name.clone(),
        quant: cfg.quant_label,
        default_mode: cfg.default_mode,
        default_language: normalize_language(&cfg.default_language),
        silence_gate: cfg.silence_gate,
        loop_recovery: cfg.loop_recovery,
        api_key: cfg.api_key,
        max_upload_bytes: cfg.max_upload_bytes,
    });

    let (job_tx, job_rx) = mpsc::channel::<TranscribeJob>();
    let accept_shutdown = Arc::clone(&shutdown);
    let accept_meta = Arc::clone(&meta);
    let accept_tx = job_tx.clone();

    let acceptor = thread::spawn(move || {
        for incoming in listener.incoming() {
            if accept_shutdown.load(Ordering::Relaxed) {
                break;
            }
            match incoming {
                Ok(stream) => {
                    let peer = stream
                        .peer_addr()
                        .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 0)));
                    let meta = Arc::clone(&accept_meta);
                    let tx = accept_tx.clone();
                    thread::spawn(move || handle_connection(stream, peer, &meta, &tx));
                }
                Err(_) => {
                    if accept_shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }
        }
    });

    // Drop the local sender so recv_timeout notices if the acceptor exits.
    drop(job_tx);

    while !shutdown.load(Ordering::Relaxed) {
        match job_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(job) => {
                let res = engine.transcribe_with_options(&job.samples, &job.options);
                let _ = job.reply.send(res);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    let _ = acceptor.join();
    Ok(())
}

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: HashMap<String, String>,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

#[derive(Debug)]
pub struct UploadedFile {
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Vec<u8>,
}

#[derive(Debug, Default)]
pub struct MultipartForm {
    pub file: Option<UploadedFile>,
    pub fields: HashMap<String, String>,
}

enum ReadRequestError {
    Empty,
    TooLarge,
    BadRequest(String),
    Io,
}

fn handle_connection(
    stream: TcpStream,
    _peer: SocketAddr,
    meta: &ServerMeta,
    job_tx: &mpsc::Sender<TranscribeJob>,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);

    let req = match read_http_request(&mut reader, &mut writer, meta.max_upload_bytes) {
        Ok(r) => r,
        Err(ReadRequestError::Empty) | Err(ReadRequestError::Io) => return,
        Err(ReadRequestError::TooLarge) => {
            let _ = write_json_error(
                &mut writer,
                413,
                "Payload Too Large",
                "invalid_request_error",
                &format!("request body exceeds {} bytes", meta.max_upload_bytes),
            );
            let _ = writer.shutdown(std::net::Shutdown::Write);
            let _ = reader.get_mut().set_read_timeout(Some(Duration::from_millis(50)));
            let mut sink = [0u8; 8192];
            let mut drained = 0usize;
            while drained < 2 * 1024 * 1024 {
                match std::io::Read::read(reader.get_mut(), &mut sink) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => drained += n,
                }
            }
            return;
        }
        Err(ReadRequestError::BadRequest(msg)) => {
            let _ = write_json_error(&mut writer, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
    };

    if req.method == "OPTIONS" {
        let _ = write_response(&mut writer, 204, "No Content", "text/plain", b"");
        return;
    }

    let norm_path = if req.path.len() > 1 {
        req.path.trim_end_matches('/')
    } else {
        req.path.as_str()
    };

    // Health endpoint is always unauthenticated
    if norm_path == "/health" || norm_path == "/v1/health" {
        if req.method != "GET" {
            let _ = write_json_error(
                &mut writer,
                405,
                "Method Not Allowed",
                "invalid_request_error",
                "expected GET",
            );
            return;
        }
        let body = json!({
            "status": "ok",
            "model": meta.model_id,
            "model_name": meta.advertised_model,
            "backend": meta.backend,
            "device": meta.device,
            "quant": meta.quant,
            "default_mode": meta.default_mode.as_str(),
            "default_language": meta.default_language,
        });
        let _ = write_json(&mut writer, 200, "OK", &body);
        return;
    }

    // Optional Bearer API key check
    if let Some(expected) = &meta.api_key {
        let authorized = req
            .headers
            .get("authorization")
            .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
            .map(|tok| tok.trim() == expected.as_str())
            .unwrap_or(false);
        if !authorized {
            let _ = write_json_error(
                &mut writer,
                401,
                "Unauthorized",
                "authentication_error",
                "missing or invalid Bearer API key",
            );
            return;
        }
    }

    match norm_path {
        "/v1/models" | "/models" => {
            if req.method != "GET" {
                let _ = write_json_error(
                    &mut writer,
                    405,
                    "Method Not Allowed",
                    "invalid_request_error",
                    "expected GET",
                );
                return;
            }
            let mut models = vec![json!({
                "id": meta.advertised_model,
                "object": "model",
                "created": 0,
                "owned_by": "cohere-gpu",
            })];
            if meta.advertised_model != "whisper-1" {
                models.push(json!({
                    "id": "whisper-1",
                    "object": "model",
                    "created": 0,
                    "owned_by": "cohere-gpu",
                }));
            }
            let body = json!({
                "object": "list",
                "data": models,
            });
            let _ = write_json(&mut writer, 200, "OK", &body);
        }
        "/v1/audio/transcriptions" | "/audio/transcriptions" | "/inference" => {
            if req.method != "POST" {
                let _ = write_json_error(
                    &mut writer,
                    405,
                    "Method Not Allowed",
                    "invalid_request_error",
                    "expected POST",
                );
                return;
            }
            handle_transcription(&req, norm_path, meta, job_tx, &mut writer);
        }
        _ => {
            let _ = write_json_error(
                &mut writer,
                404,
                "Not Found",
                "invalid_request_error",
                &format!("unknown endpoint: {}", req.path),
            );
        }
    }
}

fn handle_transcription(
    req: &HttpRequest,
    path: &str,
    meta: &ServerMeta,
    job_tx: &mpsc::Sender<TranscribeJob>,
    writer: &mut TcpStream,
) {
    let t0 = Instant::now();
    let content_type = req.headers.get("content-type").map(|s| s.as_str()).unwrap_or("");

    let (file, fields) = if content_type.to_ascii_lowercase().starts_with("multipart/form-data") {
        let Some(boundary) = extract_boundary(content_type) else {
            let _ = write_json_error(
                writer,
                400,
                "Bad Request",
                "invalid_request_error",
                "missing multipart boundary in Content-Type",
            );
            return;
        };
        match parse_multipart(&req.body, &boundary) {
            Ok(form) => {
                let Some(file) = form.file else {
                    let _ = write_json_error(
                        writer,
                        400,
                        "Bad Request",
                        "invalid_request_error",
                        "missing required 'file' field in multipart upload",
                    );
                    return;
                };
                (file, form.fields)
            }
            Err(msg) => {
                let _ = write_json_error(writer, 400, "Bad Request", "invalid_request_error", &msg);
                return;
            }
        }
    } else {
        if req.body.is_empty() {
            let _ = write_json_error(
                writer,
                400,
                "Bad Request",
                "invalid_request_error",
                "empty request body (expected multipart/form-data or raw audio bytes)",
            );
            return;
        }
        (
            UploadedFile {
                filename: req.query.get("filename").cloned(),
                content_type: (!content_type.is_empty()).then(|| content_type.to_string()),
                data: req.body.clone(),
            },
            HashMap::new(),
        )
    };

    let param = |key: &str| -> Option<&str> {
        fields
            .get(key)
            .or_else(|| req.query.get(key))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
    };

    let response_format = param("response_format").unwrap_or("json").to_ascii_lowercase();
    if !matches!(response_format.as_str(), "json" | "text" | "verbose_json" | "srt" | "vtt") {
        let _ = write_json_error(
            writer,
            400,
            "Bad Request",
            "invalid_request_error",
            &format!(
                "unsupported response_format '{response_format}' (supported: json, text, verbose_json, srt, vtt)"
            ),
        );
        return;
    }

    let language = param("language")
        .map(normalize_language)
        .unwrap_or_else(|| meta.default_language.clone());

    let mode = match param("mode").map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("verbatim") => TranscribeMode::Verbatim,
        Some("clean") => TranscribeMode::Clean,
        Some(other) => {
            let _ = write_json_error(
                writer,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!("unsupported mode '{other}' (expected 'clean' or 'verbatim')"),
            );
            return;
        }
        None => match param("model").map(|s| s.to_ascii_lowercase()) {
            Some(m) if m.ends_with("-verbatim") || m.ends_with(":verbatim") => TranscribeMode::Verbatim,
            Some(m) if m.ends_with("-clean") || m.ends_with(":clean") => TranscribeMode::Clean,
            _ => meta.default_mode,
        },
    };

    let samples = match read_audio_bytes(
        file.data,
        file.filename.as_deref(),
        file.content_type.as_deref(),
    ) {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json_error(
                writer,
                400,
                "Bad Request",
                "invalid_request_error",
                &e.to_string(),
            );
            return;
        }
    };

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let job = TranscribeJob {
        samples,
        options: TranscribeOptions {
            mode,
            language: language.clone(),
            silence_gate: meta.silence_gate,
            loop_recovery: meta.loop_recovery,
        },
        reply: reply_tx,
    };

    if job_tx.send(job).is_err() {
        let _ = write_json_error(
            writer,
            503,
            "Service Unavailable",
            "server_error",
            "inference engine shutting down",
        );
        return;
    }

    let res = match reply_rx.recv() {
        Ok(Ok(r)) => r,
        Ok(Err(Error::InvalidInput(msg))) => {
            let _ = write_json_error(writer, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
        Ok(Err(e)) => {
            let _ = write_json_error(
                writer,
                500,
                "Internal Server Error",
                "server_error",
                &e.to_string(),
            );
            return;
        }
        Err(_) => {
            let _ = write_json_error(
                writer,
                503,
                "Service Unavailable",
                "server_error",
                "inference engine unavailable",
            );
            return;
        }
    };

    let wall_s = t0.elapsed().as_secs_f64();
    let rtfx = if wall_s > 1e-9 { res.duration_s / wall_s } else { 0.0 };
    eprintln!(
        "POST {path} 200 | {:.2} s audio -> {:.1} ms ({:.0}x RT) | lang={} mode={} | {} tok",
        res.duration_s,
        wall_s * 1000.0,
        rtfx,
        res.language,
        mode.as_str(),
        res.timing.tokens,
    );

    match response_format.as_str() {
        "json" => {
            let body = json!({ "text": res.text });
            let _ = write_json(writer, 200, "OK", &body);
        }
        "text" => {
            let _ = write_response(writer, 200, "OK", "text/plain; charset=utf-8", res.text.as_bytes());
        }
        "verbose_json" => {
            let segments: Vec<_> = res
                .segments
                .iter()
                .enumerate()
                .map(|(i, seg)| {
                    json!({
                        "id": i,
                        "seek": 0,
                        "start": (seg.start_s * 1000.0).round() / 1000.0,
                        "end": (seg.end_s * 1000.0).round() / 1000.0,
                        "text": seg.text,
                    })
                })
                .collect();
            let body = json!({
                "task": "transcribe",
                "language": res.language,
                "duration": (res.duration_s * 1000.0).round() / 1000.0,
                "text": res.text,
                "segments": segments,
            });
            let _ = write_json(writer, 200, "OK", &body);
        }
        "srt" => {
            let srt = format_srt(&res);
            let _ = write_response(writer, 200, "OK", "text/plain; charset=utf-8", srt.as_bytes());
        }
        "vtt" => {
            let vtt = format_vtt(&res);
            let _ = write_response(writer, 200, "OK", "text/vtt; charset=utf-8", vtt.as_bytes());
        }
        _ => unreachable!(),
    }
}

fn format_timestamp(seconds: f64, decimal_sep: char) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02}{decimal_sep}{ms:03}")
}

pub fn format_srt(res: &TranscribeResult) -> String {
    if res.segments.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (i, seg) in res.segments.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            format_timestamp(seg.start_s, ','),
            format_timestamp(seg.end_s, ','),
            seg.text
        ));
    }
    out
}

pub fn format_vtt(res: &TranscribeResult) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for seg in &res.segments {
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            format_timestamp(seg.start_s, '.'),
            format_timestamp(seg.end_s, '.'),
            seg.text
        ));
    }
    out
}

fn read_http_request<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    max_body_bytes: usize,
) -> std::result::Result<HttpRequest, ReadRequestError> {
    let mut line = String::new();
    let n = reader.read_line(&mut line).map_err(|_| ReadRequestError::Io)?;
    if n == 0 {
        return Err(ReadRequestError::Empty);
    }
    let mut total_header_bytes = n;
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("malformed request line".into()))?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("missing request path".into()))?;
    let (raw_path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), parse_query_string(q)),
        None => (target.to_string(), HashMap::new()),
    };

    let mut headers = HashMap::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|_| ReadRequestError::Io)?;
        if n == 0 {
            return Err(ReadRequestError::BadRequest("unexpected EOF in headers".into()));
        }
        total_header_bytes += n;
        if total_header_bytes > MAX_HEADER_BYTES {
            return Err(ReadRequestError::BadRequest("headers too large".into()));
        }
        let h = line.trim_end_matches(&['\r', '\n'][..]);
        if h.is_empty() {
            break;
        }
        if let Some((name, val)) = h.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), val.trim().to_string());
        }
    }

    // Immediately honor `Expect: 100-continue` so `curl -F` doesn't wait 1s before sending the body.
    if headers
        .get("expect")
        .map(|v| v.to_ascii_lowercase().contains("100-continue"))
        .unwrap_or(false)
    {
        if let Some(cl) = headers.get("content-length").and_then(|v| v.parse::<usize>().ok()) {
            if cl > max_body_bytes {
                return Err(ReadRequestError::TooLarge);
            }
        }
        writer
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|_| ReadRequestError::Io)?;
        writer.flush().map_err(|_| ReadRequestError::Io)?;
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let body = if is_chunked {
        read_chunked_body(reader, max_body_bytes)?
    } else if let Some(cl_str) = headers.get("content-length") {
        let cl = cl_str
            .parse::<usize>()
            .map_err(|_| ReadRequestError::BadRequest("invalid Content-Length".into()))?;
        if cl > max_body_bytes {
            return Err(ReadRequestError::TooLarge);
        }
        let mut buf = vec![0u8; cl];
        reader.read_exact(&mut buf).map_err(|_| ReadRequestError::Io)?;
        buf
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method,
        path: raw_path,
        query,
        headers,
        body,
    })
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> std::result::Result<Vec<u8>, ReadRequestError> {
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|_| ReadRequestError::Io)?;
        if n == 0 {
            return Err(ReadRequestError::BadRequest("unexpected EOF in chunked body".into()));
        }
        let size_str = line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_size = usize::from_str_radix(size_str, 16)
            .map_err(|_| ReadRequestError::BadRequest("invalid chunk size".into()))?;
        if chunk_size == 0 {
            // Drain any trailing headers until blank line
            loop {
                line.clear();
                let m = reader.read_line(&mut line).map_err(|_| ReadRequestError::Io)?;
                if m == 0 || line.trim_end_matches(&['\r', '\n'][..]).is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > max_body_bytes {
            return Err(ReadRequestError::TooLarge);
        }
        let old_len = out.len();
        out.resize(old_len + chunk_size, 0);
        reader
            .read_exact(&mut out[old_len..])
            .map_err(|_| ReadRequestError::Io)?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| ReadRequestError::Io)?;
    }
    Ok(out)
}

fn parse_query_string(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        map.insert(k, v);
    }
    map
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn extract_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';').skip(1) {
        let p = part.trim();
        if let Some((k, v)) = p.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let b = v.trim().trim_matches('"');
                if !b.is_empty() {
                    return Some(b.to_string());
                }
            }
        }
    }
    None
}

pub fn parse_multipart(body: &[u8], boundary: &str) -> std::result::Result<MultipartForm, String> {
    let delim = format!("--{boundary}").into_bytes();
    let mut form = MultipartForm::default();

    let Some(mut pos) = find_subslice(body, &delim) else {
        return Err("multipart boundary not found in body".into());
    };
    pos += delim.len();

    while pos < body.len() {
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        } else {
            return Err("malformed multipart boundary terminator".into());
        }

        let next_rel = find_subslice(&body[pos..], &delim)
            .ok_or_else(|| "unterminated multipart part".to_string())?;
        let mut part = &body[pos..pos + next_rel];
        pos += next_rel + delim.len();

        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        } else if part.ends_with(b"\n") {
            part = &part[..part.len() - 1];
        }

        let (hdr_bytes, data) = if let Some(idx) = find_subslice(part, b"\r\n\r\n") {
            (&part[..idx], &part[idx + 4..])
        } else if let Some(idx) = find_subslice(part, b"\n\n") {
            (&part[..idx], &part[idx + 2..])
        } else {
            return Err("multipart part missing header separator".into());
        };

        let hdr_str = String::from_utf8_lossy(hdr_bytes);
        let mut disposition = None;
        let mut part_ct = None;
        for line in hdr_str.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                if kl == "content-disposition" {
                    disposition = Some(v.trim().to_string());
                } else if kl == "content-type" {
                    part_ct = Some(v.trim().to_string());
                }
            }
        }

        let Some(disp) = disposition else {
            continue;
        };
        let name = extract_disposition_param(&disp, "name");
        let filename = extract_disposition_param(&disp, "filename");

        match name.as_deref() {
            Some("file") | Some("audio") => {
                form.file = Some(UploadedFile {
                    filename,
                    content_type: part_ct,
                    data: data.to_vec(),
                });
            }
            Some(field_name) => {
                if filename.is_some() && form.file.is_none() {
                    form.file = Some(UploadedFile {
                        filename,
                        content_type: part_ct,
                        data: data.to_vec(),
                    });
                } else {
                    form.fields.insert(
                        field_name.to_string(),
                        String::from_utf8_lossy(data).into_owned(),
                    );
                }
            }
            None => {}
        }
    }

    Ok(form)
}

fn extract_disposition_param(disp: &str, key: &str) -> Option<String> {
    for part in disp.split(';').skip(1) {
        let p = part.trim();
        if let Some((k, v)) = p.split_once('=') {
            if k.trim().eq_ignore_ascii_case(key) {
                let v = v.trim();
                let unquoted = if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
                    &v[1..v.len() - 1]
                } else {
                    v
                };
                return Some(unquoted.to_string());
            }
        }
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn write_json(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    value: &serde_json::Value,
) -> std::io::Result<()> {
    let payload = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    write_response(writer, status, reason, "application/json; charset=utf-8", &payload)
}

fn write_json_error(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    err_type: &str,
    message: &str,
) -> std::io::Result<()> {
    let body = json!({
        "error": {
            "message": message,
            "type": err_type,
        }
    });
    write_json(writer, status, reason, &body)
}

fn write_response(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    writer.write_all(header.as_bytes())?;
    if !body.is_empty() {
        writer.write_all(body)?;
    }
    writer.flush()
}
