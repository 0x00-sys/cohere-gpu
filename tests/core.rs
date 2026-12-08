use half::f16;

use cohere_gpu::audio::{find_quiet_split, is_silent, read_audio_bytes, split_audio, SILENCE_PEAK_THRESHOLD};
use cohere_gpu::backend::common::{
    compute_dft_tables, compute_rope_tables, quantize_matrix_q4, quantize_matrix_q8,
};
use cohere_gpu::model::{is_supported_language, normalize_language, MelConfig};
use cohere_gpu::server::{extract_boundary, format_srt, format_vtt, parse_multipart};
use cohere_gpu::{has_repetition_loop, TranscribeResult, TranscriptSegment};

#[test]
fn q4_quantization_roundtrip_accuracy() {
    let rows = 16;
    let k = 128;
    let mut weights = Vec::with_capacity(rows * k);
    for i in 0..(rows * k) {
        let v = ((i as f32 * 0.137).sin()) * 0.5;
        weights.push(f16::from_f32(v));
    }
    let (q, sm) = quantize_matrix_q4(&weights, rows, k);
    let groups = k / 32;
    assert_eq!(q.len(), rows * groups * 16);
    assert_eq!(sm.len(), rows * groups * 2);

    let mut max_err = 0.0f32;
    for r in 0..rows {
        for g in 0..groups {
            let scale = f16::from_bits(sm[(r * groups + g) * 2]).to_f32();
            let offset = f16::from_bits(sm[(r * groups + g) * 2 + 1]).to_f32();
            for j in 0..16 {
                let byte = q[(r * groups + g) * 16 + j];
                let lo = (byte & 15) as f32 * scale + offset;
                let hi = (byte >> 4) as f32 * scale + offset;
                let e0 = (lo - weights[r * k + g * 32 + j].to_f32()).abs();
                let e1 = (hi - weights[r * k + g * 32 + j + 16].to_f32()).abs();
                max_err = max_err.max(e0).max(e1);
            }
        }
    }
    assert!(max_err < 0.04, "unexpected q4 reconstruction error: {max_err}");
}

#[test]
fn q8_quantization_roundtrip_accuracy() {
    let rows = 8;
    let k = 256;
    let weights: Vec<f16> = (0..(rows * k))
        .map(|i| f16::from_f32(((i as f32) * 0.213).cos() * 0.75))
        .collect();
    let (q, s) = quantize_matrix_q8(&weights, rows, k);
    assert_eq!(q.len(), rows * k);
    assert_eq!(s.len(), rows);

    let mut max_err = 0.0f32;
    for r in 0..rows {
        for j in 0..k {
            let recon = q[r * k + j] as f32 * s[r];
            max_err = max_err.max((recon - weights[r * k + j].to_f32()).abs());
        }
    }
    assert!(max_err < 0.006, "unexpected q8 reconstruction error: {max_err}");
}

#[test]
fn tables_and_chunk_splitter() {
    let win = vec![1.0f32; 400];
    let (c, s) = compute_dft_tables(&win, 512);
    assert_eq!(c.len(), 400 * 257);
    assert_eq!(s.len(), 400 * 257);

    let (rc, rs) = compute_rope_tables(128, 96, 10000.0);
    assert_eq!(rc.len(), 128 * 48);
    assert_eq!(rs.len(), 128 * 48);
    assert!((rc[0] - 1.0).abs() < 1e-6);
    assert!(rs[0].abs() < 1e-6);

    let cfg = MelConfig {
        n_fft: 512,
        hop: 160,
        win: 400,
        bins: 128,
        preemphasis: 0.97,
        log_guard: 2.0f64.powi(-24),
        norm_eps: 1e-5,
        max_clip_s: 35.0,
        overlap_s: 5.0,
        min_energy_window: 1600,
    };
    let short = vec![0.1f32; 16000 * 10];
    assert_eq!(split_audio(&short, &cfg).len(), 1);

    let mut long = vec![0.5f32; 16000 * 50];
    // Insert a quiet region at 32 s
    for s in &mut long[16000 * 32..16000 * 33] {
        *s = 0.0;
    }
    let chunks = split_audio(&long, &cfg);
    assert_eq!(chunks.len(), 2);
    assert!(chunks[0].len() >= 16000 * 31 && chunks[0].len() <= 16000 * 33);
}

#[test]
fn silence_gate_and_quiet_split() {
    assert!(is_silent(&[]));
    assert!(is_silent(&vec![0.0f32; 16000]));
    assert!(is_silent(&vec![SILENCE_PEAK_THRESHOLD * 0.5; 1024]));
    assert!(!is_silent(&vec![0.05f32; 1024]));

    let mut wave = vec![0.4f32; 16000 * 10];
    for s in &mut wave[16000 * 6..16000 * 6 + 3200] {
        *s = 0.0001;
    }
    let split = find_quiet_split(&wave, 1600);
    assert!(split >= 16000 * 6 && split <= 16000 * 6 + 3200);
}

#[test]
fn repetition_loop_detector() {
    let eos = 3;
    // Normal transcript with brief repeated phrase (should NOT trigger)
    let normal = vec![10, 20, 30, 40, 20, 30, 40, 50, 60, 70, 80, 90, eos];
    assert!(!has_repetition_loop(&normal, 256, eos));

    // Single-token stutter 8x (should trigger)
    let stutter = vec![10, 42, 42, 42, 42, 42, 42, 42, 42, eos];
    assert!(has_repetition_loop(&stutter, 256, eos));

    // Multi-token phrase loop 4x (should trigger)
    let mut phrase_loop = vec![11, 12];
    for _ in 0..4 {
        phrase_loop.extend_from_slice(&[100, 101, 102, 103, 104]);
    }
    phrase_loop.push(eos);
    assert!(has_repetition_loop(&phrase_loop, 256, eos));

    // Decode cap reached without EOS (should trigger)
    let capped: Vec<i32> = (100..200).collect();
    assert!(has_repetition_loop(&capped, 100, eos));
    // Same length ending cleanly in EOS (should NOT trigger)
    let mut clean_at_cap: Vec<i32> = (100..199).collect();
    clean_at_cap.push(eos);
    assert!(!has_repetition_loop(&clean_at_cap, 100, eos));
}

#[test]
fn language_normalization() {
    assert_eq!(normalize_language(""), "auto");
    assert_eq!(normalize_language("auto"), "auto");
    assert_eq!(normalize_language("en-US"), "en");
    assert_eq!(normalize_language("zh-Hans"), "zh");
    assert_eq!(normalize_language("pt_BR"), "pt");
    assert_eq!(normalize_language("French"), "fr");
    assert_eq!(normalize_language("Japanese"), "ja");
    assert!(is_supported_language("auto"));
    assert!(is_supported_language("en"));
    assert!(is_supported_language("ar"));
    assert!(!is_supported_language("xx"));
}

#[test]
fn multipart_and_subtitle_formatting() {
    let ct = r#"multipart/form-data; boundary="----TestBoundary123""#;
    let boundary = extract_boundary(ct).expect("boundary");
    assert_eq!(boundary, "----TestBoundary123");

    let mut body = Vec::new();
    body.extend_from_slice(b"------TestBoundary123\r\n");
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"model\"\r\n\r\n");
    body.extend_from_slice(b"whisper-1\r\n");
    body.extend_from_slice(b"------TestBoundary123\r\n");
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"language\"\r\n\r\n");
    body.extend_from_slice(b"en-US\r\n");
    body.extend_from_slice(b"------TestBoundary123\r\n");
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\
          Content-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(b"\x00\x01\xFF\xFEwavbytes");
    body.extend_from_slice(b"\r\n------TestBoundary123--\r\n");

    let form = parse_multipart(&body, &boundary).expect("valid multipart");
    assert_eq!(form.fields.get("model").map(String::as_str), Some("whisper-1"));
    assert_eq!(form.fields.get("language").map(String::as_str), Some("en-US"));
    let file = form.file.expect("file present");
    assert_eq!(file.filename.as_deref(), Some("clip.wav"));
    assert_eq!(file.content_type.as_deref(), Some("audio/wav"));
    assert_eq!(file.data, b"\x00\x01\xFF\xFEwavbytes");

    let res = TranscribeResult {
        text: "Hello world.".into(),
        duration_s: 3.25,
        language: "en".into(),
        segments: vec![TranscriptSegment {
            start_s: 0.0,
            end_s: 3.25,
            text: "Hello world.".into(),
        }],
        ..Default::default()
    };
    let srt = format_srt(&res);
    assert!(srt.contains("00:00:00,000 --> 00:00:03,250"));
    assert!(srt.contains("Hello world."));
    let vtt = format_vtt(&res);
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(vtt.contains("00:00:00.000 --> 00:00:03.250"));
}

#[test]
fn read_audio_bytes_pcm_and_wav() {
    // Raw 16 kHz s16le PCM
    let mut pcm = Vec::new();
    for v in [0i16, 16384, -16384, 32767] {
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    let samples = read_audio_bytes(pcm, Some("mic.pcm"), Some("audio/pcm")).expect("pcm decode");
    assert_eq!(samples.len(), 4);
    assert!((samples[1] - 0.5).abs() < 1e-4);
    assert!((samples[2] + 0.5).abs() < 1e-4);

    // Minimal valid 16 kHz mono 16-bit WAV with no filename/content-type (magic-byte sniffed)
    let num_samples: u32 = 160;
    let data_bytes = num_samples * 2;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16000u32.to_le_bytes()); // rate
    wav.extend_from_slice(&32000u32.to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let v = (((i as f32) * 0.1).sin() * 16384.0) as i16;
        wav.extend_from_slice(&v.to_le_bytes());
    }
    let decoded = read_audio_bytes(wav, None, None).expect("wav magic decode");
    assert_eq!(decoded.len(), num_samples as usize);
    assert!(!is_silent(&decoded));
}
