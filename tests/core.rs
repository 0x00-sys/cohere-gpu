use half::f16;

use cohere_gpu::audio::split_audio;
use cohere_gpu::backend::common::{
    compute_dft_tables, compute_rope_tables, quantize_matrix_q4, quantize_matrix_q8,
};
use cohere_gpu::model::MelConfig;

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
