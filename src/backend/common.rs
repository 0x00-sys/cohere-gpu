use half::f16;
use rayon::prelude::*;

/// Quantization mode for decoder linear projections (encoder always stays in fp16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Int4,
    Int8,
    Fp16,
}

impl std::str::FromStr for QuantMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "int4" | "q4" | "4bit" => Ok(Self::Int4),
            "int8" | "q8" | "8bit" => Ok(Self::Int8),
            "fp16" | "f16" | "none" => Ok(Self::Fp16),
            _ => Err(format!("unknown quantization mode '{s}' (expected int4, int8, or fp16)")),
        }
    }
}

/// Precomputed windowed DFT tables: cos[win][nb], sin[win][nb] where nb = n_fft / 2 + 1.
pub fn compute_dft_tables(win: &[f32], n_fft: usize) -> (Vec<f32>, Vec<f32>) {
    let nb = n_fft / 2 + 1;
    let left = (n_fft - win.len()) / 2;
    let mut cos_t = vec![0.0f32; win.len() * nb];
    let mut sin_t = vec![0.0f32; win.len() * nb];
    for i in 0..win.len() {
        let w = win[i] as f64;
        for k in 0..nb {
            let a = 2.0 * std::f64::consts::PI * (k as f64) * ((i + left) as f64) / (n_fft as f64);
            cos_t[i * nb + k] = (w * a.cos()) as f32;
            sin_t[i * nb + k] = (w * a.sin()) as f32;
        }
    }
    (cos_t, sin_t)
}

/// Precomputed RoPE cos/sin tables matching PyTorch fp32 inv_freq rounding.
pub fn compute_rope_tables(positions: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_t = vec![0.0f32; positions * half];
    let mut sin_t = vec![0.0f32; positions * half];
    for p in 0..positions {
        for i in 0..half {
            let inv = (1.0f64 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32;
            let a = (p as f32) * inv;
            cos_t[p * half + i] = a.cos();
            sin_t[p * half + i] = a.sin();
        }
    }
    (cos_t, sin_t)
}

/// Precomputed RoPE tables packed as interleaved (cos, sin) float2 pairs.
pub fn compute_rope_tables_packed(positions: usize, head_dim: usize, theta: f64) -> Vec<[f32; 2]> {
    let half = head_dim / 2;
    let mut cs = vec![[0.0f32; 2]; positions * half];
    for p in 0..positions {
        for i in 0..half {
            let inv = (1.0f64 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32;
            let a = (p as f32) * inv;
            cs[p * half + i] = [a.cos(), a.sin()];
        }
    }
    cs
}

/// Precomputed 512-point real FFT twiddles W_N^k = (cos(-2*pi*k/N), sin(-2*pi*k/N)) for k in 0..N/2.
pub fn compute_fft_twiddles(n_fft: usize) -> Vec<[f32; 2]> {
    let half = n_fft / 2;
    let mut tw = vec![[0.0f32; 2]; half];
    for k in 0..half {
        let a = -2.0 * std::f64::consts::PI * (k as f64) / (n_fft as f64);
        tw[k] = [a.cos() as f32, a.sin() as f32];
    }
    tw
}

/// Sparse non-zero [k_start, k_end) bin ranges for each mel filter row.
pub fn compute_mel_bin_ranges(filters: &[f32], bins: usize, nb: usize) -> Vec<[i32; 2]> {
    let mut ranges = vec![[0i32; 2]; bins];
    for b in 0..bins {
        let mut lo = nb;
        let mut hi = 0usize;
        for k in 0..nb {
            if filters[b * nb + k] != 0.0 {
                if k < lo {
                    lo = k;
                }
                hi = k + 1;
            }
        }
        if lo < hi {
            ranges[b] = [lo as i32, hi as i32];
        }
    }
    ranges
}

/// Transpose depthwise/conv weights from [C][KS] to [KS][C] for coalesced GPU loads.
pub fn transpose_conv_weights(src: &[f32], channels: usize, ks: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; ks * channels];
    for k in 0..ks {
        for c in 0..channels {
            dst[k * channels + c] = src[c * ks + k];
        }
    }
    dst
}

/// Group-32 asymmetric 4-bit quantization: w = q * scale + offset, q in 0..15.
/// Packed layout per group of 32: 16 bytes where byte j stores elem[j] in low nibble and elem[j+16] in high nibble.
/// Scales/offsets stored as packed f16 pairs [scale, offset] per group.
pub fn quantize_matrix_q4(weights: &[f16], rows: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(k % 32, 0);
    let groups = k / 32;
    let mut q_out = vec![0u8; rows * groups * 16];
    let mut sm_out = vec![0u16; rows * groups * 2];

    q_out
        .par_chunks_mut(groups * 16)
        .zip(sm_out.par_chunks_mut(groups * 2))
        .enumerate()
        .for_each(|(row, (q_row, sm_row))| {
            let w_row = &weights[row * k..(row + 1) * k];
            for g in 0..groups {
                let wg = &w_row[g * 32..(g + 1) * 32];
                let mut lo = 65504.0f32;
                let mut hi = -65504.0f32;
                for &v in wg {
                    let f = v.to_f32();
                    if f < lo {
                        lo = f;
                    }
                    if f > hi {
                        hi = f;
                    }
                }
                let scale_h = f16::from_f32((hi - lo) / 15.0);
                let offset_h = f16::from_f32(lo);
                let scale = scale_h.to_f32();
                let offset = offset_h.to_f32();
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };

                let qg = &mut q_row[g * 16..(g + 1) * 16];
                for j in 0..16 {
                    let a = ((wg[j].to_f32() - offset) * inv).round().clamp(0.0, 15.0) as u8;
                    let b = ((wg[j + 16].to_f32() - offset) * inv).round().clamp(0.0, 15.0) as u8;
                    qg[j] = a | (b << 4);
                }
                sm_row[g * 2] = scale_h.to_bits();
                sm_row[g * 2 + 1] = offset_h.to_bits();
            }
        });

    (q_out, sm_out)
}

/// Per-row symmetric int8 quantization: w = q * scale, q in -127..127.
pub fn quantize_matrix_q8(weights: &[f16], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q_out = vec![0i8; rows * k];
    let mut s_out = vec![0.0f32; rows];

    q_out
        .par_chunks_mut(k)
        .zip(s_out.par_iter_mut())
        .enumerate()
        .for_each(|(row, (q_row, scale_slot))| {
            let w_row = &weights[row * k..(row + 1) * k];
            let mut mx = 0.0f32;
            for &v in w_row {
                let a = v.to_f32().abs();
                if a > mx {
                    mx = a;
                }
            }
            let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
            for j in 0..k {
                q_row[j] = (w_row[j].to_f32() * inv).round().clamp(-127.0, 127.0) as i8;
            }
            *scale_slot = mx / 127.0;
        });

    (q_out, s_out)
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
