use std::sync::Arc;
use std::time::Instant;

use half::f16;
use rayon::prelude::*;

use crate::backend::common::{
    compute_dft_tables, compute_rope_tables, quantize_matrix_q4, quantize_matrix_q8, sigmoid, silu,
    QuantMode,
};
use crate::backend::{Backend, BackendKind, ChunkOutput, ChunkTiming, DeviceInfo};
use crate::error::Result;
use crate::model::Model;

enum DecMatrix {
    Fp16 {
        rows: usize,
        k: usize,
        w: Vec<f32>,
    },
    Int8 {
        rows: usize,
        k: usize,
        q: Vec<i8>,
        s: Vec<f32>,
    },
    Int4 {
        rows: usize,
        k: usize,
        q: Vec<u8>,
        sm: Vec<(f32, f32)>,
    },
}

impl DecMatrix {
    fn from_model(model: &Model, name: &str, quant: QuantMode) -> Result<Self> {
        let entry = model.entry(name)?;
        let rows = entry.shape[0];
        let k = entry.shape[1];
        let w16 = model.f16_slice(name)?;
        Ok(match quant {
            QuantMode::Fp16 => Self::Fp16 {
                rows,
                k,
                w: w16.iter().map(|v| v.to_f32()).collect(),
            },
            QuantMode::Int8 => {
                let (q, s) = quantize_matrix_q8(w16, rows, k);
                Self::Int8 { rows, k, q, s }
            }
            QuantMode::Int4 => {
                let (q, sm_bits) = quantize_matrix_q4(w16, rows, k);
                let sm = sm_bits
                    .chunks_exact(2)
                    .map(|p| (f16::from_bits(p[0]).to_f32(), f16::from_bits(p[1]).to_f32()))
                    .collect();
                Self::Int4 { rows, k, q, sm }
            }
        })
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Fp16 { rows, k, w } => {
                let k = *k;
                out[..*rows].par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let wr = &w[r * k..(r + 1) * k];
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += wr[i] * x[i];
                    }
                    *dst = acc;
                });
            }
            Self::Int8 { rows, k, q, s } => {
                let k = *k;
                out[..*rows].par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let qr = &q[r * k..(r + 1) * k];
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += (qr[i] as f32) * x[i];
                    }
                    *dst = acc * s[r];
                });
            }
            Self::Int4 { rows, k, q, sm } => {
                let groups = *k / 32;
                out[..*rows].par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let mut acc = 0.0f32;
                    for g in 0..groups {
                        let qg = &q[(r * groups + g) * 16..(r * groups + g + 1) * 16];
                        let (scale, offset) = sm[r * groups + g];
                        let xg = &x[g * 32..(g + 1) * 32];
                        let mut d = 0.0f32;
                        let mut xsum = 0.0f32;
                        for j in 0..16 {
                            let b = qg[j];
                            let x0 = xg[j];
                            let x1 = xg[j + 16];
                            d += (b & 15) as f32 * x0 + (b >> 4) as f32 * x1;
                            xsum += x0 + x1;
                        }
                        acc += scale * d + offset * xsum;
                    }
                    *dst = acc;
                });
            }
        }
    }
}

struct DecLayer {
    qkv: DecMatrix,
    self_o: DecMatrix,
    cross_q: DecMatrix,
    cross_o: DecMatrix,
    mlp_gu: DecMatrix,
    mlp_down: DecMatrix,
}

pub struct CpuBackend {
    model: Arc<Model>,
    info: DeviceInfo,
    mel_cos: Vec<f32>,
    mel_sin: Vec<f32>,
    enc_cos: Vec<f32>,
    enc_sin: Vec<f32>,
    dec_cos: Vec<f32>,
    dec_sin: Vec<f32>,
    dec_layers: Vec<DecLayer>,
    dec_head: DecMatrix,
}

pub fn enumerate_devices() -> Vec<DeviceInfo> {
    let threads = rayon::current_num_threads();
    vec![DeviceInfo {
        backend: BackendKind::Cpu,
        index: 0,
        name: format!("CPU ({threads} threads)"),
        vendor: "Host".into(),
        vram_bytes: 0,
        details: "Rayon multi-threaded fallback".into(),
    }]
}

impl CpuBackend {
    pub fn new(model: Arc<Model>, quant: QuantMode) -> Result<Self> {
        let cfg = &model.config;
        let win = model.f32_slice("mel.window")?;
        let (mel_cos, mel_sin) = compute_dft_tables(win, cfg.mel.n_fft);

        let max_frames = (cfg.mel.max_clip_s * 16000.0) as usize / cfg.mel.hop + 1;
        let max_t1 = (max_frames - 1) / 2 + 1;
        let max_t2 = (max_t1 - 1) / 2 + 1;
        let max_t3 = (max_t2 - 1) / 2 + 1;

        let (enc_cos, enc_sin) = compute_rope_tables(max_t3 + 8, cfg.encoder.head_dim(), cfg.encoder.rope_theta);
        let (dec_cos, dec_sin) = compute_rope_tables(cfg.max_length + 8, cfg.decoder.head_dim, cfg.decoder.rope_theta);

        let mut dec_layers = Vec::with_capacity(cfg.decoder.layers);
        for i in 0..cfg.decoder.layers {
            let o = format!("dec.{i}.");
            dec_layers.push(DecLayer {
                qkv: DecMatrix::from_model(&model, &format!("{o}self.qkv.w"), quant)?,
                self_o: DecMatrix::from_model(&model, &format!("{o}self.o.w"), quant)?,
                cross_q: DecMatrix::from_model(&model, &format!("{o}cross.q.w"), quant)?,
                cross_o: DecMatrix::from_model(&model, &format!("{o}cross.o.w"), quant)?,
                mlp_gu: DecMatrix::from_model(&model, &format!("{o}mlp.gu.w"), quant)?,
                mlp_down: DecMatrix::from_model(&model, &format!("{o}mlp.down.w"), quant)?,
            });
        }
        let dec_head = DecMatrix::from_model(&model, "dec.embed", quant)?;
        let info = enumerate_devices().into_iter().next().unwrap();

        Ok(Self {
            model,
            info,
            mel_cos,
            mel_sin,
            enc_cos,
            enc_sin,
            dec_cos,
            dec_sin,
            dec_layers,
            dec_head,
        })
    }

    fn compute_mel(&self, audio: &[f32]) -> Result<(Vec<f32>, usize)> {
        let mc = &self.model.config.mel;
        let t_frames = audio.len() / mc.hop;
        let win = mc.win;
        let nb = mc.n_fft / 2 + 1;
        let bins = mc.bins;
        let preemph = mc.preemphasis as f32;
        let log_guard = mc.log_guard as f32;
        let filters = self.model.f32_slice("mel.filters")?;

        let mut mel = vec![0.0f32; t_frames * bins];
        mel.par_chunks_mut(bins).enumerate().for_each(|(f, row)| {
            let s0 = (f * mc.hop) as isize - (win / 2) as isize;
            let mut xs = vec![0.0f32; win];
            for i in 0..win {
                let t = s0 + i as isize;
                if t == 0 {
                    xs[i] = audio[0];
                } else if t > 0 && (t as usize) < audio.len() {
                    let u = t as usize;
                    xs[i] = audio[u] - preemph * audio[u - 1];
                }
            }
            let mut pw = vec![0.0f32; nb];
            for k in 0..nb {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for i in 0..win {
                    let x = xs[i];
                    re += x * self.mel_cos[i * nb + k];
                    im += x * self.mel_sin[i * nb + k];
                }
                pw[k] = re * re + im * im;
            }
            for b in 0..bins {
                let fb = &filters[b * nb..(b + 1) * nb];
                let mut acc = 0.0f32;
                for k in 0..nb {
                    acc += pw[k] * fb[k];
                }
                row[b] = (acc + log_guard).ln();
            }
        });

        let eps = mc.norm_eps as f32;
        for b in 0..bins {
            let mut mean = 0.0f32;
            for f in 0..t_frames {
                mean += mel[f * bins + b];
            }
            mean /= t_frames as f32;
            let mut var = 0.0f32;
            for f in 0..t_frames {
                let d = mel[f * bins + b] - mean;
                var += d * d;
            }
            let inv = 1.0 / ((var / (t_frames - 1) as f32).sqrt() + eps);
            for f in 0..t_frames {
                let idx = f * bins + b;
                mel[idx] = (mel[idx] - mean) * inv;
            }
        }
        Ok((mel, t_frames))
    }

    fn linear_f16(&self, x: &[f32], w_name: &str, bias_name: Option<&str>, m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
        let w = self.model.f16_slice(w_name)?;
        let bias = match bias_name {
            Some(b) => Some(self.model.f32_slice(b)?),
            None => None,
        };
        let mut out = vec![0.0f32; m * n];
        out.par_chunks_mut(n).enumerate().for_each(|(row, dst)| {
            let xr = &x[row * k..(row + 1) * k];
            for col in 0..n {
                let wr = &w[col * k..(col + 1) * k];
                let mut acc = bias.map_or(0.0, |b| b[col]);
                for j in 0..k {
                    acc += xr[j] * wr[j].to_f32();
                }
                dst[col] = acc;
            }
        });
        Ok(out)
    }

    fn run_encoder(&self, mel: &[f32], t_frames: usize) -> Result<(Vec<f32>, usize)> {
        let ec = &self.model.config.encoder;
        let bins = self.model.config.mel.bins;
        let sub_ch = ec.sub_channels;
        let t1 = (t_frames - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;

        // sub_conv0: [T, bins] -> [T1, bins/2, sub_ch]
        let f1 = bins / 2;
        let w0 = self.model.f32_slice("sub.conv0.w")?;
        let b0 = self.model.f32_slice("sub.conv0.b")?;
        let mut sub0 = vec![0.0f32; t1 * f1 * sub_ch];
        sub0.par_chunks_mut(f1 * sub_ch).enumerate().for_each(|(t, slice)| {
            for f in 0..f1 {
                for c in 0..sub_ch {
                    let mut acc = b0[c];
                    for dt in 0..3isize {
                        let ti = 2 * t as isize + dt - 1;
                        if ti < 0 || ti as usize >= t_frames {
                            continue;
                        }
                        for df in 0..3isize {
                            let fi = 2 * f as isize + df - 1;
                            if fi < 0 || fi as usize >= bins {
                                continue;
                            }
                            acc += w0[c * 9 + (dt * 3 + df) as usize] * mel[ti as usize * bins + fi as usize];
                        }
                    }
                    slice[f * sub_ch + c] = silu(acc);
                }
            }
        });

        let sub_dw = |input: &[f32], ti_len: usize, to_len: usize, fi_len: usize, wn: &str, bn: &str| -> Result<Vec<f32>> {
            let fo_len = fi_len / 2;
            let w = self.model.f32_slice(wn)?;
            let b = self.model.f32_slice(bn)?;
            let mut out = vec![0.0f32; to_len * fo_len * sub_ch];
            out.par_chunks_mut(fo_len * sub_ch).enumerate().for_each(|(t, slice)| {
                for f in 0..fo_len {
                    for c in 0..sub_ch {
                        let mut acc = b[c];
                        for dt in 0..3isize {
                            let ti = 2 * t as isize + dt - 1;
                            if ti < 0 || ti as usize >= ti_len {
                                continue;
                            }
                            for df in 0..3isize {
                                let fi = 2 * f as isize + df - 1;
                                if fi < 0 || fi as usize >= fi_len {
                                    continue;
                                }
                                acc += w[c * 9 + (dt * 3 + df) as usize]
                                    * input[(ti as usize * fi_len + fi as usize) * sub_ch + c];
                            }
                        }
                        slice[f * sub_ch + c] = acc;
                    }
                }
            });
            Ok(out)
        };

        let f2 = f1 / 2;
        let sub1 = sub_dw(&sub0, t1, t2, f1, "sub.dw1.w", "sub.dw1.b")?;
        let mut sub1p = self.linear_f16(&sub1, "sub.pw1.w", Some("sub.pw1.b"), t2 * f2, sub_ch, sub_ch)?;
        sub1p.par_iter_mut().for_each(|v| *v = silu(*v));

        let f3 = f2 / 2;
        let sub2 = sub_dw(&sub1p, t2, t3, f2, "sub.dw2.w", "sub.dw2.b")?;
        let mut sub2p = self.linear_f16(&sub2, "sub.pw2.w", Some("sub.pw2.b"), t3 * f3, sub_ch, sub_ch)?;
        sub2p.par_iter_mut().for_each(|v| *v = silu(*v));

        let d = ec.dim;
        let ffn = ec.ffn;
        let heads = ec.heads;
        let hd = ec.head_dim();
        let eps = ec.eps as f32;
        let ks = ec.conv_kernel;
        let pad = ks / 2;

        let mut x = self.linear_f16(&sub2p, "sub.out.w", Some("sub.out.b"), t3, d, f3 * sub_ch)?;

        for i in 0..ec.layers {
            let o = format!("enc.{i}.");

            // FF1
            let xn = rmsnorm_rows(&x, self.model.f32_slice(&format!("{o}norm_feed_forward1"))?, t3, d, eps);
            let gu = self.linear_f16(&xn, &format!("{o}ff1.gu.w"), Some(&format!("{o}ff1.gu.b")), t3, 2 * ffn, d)?;
            let mut h = vec![0.0f32; t3 * ffn];
            for r in 0..t3 {
                for j in 0..ffn {
                    h[r * ffn + j] = silu(gu[r * 2 * ffn + j]) * gu[r * 2 * ffn + ffn + j];
                }
            }
            let down = self.linear_f16(&h, &format!("{o}ff1.down.w"), Some(&format!("{o}ff1.down.b")), t3, d, ffn)?;
            for j in 0..x.len() {
                x[j] += 0.5 * down[j];
            }

            // Self-attention
            let xn = rmsnorm_rows(&x, self.model.f32_slice(&format!("{o}norm_self_att"))?, t3, d, eps);
            let mut qkv = self.linear_f16(&xn, &format!("{o}attn.qkv.w"), None, t3, 3 * d, d)?;
            let qw = self.model.f32_slice(&format!("{o}attn.qn"))?;
            let kw = self.model.f32_slice(&format!("{o}attn.kn"))?;
            for r in 0..t3 {
                for h_idx in 0..heads {
                    norm_and_rope_inplace(
                        &mut qkv[r * 3 * d + h_idx * hd..r * 3 * d + (h_idx + 1) * hd],
                        qw,
                        &self.enc_cos,
                        &self.enc_sin,
                        r,
                        eps,
                        true,
                    );
                    norm_and_rope_inplace(
                        &mut qkv[r * 3 * d + d + h_idx * hd..r * 3 * d + d + (h_idx + 1) * hd],
                        kw,
                        &self.enc_cos,
                        &self.enc_sin,
                        r,
                        eps,
                        true,
                    );
                }
            }
            let scale = 1.0 / (hd as f32).sqrt();
            let mut ah = vec![0.0f32; t3 * d];
            ah.par_chunks_mut(d).enumerate().for_each(|(r, dst)| {
                let mut scores = vec![0.0f32; t3];
                for h_idx in 0..heads {
                    let q = &qkv[r * 3 * d + h_idx * hd..r * 3 * d + (h_idx + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..t3 {
                        let k = &qkv[j * 3 * d + d + h_idx * hd..j * 3 * d + d + (h_idx + 1) * hd];
                        let mut dot = 0.0f32;
                        for u in 0..hd {
                            dot += q[u] * k[u];
                        }
                        let s = dot * scale;
                        scores[j] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let out_h = &mut dst[h_idx * hd..(h_idx + 1) * hd];
                    out_h.fill(0.0);
                    for j in 0..t3 {
                        let p = scores[j] * inv;
                        let v = &qkv[j * 3 * d + 2 * d + h_idx * hd..j * 3 * d + 2 * d + (h_idx + 1) * hd];
                        for u in 0..hd {
                            out_h[u] += p * v[u];
                        }
                    }
                }
            });
            let ao = self.linear_f16(&ah, &format!("{o}attn.o.w"), Some(&format!("{o}attn.o.b")), t3, d, d)?;
            for j in 0..x.len() {
                x[j] += ao[j];
            }

            // Conformer Conv module
            let xn = rmsnorm_rows(&x, self.model.f32_slice(&format!("{o}norm_conv"))?, t3, d, eps);
            let pw1 = self.linear_f16(&xn, &format!("{o}conv.pw1.w"), Some(&format!("{o}conv.pw1.b")), t3, 2 * d, d)?;
            let mut g = vec![0.0f32; t3 * d];
            for r in 0..t3 {
                for c in 0..d {
                    g[r * d + c] = pw1[r * 2 * d + c] * sigmoid(pw1[r * 2 * d + d + c]);
                }
            }
            let dw_w = self.model.f32_slice(&format!("{o}conv.dw.w"))?;
            let dw_b = self.model.f32_slice(&format!("{o}conv.dw.b"))?;
            let mut g2 = vec![0.0f32; t3 * d];
            for r in 0..t3 {
                for c in 0..d {
                    let mut acc = dw_b[c];
                    for k in 0..ks {
                        let s = r as isize + k as isize - pad as isize;
                        if s >= 0 && (s as usize) < t3 {
                            acc += dw_w[c * ks + k] * g[s as usize * d + c];
                        }
                    }
                    g2[r * d + c] = silu(acc);
                }
            }
            let pw2 = self.linear_f16(&g2, &format!("{o}conv.pw2.w"), Some(&format!("{o}conv.pw2.b")), t3, d, d)?;
            for j in 0..x.len() {
                x[j] += pw2[j];
            }

            // FF2
            let xn = rmsnorm_rows(&x, self.model.f32_slice(&format!("{o}norm_feed_forward2"))?, t3, d, eps);
            let gu = self.linear_f16(&xn, &format!("{o}ff2.gu.w"), Some(&format!("{o}ff2.gu.b")), t3, 2 * ffn, d)?;
            for r in 0..t3 {
                for j in 0..ffn {
                    h[r * ffn + j] = silu(gu[r * 2 * ffn + j]) * gu[r * 2 * ffn + ffn + j];
                }
            }
            let down = self.linear_f16(&h, &format!("{o}ff2.down.w"), Some(&format!("{o}ff2.down.b")), t3, d, ffn)?;
            for j in 0..x.len() {
                x[j] += 0.5 * down[j];
            }
        }

        let enc = rmsnorm_rows(&x, self.model.f32_slice("enc.out_norm")?, t3, d, eps);
        Ok((enc, t3))
    }
}

impl Backend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    fn transcribe_chunk(&mut self, audio: &[f32], prompt: &[i32]) -> Result<ChunkOutput> {
        let t_start = Instant::now();
        let t_frames = audio.len() / self.model.config.mel.hop;
        if t_frames < 2 {
            return Ok(ChunkOutput {
                token_ids: Vec::new(),
                timing: ChunkTiming::default(),
            });
        }

        let (mel, t_frames) = self.compute_mel(audio)?;
        let t_mel = Instant::now();

        let (enc, s_len) = self.run_encoder(&mel, t_frames)?;

        // Cross-attention KV projection once per clip
        let dc = &self.model.config.decoder;
        let dd = dc.dim;
        let heads = dc.heads;
        let kv_heads = dc.kv_heads;
        let ckv_heads = dc.cross_kv_heads();
        let hd = dc.head_dim;
        let eps = dc.eps as f32;
        let d_enc = self.model.config.encoder.dim;

        let mut cross_kv = Vec::with_capacity(dc.layers);
        for i in 0..dc.layers {
            let mut kv = self.linear_f16(&enc, &format!("dec.{i}.cross.kv.w"), None, s_len, 2 * ckv_heads * hd, d_enc)?;
            let kn = self.model.f32_slice(&format!("dec.{i}.cross.kn"))?;
            for r in 0..s_len {
                for h_idx in 0..ckv_heads {
                    norm_and_rope_inplace(
                        &mut kv[r * 2 * ckv_heads * hd + h_idx * hd..r * 2 * ckv_heads * hd + (h_idx + 1) * hd],
                        kn,
                        &self.dec_cos,
                        &self.dec_sin,
                        0,
                        eps,
                        false,
                    );
                }
            }
            cross_kv.push(kv);
        }
        let t_enc = Instant::now();

        // Decoder autoregressive loop
        let embed = self.model.f16_slice("dec.embed")?;
        let final_norm = self.model.f32_slice("dec.norm")?;
        let max_len = self.model.config.max_length;
        let eos = self.model.config.eos;

        let mut cache_k = vec![vec![0.0f32; kv_heads * max_len * hd]; dc.layers];
        let mut cache_v = vec![vec![0.0f32; kv_heads * max_len * hd]; dc.layers];

        let mut generated = Vec::new();
        let mut step_tokens: Vec<i32> = prompt.to_vec();
        let mut pos0 = 0usize;
        let mut steps = 0usize;

        let qkv_dim = (heads + 2 * kv_heads) * hd;
        let mut qkv_buf = vec![0.0f32; qkv_dim];
        let mut o_buf = vec![0.0f32; dd];
        let mut cq_buf = vec![0.0f32; dd];
        let mut gu_buf = vec![0.0f32; 2 * dc.ffn];
        let mut h_buf = vec![0.0f32; dc.ffn];
        let mut logits = vec![0.0f32; dc.vocab];
        let scale = 1.0 / (hd as f32).sqrt();

        while pos0 + step_tokens.len() < max_len {
            steps += 1;
            let n = step_tokens.len();
            let mut x = vec![0.0f32; n * dd];
            for (r, &tok) in step_tokens.iter().enumerate() {
                let row = &embed[tok as usize * dd..(tok as usize + 1) * dd];
                for j in 0..dd {
                    x[r * dd + j] = row[j].to_f32();
                }
            }

            for l in 0..dc.layers {
                let o = format!("dec.{l}.");
                let in_norm = self.model.f32_slice(&format!("{o}input_layernorm"))?;
                let qn = self.model.f32_slice(&format!("{o}self.qn"))?;
                let kn = self.model.f32_slice(&format!("{o}self.kn"))?;
                let cross_norm = self.model.f32_slice(&format!("{o}post_attention_layernorm"))?;
                let cqn = self.model.f32_slice(&format!("{o}cross.qn"))?;
                let mlp_norm = self.model.f32_slice(&format!("{o}final_layernorm"))?;

                let mut q_all = vec![0.0f32; n * heads * hd];
                for r in 0..n {
                    let pos = pos0 + r;
                    let xn = rmsnorm_one(&x[r * dd..(r + 1) * dd], in_norm, eps);
                    self.dec_layers[l].qkv.matvec(&xn, &mut qkv_buf);

                    for h_idx in 0..heads {
                        let dst = &mut q_all[r * dd + h_idx * hd..r * dd + (h_idx + 1) * hd];
                        dst.copy_from_slice(&qkv_buf[h_idx * hd..(h_idx + 1) * hd]);
                        norm_and_rope_inplace(dst, qn, &self.dec_cos, &self.dec_sin, pos, eps, true);
                    }
                    for kh in 0..kv_heads {
                        let k_off = (kh * max_len + pos) * hd;
                        let dst_k = &mut cache_k[l][k_off..k_off + hd];
                        dst_k.copy_from_slice(&qkv_buf[dd + kh * hd..dd + (kh + 1) * hd]);
                        norm_and_rope_inplace(dst_k, kn, &self.dec_cos, &self.dec_sin, pos, eps, true);

                        let dst_v = &mut cache_v[l][k_off..k_off + hd];
                        dst_v.copy_from_slice(&qkv_buf[dd + kv_heads * hd + kh * hd..dd + kv_heads * hd + (kh + 1) * hd]);
                    }
                }

                // Causal self-attention + self.o
                let gqa = heads / kv_heads;
                for r in 0..n {
                    let pos = pos0 + r;
                    let nkeys = pos + 1;
                    let mut ah = vec![0.0f32; dd];
                    let mut scores = vec![0.0f32; nkeys];
                    for h_idx in 0..heads {
                        let kh = h_idx / gqa;
                        let q = &q_all[r * dd + h_idx * hd..r * dd + (h_idx + 1) * hd];
                        let k_base = kh * max_len * hd;
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..nkeys {
                            let k = &cache_k[l][k_base + j * hd..k_base + (j + 1) * hd];
                            let mut dot = 0.0f32;
                            for u in 0..hd {
                                dot += q[u] * k[u];
                            }
                            let s = dot * scale;
                            scores[j] = s;
                            if s > mx {
                                mx = s;
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let inv = 1.0 / sum;
                        let out_h = &mut ah[h_idx * hd..(h_idx + 1) * hd];
                        for j in 0..nkeys {
                            let p = scores[j] * inv;
                            let v = &cache_v[l][k_base + j * hd..k_base + (j + 1) * hd];
                            for u in 0..hd {
                                out_h[u] += p * v[u];
                            }
                        }
                    }
                    self.dec_layers[l].self_o.matvec(&ah, &mut o_buf);
                    for j in 0..dd {
                        x[r * dd + j] += o_buf[j];
                    }
                }

                // Cross-attention + cross.o
                let cgqa = heads / ckv_heads;
                let ckv_stride = 2 * ckv_heads * hd;
                let ckv = &cross_kv[l];
                for r in 0..n {
                    let xn = rmsnorm_one(&x[r * dd..(r + 1) * dd], cross_norm, eps);
                    self.dec_layers[l].cross_q.matvec(&xn, &mut cq_buf);
                    let mut ah = vec![0.0f32; dd];
                    let mut scores = vec![0.0f32; s_len];
                    for h_idx in 0..heads {
                        let q = &mut cq_buf[h_idx * hd..(h_idx + 1) * hd];
                        norm_and_rope_inplace(q, cqn, &self.dec_cos, &self.dec_sin, 0, eps, false);
                        let kh = h_idx / cgqa;
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..s_len {
                            let k = &ckv[j * ckv_stride + kh * hd..j * ckv_stride + (kh + 1) * hd];
                            let mut dot = 0.0f32;
                            for u in 0..hd {
                                dot += q[u] * k[u];
                            }
                            let s = dot * scale;
                            scores[j] = s;
                            if s > mx {
                                mx = s;
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let inv = 1.0 / sum;
                        let out_h = &mut ah[h_idx * hd..(h_idx + 1) * hd];
                        for j in 0..s_len {
                            let p = scores[j] * inv;
                            let v = &ckv[j * ckv_stride + ckv_heads * hd + kh * hd..j * ckv_stride + ckv_heads * hd + (kh + 1) * hd];
                            for u in 0..hd {
                                out_h[u] += p * v[u];
                            }
                        }
                    }
                    self.dec_layers[l].cross_o.matvec(&ah, &mut o_buf);
                    for j in 0..dd {
                        x[r * dd + j] += o_buf[j];
                    }
                }

                // MLP
                for r in 0..n {
                    let xn = rmsnorm_one(&x[r * dd..(r + 1) * dd], mlp_norm, eps);
                    self.dec_layers[l].mlp_gu.matvec(&xn, &mut gu_buf);
                    for j in 0..dc.ffn {
                        h_buf[j] = silu(gu_buf[j]) * gu_buf[dc.ffn + j];
                    }
                    self.dec_layers[l].mlp_down.matvec(&h_buf, &mut o_buf);
                    for j in 0..dd {
                        x[r * dd + j] += o_buf[j];
                    }
                }
            }

            // Output head on last row
            let last_x = &x[(n - 1) * dd..n * dd];
            let xn = rmsnorm_one(last_x, final_norm, eps);
            self.dec_head.matvec(&xn, &mut logits);

            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = 0i32;
            for (idx, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = idx as i32;
                }
            }

            generated.push(best_id);
            pos0 += n;
            if best_id == eos || pos0 + 1 >= max_len {
                break;
            }
            step_tokens.clear();
            step_tokens.push(best_id);
        }

        let t_end = Instant::now();
        Ok(ChunkOutput {
            timing: ChunkTiming {
                mel_s: (t_mel - t_start).as_secs_f64(),
                encoder_s: (t_enc - t_mel).as_secs_f64(),
                decoder_s: (t_end - t_enc).as_secs_f64(),
                total_s: (t_end - t_start).as_secs_f64(),
                tokens: generated.len(),
                steps,
            },
            token_ids: generated,
        })
    }
}

fn rmsnorm_one(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let r = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * r * b).collect()
}

fn rmsnorm_rows(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * d];
    out.par_chunks_mut(d).enumerate().for_each(|(r, dst)| {
        let xr = &x[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss / d as f32 + eps).sqrt();
        for j in 0..d {
            dst[j] = xr[j] * inv * w[j];
        }
    });
    out
}

fn norm_and_rope_inplace(v: &mut [f32], w: &[f32], cos_t: &[f32], sin_t: &[f32], pos: usize, eps: f32, do_rope: bool) {
    let hd = v.len();
    let mut ss = 0.0f32;
    for &x in v.iter() {
        ss += x * x;
    }
    let r = 1.0 / (ss / hd as f32 + eps).sqrt();
    for i in 0..hd {
        v[i] *= r * w[i];
    }
    if do_rope {
        let half = hd / 2;
        let mut tmp = vec![0.0f32; hd];
        tmp.copy_from_slice(v);
        for i in 0..half {
            let c = cos_t[pos * half + i];
            let s = sin_t[pos * half + i];
            v[i] = tmp[i] * c - tmp[i + half] * s;
            v[i + half] = tmp[i + half] * c + tmp[i] * s;
        }
    }
}
