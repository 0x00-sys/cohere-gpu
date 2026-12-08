use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::error::{Error, Result};

/// Compile a WGSL compute shader into SPIR-V words at runtime using pure-Rust naga (no external SDK required).
pub fn compile_wgsl_to_spv(name: &str, source: &str) -> Result<Vec<u32>> {
    let module = wgsl::parse_str(source).map_err(|e| Error::Gpu {
        backend: "vulkan",
        message: format!("WGSL parse failed in {name}: {}", e.emit_to_string(source)),
    })?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::PUSH_CONSTANT)
        .validate(&module)
        .map_err(|e| Error::Gpu {
            backend: "vulkan",
            message: format!("WGSL validation failed in {name}: {e}"),
        })?;
    let opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::ADJUST_COORDINATE_SPACE,
        ..Default::default()
    };
    spv::write_vec(&module, &info, &opts, None).map_err(|e| Error::Gpu {
        backend: "vulkan",
        message: format!("SPIR-V emit failed in {name}: {e}"),
    })
}

pub const WGSL_MEL_FRAMES: &str = r#"
struct Pc {
    n_samples: u32,
    T: u32,
    preemph: f32,
    log_guard: f32,
    filters_off: u32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> audio: array<f32>;
@group(0) @binding(1) var<storage, read> cos_t: array<f32>;
@group(0) @binding(2) var<storage, read> sin_t: array<f32>;
@group(0) @binding(3) var<storage, read> filters: array<f32>;
@group(0) @binding(4) var<storage, read_write> mel: array<f32>;

const MF: u32 = 4u;
const HOP: u32 = 160u;
const WIN: u32 = 400u;
const NB: u32 = 257u;
const SPAN: u32 = 880u; // 160 * 3 + 400

var<workgroup> xs: array<f32, 880>;
var<workgroup> pw: array<f32, 1028>; // 4 * 257

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let f0 = wg.x * MF;
    let s0 = i32(f0 * HOP) - 200;
    let n = i32(pc.n_samples);

    var i = tid;
    loop {
        if (i >= SPAN) { break; }
        let t = s0 + i32(i);
        var v = 0.0;
        if (t == 0) {
            v = audio[0];
        } else if (t > 0 && t < n) {
            v = audio[u32(t)] - pc.preemph * audio[u32(t - 1)];
        }
        xs[i] = v;
        i += 256u;
    }
    workgroupBarrier();

    var k = tid;
    loop {
        if (k >= NB) { break; }
        var re0 = 0.0; var im0 = 0.0;
        var re1 = 0.0; var im1 = 0.0;
        var re2 = 0.0; var im2 = 0.0;
        var re3 = 0.0; var im3 = 0.0;
        for (var j = 0u; j < WIN; j += 1u) {
            let c = cos_t[j * NB + k];
            let s = sin_t[j * NB + k];
            let x0 = xs[j];
            let x1 = xs[HOP + j];
            let x2 = xs[2u * HOP + j];
            let x3 = xs[3u * HOP + j];
            re0 += x0 * c; im0 += x0 * s;
            re1 += x1 * c; im1 += x1 * s;
            re2 += x2 * c; im2 += x2 * s;
            re3 += x3 * c; im3 += x3 * s;
        }
        pw[0u * NB + k] = re0 * re0 + im0 * im0;
        pw[1u * NB + k] = re1 * re1 + im1 * im1;
        pw[2u * NB + k] = re2 * re2 + im2 * im2;
        pw[3u * NB + k] = re3 * re3 + im3 * im3;
        k += 256u;
    }
    workgroupBarrier();

    var o = tid;
    loop {
        if (o >= 128u * MF) { break; }
        let j = o >> 7u;
        let b = o & 127u;
        let f = f0 + j;
        if (f < pc.T) {
            var acc = 0.0;
            let f_base = pc.filters_off + b * NB;
            let p_base = j * NB;
            for (var kk = 0u; kk < NB; kk += 1u) {
                acc += pw[p_base + kk] * filters[f_base + kk];
            }
            mel[f * 128u + b] = log(acc + pc.log_guard);
        }
        o += 256u;
    }
}
"#;

pub const WGSL_MEL_STATS: &str = r#"
struct Pc {
    T: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> mel: array<f32>;
@group(0) @binding(1) var<storage, read_write> stats: array<vec2<f32>>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let b = wg.x;
    var s = 0.0;
    var t = tid;
    loop {
        if (t >= pc.T) { break; }
        s += mel[t * 128u + b];
        t += 256u;
    }
    red[tid] = s;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { red[tid] += red[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = red[0] / f32(pc.T);
    workgroupBarrier();

    var v = 0.0;
    t = tid;
    loop {
        if (t >= pc.T) { break; }
        let d = mel[t * 128u + b] - mean;
        v += d * d;
        t += 256u;
    }
    red[tid] = v;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { red[tid] += red[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        stats[b] = vec2<f32>(mean, 1.0 / (sqrt(red[0] / f32(pc.T - 1u)) + pc.eps));
    }
}
"#;

pub const WGSL_SUB_CONV0: &str = r#"
struct Pc {
    T: u32,
    T1: u32,
    sub_ch: u32,
    bins: u32,
    w_off: u32,
    b_off: u32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> mel: array<f32>;
@group(0) @binding(1) var<storage, read> weights_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(3) var<storage, read> stats: array<vec2<f32>>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cp = gid.x;
    let c0 = cp * 2u;
    let f = gid.y;
    let t = gid.z;
    let fo = pc.bins >> 1u;
    if (c0 >= pc.sub_ch || f >= fo || t >= pc.T1) { return; }

    var acc0 = weights_f32[pc.b_off + c0];
    var acc1 = weights_f32[pc.b_off + c0 + 1u];
    for (var dt = 0; dt < 3; dt += 1) {
        let ti = 2 * i32(t) + dt - 1;
        if (ti < 0 || u32(ti) >= pc.T) { continue; }
        for (var df = 0; df < 3; df += 1) {
            let fi = 2 * i32(f) + df - 1;
            if (fi < 0 || u32(fi) >= pc.bins) { continue; }
            let st = stats[u32(fi)];
            let val = (mel[u32(ti) * pc.bins + u32(fi)] - st.x) * st.y;
            let kidx = u32(dt * 3 + df);
            acc0 += weights_f32[pc.w_off + c0 * 9u + kidx] * val;
            acc1 += weights_f32[pc.w_off + (c0 + 1u) * 9u + kidx] * val;
        }
    }
    let out_idx = ((t * fo + f) * pc.sub_ch + c0) >> 1u;
    out_u32[out_idx] = pack2x16float(vec2<f32>(silu(acc0), silu(acc1)));
}
"#;

pub const WGSL_SUB_DW: &str = r#"
struct Pc {
    Ti: u32,
    To: u32,
    Fi: u32,
    sub_ch: u32,
    w_off: u32,
    b_off: u32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> x_u32: array<u32>;
@group(0) @binding(1) var<storage, read> weights_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_u32: array<u32>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cp = gid.x;
    let c0 = cp * 2u;
    let f = gid.y;
    let t = gid.z;
    let Fo = pc.Fi >> 1u;
    if (c0 >= pc.sub_ch || f >= Fo || t >= pc.To) { return; }

    var acc0 = weights_f32[pc.b_off + c0];
    var acc1 = weights_f32[pc.b_off + c0 + 1u];
    for (var dt = 0; dt < 3; dt += 1) {
        let ti = 2 * i32(t) + dt - 1;
        if (ti < 0 || u32(ti) >= pc.Ti) { continue; }
        for (var df = 0; df < 3; df += 1) {
            let fi = 2 * i32(f) + df - 1;
            if (fi < 0 || u32(fi) >= pc.Fi) { continue; }
            let pair = unpack2x16float(x_u32[((u32(ti) * pc.Fi + u32(fi)) * pc.sub_ch + c0) >> 1u]);
            let kidx = u32(dt * 3 + df);
            acc0 += weights_f32[pc.w_off + c0 * 9u + kidx] * pair.x;
            acc1 += weights_f32[pc.w_off + (c0 + 1u) * 9u + kidx] * pair.y;
        }
    }
    out_u32[((t * Fo + f) * pc.sub_ch + c0) >> 1u] = pack2x16float(vec2<f32>(acc0, acc1));
}
"#;

pub const WGSL_RMSNORM_ROWS: &str = r#"
struct Pc {
    D: u32,
    w_off: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weights_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_u32: array<u32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let row = wg.x;
    let base = row * pc.D;
    var ss = 0.0;
    var i = tid * 2u;
    loop {
        if (i >= pc.D) { break; }
        let a = x[base + i];
        let b = x[base + i + 1u];
        ss += a * a + b * b;
        i += 512u;
    }
    red[tid] = ss;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) { red[tid] += red[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv = inverseSqrt(red[0] / f32(pc.D) + pc.eps);
    i = tid * 2u;
    loop {
        if (i >= pc.D) { break; }
        let v0 = x[base + i] * inv * weights_f32[pc.w_off + i];
        let v1 = x[base + i + 1u] * inv * weights_f32[pc.w_off + i + 1u];
        y_u32[(base + i) >> 1u] = pack2x16float(vec2<f32>(v0, v1));
        i += 512u;
    }
}
"#;

// Shared-memory tiled GEMM (BM=32, BN=32, BK=32, 16x16 workgroup, 2x2 outputs/thread) with all 6 fused epilogues.
// Writes aligned u32 pairs (pack2x16float) for f16 outputs or f32 directly for residual/float outputs.
pub const WGSL_GEMM: &str = r#"
struct Pc {
    M: u32,
    N: u32,
    K: u32,
    epi: u32,
    has_bias: u32,
    w_off_u32: u32,
    b_off_f32: u32,
    out_off_u32: u32,
    scale: f32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> X_u32: array<u32>;
@group(0) @binding(1) var<storage, read> W_u32: array<u32>;
@group(0) @binding(2) var<storage, read> B_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_f32: array<f32>;

const BM: u32 = 32u;
const BN: u32 = 32u;
const BK: u32 = 32u;
const STR: u32 = 33u; // +1 padding avoids shared-memory bank conflicts

var<workgroup> sA: array<f32, 1056>; // 32 * 33
var<workgroup> sB: array<f32, 1056>; // 32 * 33

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tx = lid.x; // 0..15 -> 2 consecutive columns
    let ty = lid.y; // 0..15 -> 2 consecutive rows
    let tid = ty * 16u + tx;
    // M-major dispatch order (wg.x = M tiles, wg.y = N tiles) keeps W columns hot in L2 across M tiles
    let m0 = wg.x * BM;
    let n0 = wg.y * BN;
    let paired = (pc.epi == 1u || pc.epi == 2u);
    let kh = pc.K >> 1u;
    let inside_m = (m0 + BM) <= pc.M;
    let inside_n = (n0 + BN) <= pc.N;

    var c00 = 0.0; var c01 = 0.0; var c10 = 0.0; var c11 = 0.0;
    var d00 = 0.0; var d01 = 0.0; var d10 = 0.0; var d11 = 0.0;

    let w_rows = select(pc.N, 2u * pc.N, paired);

    var k0 = 0u;
    loop {
        if (k0 >= pc.K) { break; }

        // Load sA[32][32] and sB[32][32]: 256 threads load 512 pairs = 1024 floats (2 pairs/thread)
        for (var u = 0u; u < 2u; u += 1u) {
            let pidx = tid + u * 256u;
            let r = pidx >> 4u;       // 0..31
            let c2 = (pidx & 15u) * 2u;
            let gm = m0 + r;
            var pa = vec2<f32>(0.0, 0.0);
            if ((inside_m || gm < pc.M) && k0 + c2 < pc.K) {
                pa = unpack2x16float(X_u32[gm * kh + ((k0 + c2) >> 1u)]);
            }
            sA[r * STR + c2] = pa.x;
            sA[r * STR + c2 + 1u] = pa.y;

            let gn = n0 + r;
            var pb = vec2<f32>(0.0, 0.0);
            if ((inside_n || gn < w_rows) && k0 + c2 < pc.K) {
                pb = unpack2x16float(W_u32[pc.w_off_u32 + gn * kh + ((k0 + c2) >> 1u)]);
            }
            sB[r * STR + c2] = pb.x;
            sB[r * STR + c2 + 1u] = pb.y;
        }
        workgroupBarrier();

        let ra0 = (ty * 2u) * STR;
        let ra1 = (ty * 2u + 1u) * STR;
        let rb0 = (tx * 2u) * STR;
        let rb1 = (tx * 2u + 1u) * STR;
        for (var kk = 0u; kk < BK; kk += 1u) {
            let a0 = sA[ra0 + kk];
            let a1 = sA[ra1 + kk];
            let b0 = sB[rb0 + kk];
            let b1 = sB[rb1 + kk];
            c00 += a0 * b0; c01 += a0 * b1;
            c10 += a1 * b0; c11 += a1 * b1;
        }

        if (paired) {
            workgroupBarrier();
            for (var u = 0u; u < 2u; u += 1u) {
                let pidx = tid + u * 256u;
                let r = pidx >> 4u;
                let c2 = (pidx & 15u) * 2u;
                let gn = n0 + pc.N + r;
                var pb = vec2<f32>(0.0, 0.0);
                if ((inside_n || gn < w_rows) && k0 + c2 < pc.K) {
                    pb = unpack2x16float(W_u32[pc.w_off_u32 + gn * kh + ((k0 + c2) >> 1u)]);
                }
                sB[r * STR + c2] = pb.x;
                sB[r * STR + c2 + 1u] = pb.y;
            }
            workgroupBarrier();
            for (var kk = 0u; kk < BK; kk += 1u) {
                let a0 = sA[ra0 + kk];
                let a1 = sA[ra1 + kk];
                let b0 = sB[rb0 + kk];
                let b1 = sB[rb1 + kk];
                d00 += a0 * b0; d01 += a0 * b1;
                d10 += a1 * b0; d11 += a1 * b1;
            }
        }
        workgroupBarrier();
        k0 += BK;
    }

    let n = n0 + tx * 2u;
    if (n >= pc.N) { return; }

    var b0 = 0.0; var b1 = 0.0;
    var b0_2 = 0.0; var b1_2 = 0.0;
    if (pc.has_bias != 0u) {
        b0 = B_f32[pc.b_off_f32 + n];
        b1 = B_f32[pc.b_off_f32 + n + 1u];
        if (paired) {
            b0_2 = B_f32[pc.b_off_f32 + pc.N + n];
            b1_2 = B_f32[pc.b_off_f32 + pc.N + n + 1u];
        }
    }

    for (var r = 0u; r < 2u; r += 1u) {
        let m = m0 + ty * 2u + r;
        if (m >= pc.M) { continue; }
        var v0 = select(c10, c00, r == 0u) + b0;
        var v1 = select(c11, c01, r == 0u) + b1;
        if (paired) {
            let u0 = select(d10, d00, r == 0u) + b0_2;
            let u1 = select(d11, d01, r == 0u) + b1_2;
            if (pc.epi == 1u) {
                v0 = silu(v0) * u0;
                v1 = silu(v1) * u1;
            } else {
                v0 = v0 * sigmoid(u0);
                v1 = v1 * sigmoid(u1);
            }
            out_u32[pc.out_off_u32 + ((m * pc.N + n) >> 1u)] = pack2x16float(vec2<f32>(v0, v1));
        } else if (pc.epi == 4u) {
            let idx = m * pc.N + n;
            out_f32[idx] += pc.scale * v0;
            out_f32[idx + 1u] += pc.scale * v1;
        } else if (pc.epi == 5u) {
            let idx = m * pc.N + n;
            out_f32[idx] = v0;
            out_f32[idx + 1u] = v1;
        } else {
            if (pc.epi == 3u) { v0 = silu(v0); v1 = silu(v1); }
            out_u32[pc.out_off_u32 + ((m * pc.N + n) >> 1u)] = pack2x16float(vec2<f32>(v0, v1));
        }
    }
}
"#;

pub const WGSL_QK_NORM_ROPE: &str = r#"
struct Pc {
    hd: u32,
    row_stride: u32,
    q_heads: u32,
    k_heads: u32,
    q_off: u32,
    k_off: u32,
    buf_off_u32: u32,
    qw_off: u32,
    kw_off: u32,
    do_rope: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read_write> buf_u32: array<u32>;
@group(0) @binding(1) var<storage, read> weights_f32: array<f32>;
@group(0) @binding(2) var<storage, read> cos_t: array<f32>;
@group(0) @binding(3) var<storage, read> sin_t: array<f32>;

var<workgroup> t: array<f32, 256>;
var<workgroup> red: array<f32, 32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = wg.x;
    let h = wg.y;
    let is_q = h < pc.q_heads;
    let head_off = select(pc.k_off + (h - pc.q_heads) * pc.hd, pc.q_off + h * pc.hd, is_q);
    let base_u32 = pc.buf_off_u32 + ((row * pc.row_stride + head_off) >> 1u);
    let w_off = select(pc.kw_off, pc.qw_off, is_q);

    var ss = 0.0;
    var d = lane * 2u;
    loop {
        if (d >= pc.hd) { break; }
        let p = unpack2x16float(buf_u32[base_u32 + (d >> 1u)]);
        t[d] = p.x;
        t[d + 1u] = p.y;
        ss += p.x * p.x + p.y * p.y;
        d += 64u;
    }
    red[lane] = ss;
    workgroupBarrier();
    var stride = 16u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) { red[lane] += red[lane + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv = inverseSqrt(red[0] / f32(pc.hd) + pc.eps);
    d = lane * 2u;
    loop {
        if (d >= pc.hd) { break; }
        t[d] = t[d] * inv * weights_f32[w_off + d];
        t[d + 1u] = t[d + 1u] * inv * weights_f32[w_off + d + 1u];
        d += 64u;
    }
    workgroupBarrier();

    let half_d = pc.hd >> 1u;
    d = lane * 2u;
    loop {
        if (d >= pc.hd) { break; }
        var v0 = t[d];
        var v1 = t[d + 1u];
        if (pc.do_rope != 0u) {
            let f0 = select(d - half_d, d, d < half_d);
            let f1 = select(d + 1u - half_d, d + 1u, (d + 1u) < half_d);
            let p0 = select(t[d - half_d], -t[d + half_d], d < half_d);
            let p1 = select(t[d + 1u - half_d], -t[d + 1u + half_d], (d + 1u) < half_d);
            v0 = v0 * cos_t[row * half_d + f0] + p0 * sin_t[row * half_d + f0];
            v1 = v1 * cos_t[row * half_d + f1] + p1 * sin_t[row * half_d + f1];
        }
        buf_u32[base_u32 + (d >> 1u)] = pack2x16float(vec2<f32>(v0, v1));
        d += 64u;
    }
}
"#;

pub const WGSL_ATTN_ENC: &str = r#"
struct Pc {
    T: u32,
    D: u32,
    HD: u32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> qkv_u32: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u32: array<u32>;

// 1 workgroup of 128 threads = 4 query rows (32 threads per query row)
// Supports HD up to 160 (96 for Nano, 160 for 2B)
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let h = wg.y;
    let q_slot = tid >> 5u;
    let lane = tid & 31u;
    let q_row = wg.x * 4u + q_slot;
    let ST_u32 = (3u * pc.D) >> 1u;
    let D_u32 = pc.D >> 1u;
    let HD_u32 = pc.HD >> 1u;
    let scale = inverseSqrt(f32(pc.HD)) * 1.44269504;

    // Each lane holds up to 3 pairs (6 floats -> covers 32*6 = 192 >= 160)
    var q0 = vec2<f32>(0.0); var q1 = vec2<f32>(0.0); var q2 = vec2<f32>(0.0);
    var o0 = vec2<f32>(0.0); var o1 = vec2<f32>(0.0); var o2 = vec2<f32>(0.0);

    if (q_row < pc.T) {
        let qb = q_row * ST_u32 + h * HD_u32;
        if (lane < HD_u32) { q0 = unpack2x16float(qkv_u32[qb + lane]) * scale; }
        if (lane + 32u < HD_u32) { q1 = unpack2x16float(qkv_u32[qb + lane + 32u]) * scale; }
        if (lane + 64u < HD_u32) { q2 = unpack2x16float(qkv_u32[qb + lane + 64u]) * scale; }
    }

    var m = -1e30;
    var l = 0.0;
    let rb = q_slot * 32u;

    for (var j = 0u; j < pc.T; j += 1u) {
        var dot_v = 0.0;
        let kb = j * ST_u32 + D_u32 + h * HD_u32;
        if (q_row < pc.T) {
            if (lane < HD_u32) { dot_v += dot(q0, unpack2x16float(qkv_u32[kb + lane])); }
            if (lane + 32u < HD_u32) { dot_v += dot(q1, unpack2x16float(qkv_u32[kb + lane + 32u])); }
            if (lane + 64u < HD_u32) { dot_v += dot(q2, unpack2x16float(qkv_u32[kb + lane + 64u])); }
        }
        red[rb + lane] = dot_v;
        workgroupBarrier();
        if (lane < 16u) { red[rb + lane] += red[rb + lane + 16u]; }
        workgroupBarrier();
        if (lane < 8u) { red[rb + lane] += red[rb + lane + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { red[rb + lane] += red[rb + lane + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { red[rb + lane] += red[rb + lane + 2u]; }
        workgroupBarrier();
        let s = red[rb] + red[rb + 1u];
        workgroupBarrier();

        if (q_row < pc.T) {
            let mn = max(m, s);
            let corr = exp2(m - mn);
            let p = exp2(s - mn);
            l = l * corr + p;
            m = mn;
            let vb = j * ST_u32 + 2u * D_u32 + h * HD_u32;
            if (lane < HD_u32) { o0 = o0 * corr + p * unpack2x16float(qkv_u32[vb + lane]); }
            if (lane + 32u < HD_u32) { o1 = o1 * corr + p * unpack2x16float(qkv_u32[vb + lane + 32u]); }
            if (lane + 64u < HD_u32) { o2 = o2 * corr + p * unpack2x16float(qkv_u32[vb + lane + 64u]); }
        }
    }

    if (q_row < pc.T) {
        let inv = 1.0 / l;
        let ob = q_row * D_u32 + h * HD_u32;
        if (lane < HD_u32) { out_u32[ob + lane] = pack2x16float(o0 * inv); }
        if (lane + 32u < HD_u32) { out_u32[ob + lane + 32u] = pack2x16float(o1 * inv); }
        if (lane + 64u < HD_u32) { out_u32[ob + lane + 64u] = pack2x16float(o2 * inv); }
    }
}
"#;

pub const WGSL_DWCONV_SILU: &str = r#"
struct Pc {
    T: u32,
    C: u32,
    KS: u32,
    w_off: u32,
    b_off: u32,
};
var<push_constant> pc: Pc;

@group(0) @binding(0) var<storage, read> g_u32: array<u32>;
@group(0) @binding(1) var<storage, read> weights_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_u32: array<u32>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cp = gid.x;
    let c0 = cp * 2u;
    let t = gid.y;
    if (c0 >= pc.C || t >= pc.T) { return; }
    let pad = i32(pc.KS >> 1u);
    var acc0 = weights_f32[pc.b_off + c0];
    var acc1 = weights_f32[pc.b_off + c0 + 1u];
    let c_half = pc.C >> 1u;
    for (var k = 0u; k < pc.KS; k += 1u) {
        let s = i32(t) + i32(k) - pad;
        if (s >= 0 && u32(s) < pc.T) {
            let pair = unpack2x16float(g_u32[u32(s) * c_half + cp]);
            acc0 += weights_f32[pc.w_off + c0 * pc.KS + k] * pair.x;
            acc1 += weights_f32[pc.w_off + (c0 + 1u) * pc.KS + k] * pair.y;
        }
    }
    y_u32[t * c_half + cp] = pack2x16float(vec2<f32>(silu(acc0), silu(acc1)));
}
"#;

// Decoder 4-bit GEMV: 256 threads = 8 logical groups of 32 threads, each group owns 2 consecutive output rows
// so packed f16 outputs are written as complete u32 pairs with zero races, and works on any subgroup size.
pub const WGSL_GEMV_Q4: &str = r#"
struct Pc {
    N: u32,
    K: u32,
    M: u32,
    epi: u32,
    use_norm: u32,
    w_off_u32: u32,
    s_off_u32: u32,
    norm_off_f32: u32,
    x_off_elem: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read> packed_u32: array<u32>;
@group(0) @binding(1) var<storage, read> xin_f32: array<f32>;
@group(0) @binding(2) var<storage, read> xin_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(5) var<storage, read> st: DecState;
@group(0) @binding(6) var<storage, read> weights_f32: array<f32>;

var<workgroup> red_a0: array<f32, 256>;
var<workgroup> red_a1: array<f32, 256>;
var<workgroup> red_b0: array<f32, 256>;
var<workgroup> red_b1: array<f32, 256>;
var<workgroup> red_ss: array<f32, 256>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

fn dot_q4_words(w0: u32, w1: u32, w2: u32, w3: u32, m: vec2<f32>, xv: ptr<function, array<f32, 32>>, xsum: f32) -> f32 {
    var d = 0.0;
    d += f32(w0 & 15u) * (*xv)[0] + f32((w0 >> 8u) & 15u) * (*xv)[1] + f32((w0 >> 16u) & 15u) * (*xv)[2] + f32((w0 >> 24u) & 15u) * (*xv)[3]
       + f32(w0 & 240u) * (*xv)[16] + f32((w0 >> 8u) & 240u) * (*xv)[17] + f32((w0 >> 16u) & 240u) * (*xv)[18] + f32((w0 >> 24u) & 240u) * (*xv)[19];
    d += f32(w1 & 15u) * (*xv)[4] + f32((w1 >> 8u) & 15u) * (*xv)[5] + f32((w1 >> 16u) & 15u) * (*xv)[6] + f32((w1 >> 24u) & 15u) * (*xv)[7]
       + f32(w1 & 240u) * (*xv)[20] + f32((w1 >> 8u) & 240u) * (*xv)[21] + f32((w1 >> 16u) & 240u) * (*xv)[22] + f32((w1 >> 24u) & 240u) * (*xv)[23];
    d += f32(w2 & 15u) * (*xv)[8] + f32((w2 >> 8u) & 15u) * (*xv)[9] + f32((w2 >> 16u) & 15u) * (*xv)[10] + f32((w2 >> 24u) & 15u) * (*xv)[11]
       + f32(w2 & 240u) * (*xv)[24] + f32((w2 >> 8u) & 240u) * (*xv)[25] + f32((w2 >> 16u) & 240u) * (*xv)[26] + f32((w2 >> 24u) & 240u) * (*xv)[27];
    d += f32(w3 & 15u) * (*xv)[12] + f32((w3 >> 8u) & 15u) * (*xv)[13] + f32((w3 >> 16u) & 15u) * (*xv)[14] + f32((w3 >> 24u) & 15u) * (*xv)[15]
       + f32(w3 & 240u) * (*xv)[28] + f32((w3 >> 8u) & 240u) * (*xv)[29] + f32((w3 >> 16u) & 240u) * (*xv)[30] + f32((w3 >> 24u) & 240u) * (*xv)[31];
    return m.x * d + m.y * xsum;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    if (st.done != 0) { return; }
    let grp = tid >> 5u;
    let lane = tid & 31u;
    let row0 = (wg.x * 8u + grp) * 2u;
    let in_bounds = row0 < pc.N;
    let G = pc.K >> 5u;
    let paired = (pc.epi == 1u);
    let need_ss = (pc.use_norm != 0u) && (pc.epi != 5u);
    let rb = grp * 32u;

    // Accumulate across all M rows (up to 8 on prompt prefill) while loading each weight group ONCE!
    var a0: array<f32, 8>;
    var a1: array<f32, 8>;
    var b0: array<f32, 8>;
    var b1: array<f32, 8>;
    var ss: array<f32, 8>;
    for (var v = 0u; v < 8u; v += 1u) {
        a0[v] = 0.0; a1[v] = 0.0; b0[v] = 0.0; b1[v] = 0.0; ss[v] = 0.0;
    }

    if (in_bounds) {
        var g = lane;
        loop {
            if (g >= G) { break; }
            var nw: array<f32, 32>;
            if (pc.use_norm != 0u) {
                let nb = pc.norm_off_f32 + g * 32u;
                for (var i = 0u; i < 32u; i += 1u) { nw[i] = weights_f32[nb + i]; }
            }
            let wb0 = pc.w_off_u32 + (row0 * G + g) * 4u;
            let w00 = packed_u32[wb0]; let w01 = packed_u32[wb0 + 1u]; let w02 = packed_u32[wb0 + 2u]; let w03 = packed_u32[wb0 + 3u];
            let m0 = unpack2x16float(packed_u32[pc.s_off_u32 + row0 * G + g]);
            let wb1 = pc.w_off_u32 + ((row0 + 1u) * G + g) * 4u;
            let w10 = packed_u32[wb1]; let w11 = packed_u32[wb1 + 1u]; let w12 = packed_u32[wb1 + 2u]; let w13 = packed_u32[wb1 + 3u];
            let m1 = unpack2x16float(packed_u32[pc.s_off_u32 + (row0 + 1u) * G + g]);
            var u00 = 0u; var u01 = 0u; var u02 = 0u; var u03 = 0u; var mu0 = vec2<f32>(0.0);
            var u10 = 0u; var u11 = 0u; var u12 = 0u; var u13 = 0u; var mu1 = vec2<f32>(0.0);
            if (paired) {
                let ub0 = pc.w_off_u32 + ((row0 + pc.N) * G + g) * 4u;
                u00 = packed_u32[ub0]; u01 = packed_u32[ub0 + 1u]; u02 = packed_u32[ub0 + 2u]; u03 = packed_u32[ub0 + 3u];
                mu0 = unpack2x16float(packed_u32[pc.s_off_u32 + (row0 + pc.N) * G + g]);
                let ub1 = pc.w_off_u32 + ((row0 + 1u + pc.N) * G + g) * 4u;
                u10 = packed_u32[ub1]; u11 = packed_u32[ub1 + 1u]; u12 = packed_u32[ub1 + 2u]; u13 = packed_u32[ub1 + 3u];
                mu1 = unpack2x16float(packed_u32[pc.s_off_u32 + (row0 + 1u + pc.N) * G + g]);
            }

            for (var v = 0u; v < pc.M; v += 1u) {
                var xv: array<f32, 32>;
                var xsum = 0.0;
                if (pc.use_norm != 0u) {
                    let xb = pc.x_off_elem + v * pc.K + g * 32u;
                    for (var i = 0u; i < 32u; i += 1u) {
                        let raw = xin_f32[xb + i];
                        if (need_ss) { ss[v] += raw * raw; }
                        let s = raw * nw[i];
                        xsum += s;
                        xv[i] = select(s, s * 0.0625, i >= 16u);
                    }
                } else {
                    let xb = (v * pc.K + g * 32u) >> 1u;
                    for (var i = 0u; i < 16u; i += 1u) {
                        let p = unpack2x16float(xin_u32[xb + i]);
                        xsum += p.x + p.y;
                        let sc = select(1.0, 0.0625, i >= 8u);
                        xv[i * 2u] = p.x * sc;
                        xv[i * 2u + 1u] = p.y * sc;
                    }
                }
                a0[v] += dot_q4_words(w00, w01, w02, w03, m0, &xv, xsum);
                a1[v] += dot_q4_words(w10, w11, w12, w13, m1, &xv, xsum);
                if (paired) {
                    b0[v] += dot_q4_words(u00, u01, u02, u03, mu0, &xv, xsum);
                    b1[v] += dot_q4_words(u10, u11, u12, u13, mu1, &xv, xsum);
                }
            }
            g += 32u;
        }
    }

    for (var v = 0u; v < pc.M; v += 1u) {
        red_a0[rb + lane] = a0[v];
        red_a1[rb + lane] = a1[v];
        red_b0[rb + lane] = b0[v];
        red_b1[rb + lane] = b1[v];
        red_ss[rb + lane] = ss[v];
        workgroupBarrier();

        var stride = 16u;
        loop {
            if (stride == 0u) { break; }
            if (lane < stride) {
                red_a0[rb + lane] += red_a0[rb + lane + stride];
                red_a1[rb + lane] += red_a1[rb + lane + stride];
                red_b0[rb + lane] += red_b0[rb + lane + stride];
                red_b1[rb + lane] += red_b1[rb + lane + stride];
                red_ss[rb + lane] += red_ss[rb + lane + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }

        if (in_bounds && lane == 0u) {
            let inv = select(1.0, inverseSqrt(red_ss[rb] / f32(pc.K) + pc.eps), need_ss);
            let va0 = red_a0[rb] * inv;
            let va1 = red_a1[rb] * inv;
            let o = v * pc.N + row0;
            if (pc.epi == 1u) {
                let vb0 = red_b0[rb] * inv;
                let vb1 = red_b1[rb] * inv;
                out_u32[o >> 1u] = pack2x16float(vec2<f32>(silu(va0) * vb0, silu(va1) * vb1));
            } else if (pc.epi == 4u) {
                out_f32[o] += va0;
                out_f32[o + 1u] += va1;
            } else if (pc.epi == 5u) {
                out_f32[o] = va0;
                out_f32[o + 1u] = va1;
            } else {
                out_u32[o >> 1u] = pack2x16float(vec2<f32>(va0, va1));
            }
        }
        workgroupBarrier();
    }
}
"#;

pub const WGSL_GEMV_Q8: &str = r#"
struct Pc {
    N: u32,
    K: u32,
    M: u32,
    epi: u32,
    use_norm: u32,
    w_off_u32: u32,
    s_off_f32: u32,
    norm_off_f32: u32,
    x_off_elem: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read> packed_u32: array<u32>;
@group(0) @binding(1) var<storage, read> packed_f32: array<f32>;
@group(0) @binding(2) var<storage, read> xin_f32: array<f32>;
@group(0) @binding(3) var<storage, read> xin_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(6) var<storage, read> st: DecState;
@group(0) @binding(7) var<storage, read> weights_f32: array<f32>;

var<workgroup> red_a0: array<f32, 256>;
var<workgroup> red_a1: array<f32, 256>;
var<workgroup> red_b0: array<f32, 256>;
var<workgroup> red_b1: array<f32, 256>;
var<workgroup> red_ss: array<f32, 256>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

fn sbyte(u: u32, shift: u32) -> f32 {
    let b = i32((u >> shift) & 255u);
    return f32(select(b, b - 256, b >= 128));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    if (st.done != 0) { return; }
    let grp = tid >> 5u;
    let lane = tid & 31u;
    let row0 = (wg.x * 8u + grp) * 2u;
    let in_bounds = row0 < pc.N;
    let paired = (pc.epi == 1u);
    let rb = grp * 32u;
    let k4 = pc.K >> 2u;

    for (var v = 0u; v < pc.M; v += 1u) {
        var a0 = 0.0; var a1 = 0.0;
        var b0 = 0.0; var b1 = 0.0;
        var ss = 0.0;

        if (in_bounds) {
            let s0 = packed_f32[pc.s_off_f32 + row0];
            let s1 = packed_f32[pc.s_off_f32 + row0 + 1u];
            let sb0 = select(0.0, packed_f32[pc.s_off_f32 + row0 + pc.N], paired);
            let sb1 = select(0.0, packed_f32[pc.s_off_f32 + row0 + 1u + pc.N], paired);
            var k = lane * 4u;
            loop {
                if (k >= pc.K) { break; }
                var x0 = 0.0; var x1 = 0.0; var x2 = 0.0; var x3 = 0.0;
                if (pc.use_norm != 0u) {
                    let xb = pc.x_off_elem + v * pc.K + k;
                    let nb = pc.norm_off_f32 + k;
                    let r0 = xin_f32[xb]; let r1 = xin_f32[xb + 1u];
                    let r2 = xin_f32[xb + 2u]; let r3 = xin_f32[xb + 3u];
                    ss += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
                    x0 = r0 * weights_f32[nb]; x1 = r1 * weights_f32[nb + 1u];
                    x2 = r2 * weights_f32[nb + 2u]; x3 = r3 * weights_f32[nb + 3u];
                } else {
                    let xb = (v * pc.K + k) >> 1u;
                    let p0 = unpack2x16float(xin_u32[xb]);
                    let p1 = unpack2x16float(xin_u32[xb + 1u]);
                    x0 = p0.x; x1 = p0.y; x2 = p1.x; x3 = p1.y;
                }
                let q0 = packed_u32[pc.w_off_u32 + row0 * k4 + (k >> 2u)];
                let q1 = packed_u32[pc.w_off_u32 + (row0 + 1u) * k4 + (k >> 2u)];
                a0 += (sbyte(q0, 0u) * x0 + sbyte(q0, 8u) * x1 + sbyte(q0, 16u) * x2 + sbyte(q0, 24u) * x3) * s0;
                a1 += (sbyte(q1, 0u) * x0 + sbyte(q1, 8u) * x1 + sbyte(q1, 16u) * x2 + sbyte(q1, 24u) * x3) * s1;
                if (paired) {
                    let qb0 = packed_u32[pc.w_off_u32 + (row0 + pc.N) * k4 + (k >> 2u)];
                    let qb1 = packed_u32[pc.w_off_u32 + (row0 + 1u + pc.N) * k4 + (k >> 2u)];
                    b0 += (sbyte(qb0, 0u) * x0 + sbyte(qb0, 8u) * x1 + sbyte(qb0, 16u) * x2 + sbyte(qb0, 24u) * x3) * sb0;
                    b1 += (sbyte(qb1, 0u) * x0 + sbyte(qb1, 8u) * x1 + sbyte(qb1, 16u) * x2 + sbyte(qb1, 24u) * x3) * sb1;
                }
                k += 128u;
            }
        }

        red_a0[rb + lane] = a0; red_a1[rb + lane] = a1;
        red_b0[rb + lane] = b0; red_b1[rb + lane] = b1;
        red_ss[rb + lane] = ss;
        workgroupBarrier();
        var stride = 16u;
        loop {
            if (stride == 0u) { break; }
            if (lane < stride) {
                red_a0[rb + lane] += red_a0[rb + lane + stride];
                red_a1[rb + lane] += red_a1[rb + lane + stride];
                red_b0[rb + lane] += red_b0[rb + lane + stride];
                red_b1[rb + lane] += red_b1[rb + lane + stride];
                red_ss[rb + lane] += red_ss[rb + lane + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (in_bounds && lane == 0u) {
            let inv = select(1.0, inverseSqrt(red_ss[rb] / f32(pc.K) + pc.eps), pc.use_norm != 0u);
            let va0 = red_a0[rb] * inv;
            let va1 = red_a1[rb] * inv;
            let o = v * pc.N + row0;
            if (pc.epi == 1u) {
                out_u32[o >> 1u] = pack2x16float(vec2<f32>(silu(va0) * (red_b0[rb] * inv), silu(va1) * (red_b1[rb] * inv)));
            } else if (pc.epi == 4u) {
                out_f32[o] += va0; out_f32[o + 1u] += va1;
            } else if (pc.epi == 5u) {
                out_f32[o] = va0; out_f32[o + 1u] = va1;
            } else {
                out_u32[o >> 1u] = pack2x16float(vec2<f32>(va0, va1));
            }
        }
        workgroupBarrier();
    }
}
"#;

pub const WGSL_GEMV_F16: &str = r#"
struct Pc {
    N: u32,
    K: u32,
    M: u32,
    epi: u32,
    use_norm: u32,
    w_off_u32: u32,
    norm_off_f32: u32,
    x_off_elem: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read> W_u32: array<u32>;
@group(0) @binding(1) var<storage, read> xin_f32: array<f32>;
@group(0) @binding(2) var<storage, read> xin_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(5) var<storage, read> st: DecState;
@group(0) @binding(6) var<storage, read> weights_f32: array<f32>;

var<workgroup> red_a0: array<f32, 256>;
var<workgroup> red_a1: array<f32, 256>;
var<workgroup> red_b0: array<f32, 256>;
var<workgroup> red_b1: array<f32, 256>;
var<workgroup> red_ss: array<f32, 256>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    if (st.done != 0) { return; }
    let grp = tid >> 5u;
    let lane = tid & 31u;
    let row0 = (wg.x * 8u + grp) * 2u;
    let in_bounds = row0 < pc.N;
    let paired = (pc.epi == 1u);
    let rb = grp * 32u;
    let kh = pc.K >> 1u;

    for (var v = 0u; v < pc.M; v += 1u) {
        var a0 = 0.0; var a1 = 0.0;
        var b0 = 0.0; var b1 = 0.0;
        var ss = 0.0;

        if (in_bounds) {
            var k = lane * 2u;
            loop {
                if (k >= pc.K) { break; }
                var xv = vec2<f32>(0.0);
                if (pc.use_norm != 0u) {
                    let xb = pc.x_off_elem + v * pc.K + k;
                    let nb = pc.norm_off_f32 + k;
                    let r0 = xin_f32[xb]; let r1 = xin_f32[xb + 1u];
                    ss += r0 * r0 + r1 * r1;
                    xv = vec2<f32>(r0 * weights_f32[nb], r1 * weights_f32[nb + 1u]);
                } else {
                    xv = unpack2x16float(xin_u32[(v * pc.K + k) >> 1u]);
                }
                let kp = k >> 1u;
                a0 += dot(unpack2x16float(W_u32[pc.w_off_u32 + row0 * kh + kp]), xv);
                a1 += dot(unpack2x16float(W_u32[pc.w_off_u32 + (row0 + 1u) * kh + kp]), xv);
                if (paired) {
                    b0 += dot(unpack2x16float(W_u32[pc.w_off_u32 + (row0 + pc.N) * kh + kp]), xv);
                    b1 += dot(unpack2x16float(W_u32[pc.w_off_u32 + (row0 + 1u + pc.N) * kh + kp]), xv);
                }
                k += 64u;
            }
        }

        red_a0[rb + lane] = a0; red_a1[rb + lane] = a1;
        red_b0[rb + lane] = b0; red_b1[rb + lane] = b1;
        red_ss[rb + lane] = ss;
        workgroupBarrier();
        var stride = 16u;
        loop {
            if (stride == 0u) { break; }
            if (lane < stride) {
                red_a0[rb + lane] += red_a0[rb + lane + stride];
                red_a1[rb + lane] += red_a1[rb + lane + stride];
                red_b0[rb + lane] += red_b0[rb + lane + stride];
                red_b1[rb + lane] += red_b1[rb + lane + stride];
                red_ss[rb + lane] += red_ss[rb + lane + stride];
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        if (in_bounds && lane == 0u) {
            let inv = select(1.0, inverseSqrt(red_ss[rb] / f32(pc.K) + pc.eps), pc.use_norm != 0u);
            let va0 = red_a0[rb] * inv;
            let va1 = red_a1[rb] * inv;
            let o = v * pc.N + row0;
            if (pc.epi == 1u) {
                out_u32[o >> 1u] = pack2x16float(vec2<f32>(silu(va0) * (red_b0[rb] * inv), silu(va1) * (red_b1[rb] * inv)));
            } else if (pc.epi == 4u) {
                out_f32[o] += va0; out_f32[o + 1u] += va1;
            } else if (pc.epi == 5u) {
                out_f32[o] = va0; out_f32[o + 1u] = va1;
            } else {
                out_u32[o >> 1u] = pack2x16float(vec2<f32>(va0, va1));
            }
        }
        workgroupBarrier();
    }
}
"#;

pub const WGSL_DEC_EMBED: &str = r#"
struct Pc {
    M: u32,
    DD: u32,
    embed_off_u32: u32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read> W_u32: array<u32>;
@group(0) @binding(1) var<storage, read> tokens: array<i32>;
@group(0) @binding(2) var<storage, read_write> xd: array<f32>;
@group(0) @binding(3) var<storage, read> st: DecState;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (st.done != 0) { return; }
    let idx = gid.x;
    if (idx >= (pc.M * pc.DD) >> 1u) { return; }
    let elem = idx * 2u;
    let row = elem / pc.DD;
    let d = elem % pc.DD;
    let tok = u32(tokens[u32(st.pos - i32(pc.M - 1u) + i32(row))]);
    let p = unpack2x16float(W_u32[pc.embed_off_u32 + ((tok * pc.DD + d) >> 1u)]);
    xd[elem] = p.x;
    xd[elem + 1u] = p.y;
}
"#;

pub const WGSL_DEC_PREP: &str = r#"
struct Pc {
    M: u32,
    heads: u32,
    kv_heads: u32,
    qw_off: u32,
    kw_off: u32,
    cache_off_u32: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read_write> qkv_u32: array<u32>;
@group(0) @binding(1) var<storage, read> weights_f32: array<f32>;
@group(0) @binding(2) var<storage, read> cos_t: array<f32>;
@group(0) @binding(3) var<storage, read> sin_t: array<f32>;
@group(0) @binding(4) var<storage, read_write> cache_k_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> cache_v_u32: array<u32>;
@group(0) @binding(6) var<storage, read> st: DecState;

var<workgroup> t: array<f32, 128>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    if (st.done != 0) { return; }
    let h = wg.x;
    let row = wg.y;
    let pos = u32(st.pos - i32(pc.M - 1u) + i32(row));
    let q_dim_u32 = pc.heads * 64u;
    let kv_dim_u32 = pc.kv_heads * 64u;
    let stride_u32 = q_dim_u32 + 2u * kv_dim_u32;
    let is_q = h < pc.heads;
    let row_base = row * stride_u32;
    let src_base = row_base + select(q_dim_u32 + (h - pc.heads) * 64u, h * 64u, is_q);
    let w_off = select(pc.kw_off, pc.qw_off, is_q);

    let pair = unpack2x16float(qkv_u32[src_base + tid]);
    let d0 = tid * 2u;
    t[d0] = pair.x;
    t[d0 + 1u] = pair.y;
    red[tid] = pair.x * pair.x + pair.y * pair.y;
    workgroupBarrier();

    var s = 32u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) { red[tid] += red[tid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    let inv = inverseSqrt(red[0] / 128.0 + pc.eps);
    t[d0] *= inv * weights_f32[w_off + d0];
    t[d0 + 1u] *= inv * weights_f32[w_off + d0 + 1u];
    workgroupBarrier();

    let f0 = d0 & 63u;
    let f1 = (d0 + 1u) & 63u;
    let p0 = select(t[d0 - 64u], -t[d0 + 64u], d0 < 64u);
    let p1 = select(t[d0 + 1u - 64u], -t[d0 + 1u + 64u], (d0 + 1u) < 64u);
    let r0 = t[d0] * cos_t[pos * 64u + f0] + p0 * sin_t[pos * 64u + f0];
    let r1 = t[d0 + 1u] * cos_t[pos * 64u + f1] + p1 * sin_t[pos * 64u + f1];
    let packed = pack2x16float(vec2<f32>(r0, r1));

    if (is_q) {
        qkv_u32[src_base + tid] = packed;
    } else {
        let kvh = h - pc.heads;
        let c_idx = pc.cache_off_u32 + (kvh * u32(st.max_len) + pos) * 64u + tid;
        cache_k_u32[c_idx] = packed;
        cache_v_u32[c_idx] = qkv_u32[row_base + q_dim_u32 + kv_dim_u32 + kvh * 64u + tid];
    }
}
"#;

pub const WGSL_DEC_SELF_ATTN: &str = r#"
struct Pc {
    M: u32,
    heads: u32,
    kv_heads: u32,
    cache_off_u32: u32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read> qkv_u32: array<u32>;
@group(0) @binding(1) var<storage, read> cache_k_u32: array<u32>;
@group(0) @binding(2) var<storage, read> cache_v_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(4) var<storage, read> st: DecState;

var<workgroup> q: array<vec2<f32>, 64>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    if (st.done != 0) { return; }
    let h = wg.x;
    let row = wg.y;
    let pos = u32(st.pos - i32(pc.M - 1u) + i32(row));
    let nkeys = pos + 1u;
    let q_dim_u32 = pc.heads * 64u;
    let stride_u32 = q_dim_u32 + 2u * pc.kv_heads * 64u;
    let scale = inverseSqrt(128.0) * 1.44269504;

    let qv = unpack2x16float(qkv_u32[row * stride_u32 + h * 64u + tid]) * scale;
    q[tid] = qv;
    let kvh = h / (pc.heads / pc.kv_heads);
    let c_base = pc.cache_off_u32 + kvh * u32(st.max_len) * 64u;

    var m = -1e30;
    var l = 0.0;
    var acc = vec2<f32>(0.0, 0.0);

    for (var j = 0u; j < nkeys; j += 1u) {
        let kv = unpack2x16float(cache_k_u32[c_base + j * 64u + tid]);
        red[tid] = dot(qv, kv);
        workgroupBarrier();
        var s = 32u;
        loop {
            if (s == 0u) { break; }
            if (tid < s) { red[tid] += red[tid + s]; }
            workgroupBarrier();
            s = s >> 1u;
        }
        let score = red[0];
        workgroupBarrier();
        let mn = max(m, score);
        let corr = exp2(m - mn);
        let p = exp2(score - mn);
        l = l * corr + p;
        m = mn;
        let vv = unpack2x16float(cache_v_u32[c_base + j * 64u + tid]);
        acc = acc * corr + p * vv;
    }
    out_u32[row * q_dim_u32 + h * 64u + tid] = pack2x16float(acc / l);
}
"#;

pub const WGSL_DEC_CROSS_ATTN: &str = r#"
struct Pc {
    heads: u32,
    cross_kv_heads: u32,
    qw_off: u32,
    ckv_off_u32: u32,
    eps: f32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read> qin_u32: array<u32>;
@group(0) @binding(1) var<storage, read> weights_f32: array<f32>;
@group(0) @binding(2) var<storage, read> ckv_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(4) var<storage, read> st: DecState;

var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    if (st.done != 0) { return; }
    let h = wg.x;
    let row = wg.y;
    let q_dim_u32 = pc.heads * 64u;
    let raw = unpack2x16float(qin_u32[row * q_dim_u32 + h * 64u + tid]);
    red[tid] = dot(raw, raw);
    workgroupBarrier();
    var s = 32u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) { red[tid] += red[tid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    let inv = inverseSqrt(red[0] / 128.0 + pc.eps) * inverseSqrt(128.0) * 1.44269504;
    let d0 = tid * 2u;
    let qv = vec2<f32>(
        raw.x * inv * weights_f32[pc.qw_off + d0],
        raw.y * inv * weights_f32[pc.qw_off + d0 + 1u],
    );
    workgroupBarrier();

    let ckvh = h / (pc.heads / pc.cross_kv_heads);
    let ckv_dim_u32 = pc.cross_kv_heads * 64u;
    let stride_u32 = 2u * ckv_dim_u32;
    let S = u32(st.enc_len);

    var m = -1e30;
    var l = 0.0;
    var acc = vec2<f32>(0.0, 0.0);

    for (var j = 0u; j < S; j += 1u) {
        let base = pc.ckv_off_u32 + j * stride_u32;
        let kv = unpack2x16float(ckv_u32[base + ckvh * 64u + tid]);
        red[tid] = dot(qv, kv);
        workgroupBarrier();
        var stp = 32u;
        loop {
            if (stp == 0u) { break; }
            if (tid < stp) { red[tid] += red[tid + stp]; }
            workgroupBarrier();
            stp = stp >> 1u;
        }
        let score = red[0];
        workgroupBarrier();
        let mn = max(m, score);
        let corr = exp2(m - mn);
        let p = exp2(score - mn);
        l = l * corr + p;
        m = mn;
        let vv = unpack2x16float(ckv_u32[base + ckv_dim_u32 + ckvh * 64u + tid]);
        acc = acc * corr + p * vv;
    }
    out_u32[row * q_dim_u32 + h * 64u + tid] = pack2x16float(acc / l);
}
"#;

pub const WGSL_DEC_NEXT: &str = r#"
struct Pc {
    V: u32,
    DD: u32,
    embed_off_u32: u32,
};
var<push_constant> pc: Pc;

struct DecState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    pad0: i32,
    pad1: i32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> tokens: array<i32>;
@group(0) @binding(2) var<storage, read_write> st: DecState;
@group(0) @binding(3) var<storage, read> W_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> xd: array<f32>;

var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<i32, 256>;
var<workgroup> chosen: i32;
var<workgroup> finished: i32;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) tid: u32) {
    if (st.done != 0) { return; }
    var best = -1e38;
    var idx = 0;
    var i = tid;
    loop {
        if (i >= pc.V) { break; }
        let v = logits[i];
        if (v > best) { best = v; idx = i32(i); }
        i += 256u;
    }
    bv[tid] = best;
    bi[tid] = idx;
    workgroupBarrier();

    var s = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            let ov = bv[tid + s];
            let oi = bi[tid + s];
            if (ov > bv[tid] || (ov == bv[tid] && oi < bi[tid])) {
                bv[tid] = ov;
                bi[tid] = oi;
            }
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        let nxt = bi[0];
        let pos = st.pos;
        tokens[u32(pos + 1)] = nxt;
        chosen = nxt;
        if (nxt == st.eos || pos + 2 >= st.max_len) {
            finished = 1;
            st.done = 1;
        } else {
            finished = 0;
            st.pos = pos + 1;
        }
    }
    workgroupBarrier();
    if (finished != 0) { return; }

    let tok = u32(chosen);
    var d = tid * 2u;
    loop {
        if (d >= pc.DD) { break; }
        let p = unpack2x16float(W_u32[pc.embed_off_u32 + ((tok * pc.DD + d) >> 1u)]);
        xd[d] = p.x;
        xd[d + 1u] = p.y;
        d += 512u;
    }
}
"#;
