pub mod ffi;

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::Arc;
use std::time::Instant;

use crate::backend::common::{
    compute_fft_twiddles, compute_mel_bin_ranges, compute_rope_tables_packed, transpose_conv_weights, QuantMode,
};
use crate::backend::cuda::ffi::*;
use crate::backend::{Backend, BackendKind, ChunkOutput, ChunkTiming, DeviceInfo};
use crate::error::{Error, Result};
use crate::model::Model;

const PTX_SM80: &[u8] = include_bytes!("../../../kernels/cuda/cohere_sm80.ptx");
const PTX_SM75: &[u8] = include_bytes!("../../../kernels/cuda/cohere_sm75.ptx");
const PTX_COND_SM80: &[u8] = include_bytes!("../../../kernels/cuda/cohere_cond_sm80.ptx");
const PTX_COND_SM75: &[u8] = include_bytes!("../../../kernels/cuda/cohere_cond_sm75.ptx");

const EPI_STORE: i32 = 0;
const EPI_SWIGLU: i32 = 1;
const EPI_GLU: i32 = 2;
const EPI_SILU: i32 = 3;
const EPI_RESIDUAL: i32 = 4;
const EPI_FLOAT: i32 = 5;
const EPI_ARGMAX: i32 = 6;

const MAX_ROWS: usize = 8;
const DA_THREADS_SELF_PROMPT: u32 = 128; // NSG = 4
const DA_THREADS: u32 = 256; // NSG = 8

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RunState {
    pos: i32,
    done: i32,
    prompt_len: i32,
    max_len: i32,
    eos: i32,
    enc_len: i32,
    n_samples: i32,
    t: i32,
    t1: i32,
    t2: i32,
    pad0: i32,
    pad1: i32,
}

pub fn enumerate_devices() -> Vec<DeviceInfo> {
    let Ok(drv) = CudaDriver::get() else {
        return Vec::new();
    };
    let mut count: c_int = 0;
    if unsafe { (drv.cuDeviceGetCount)(&mut count) } != CUDA_SUCCESS || count <= 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..count {
        let mut dev: CUdevice = 0;
        if unsafe { (drv.cuDeviceGet)(&mut dev, i) } != CUDA_SUCCESS {
            continue;
        }
        let mut name_buf = [0 as c_char; 256];
        let _ = unsafe { (drv.cuDeviceGetName)(name_buf.as_mut_ptr(), 256, dev) };
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned() };
        let mut mem: usize = 0;
        let _ = unsafe { (drv.cuDeviceTotalMem_v2)(&mut mem, dev) };
        let mut major = 0;
        let mut minor = 0;
        let mut sms = 0;
        let mut l2 = 0;
        unsafe {
            (drv.cuDeviceGetAttribute)(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
            (drv.cuDeviceGetAttribute)(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
            (drv.cuDeviceGetAttribute)(&mut sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
            (drv.cuDeviceGetAttribute)(&mut l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
        }
        out.push(DeviceInfo {
            backend: BackendKind::Cuda,
            index: i as usize,
            name,
            vendor: "NVIDIA".into(),
            vram_bytes: mem as u64,
            details: format!("sm_{major}{minor}, {sms} SMs, {} MiB L2", l2 / (1024 * 1024)),
        });
    }
    out
}

struct DevBuf {
    ptr: CUdeviceptr,
    #[allow(dead_code)]
    bytes: usize,
}

impl DevBuf {
    fn alloc(drv: &CudaDriver, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(64);
        let mut ptr: CUdeviceptr = 0;
        drv.check(unsafe { (drv.cuMemAlloc_v2)(&mut ptr, alloc_bytes) }, "cuMemAlloc")?;
        Ok(Self { ptr, bytes: alloc_bytes })
    }

    fn upload<T>(drv: &CudaDriver, data: &[T]) -> Result<Self> {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::alloc(drv, bytes)?;
        if bytes > 0 {
            drv.check(
                unsafe { (drv.cuMemcpyHtoD_v2)(buf.ptr, data.as_ptr() as *const c_void, bytes) },
                "cuMemcpyHtoD",
            )?;
        }
        Ok(buf)
    }
}

struct PinnedBuf {
    host: *mut c_void,
    dev: CUdeviceptr,
    #[allow(dead_code)]
    bytes: usize,
}

unsafe impl Send for PinnedBuf {}

impl PinnedBuf {
    fn alloc(drv: &CudaDriver, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(64);
        let mut host: *mut c_void = std::ptr::null_mut();
        drv.check(
            unsafe { (drv.cuMemHostAlloc)(&mut host, alloc_bytes, CU_MEMHOSTALLOC_DEVICEMAP) },
            "cuMemHostAlloc",
        )?;
        let mut dev: CUdeviceptr = 0;
        drv.check(
            unsafe { (drv.cuMemHostGetDevicePointer_v2)(&mut dev, host, 0) },
            "cuMemHostGetDevicePointer",
        )?;
        Ok(Self {
            host,
            dev,
            bytes: alloc_bytes,
        })
    }
}

#[derive(Clone, Copy)]
struct DecMatRef {
    w_ptr: CUdeviceptr,
    s_ptr: CUdeviceptr,
    rows_per_warp: usize,
    q4_func: CUfunction,
    q4_per_block: usize,
    q4_threads: u32,
    q4_specialized: bool,
    epi: i32,
    use_norm: i32,
}

struct DecLayerRefs {
    qkv: DecMatRef,
    self_o: DecMatRef,
    cross_q: DecMatRef,
    cross_o: DecMatRef,
    gate_up: DecMatRef,
    down: DecMatRef,
    input_norm: CUdeviceptr,
    cross_norm: CUdeviceptr,
    mlp_norm: CUdeviceptr,
    q_norm: CUdeviceptr,
    k_norm: CUdeviceptr,
    cross_q_norm: CUdeviceptr,
    cache_k: CUdeviceptr,
    cache_v: CUdeviceptr,
    cross_kv: CUdeviceptr,
}

struct Kernels {
    gemm_16x16: CUfunction,
    gemm_16x16_p: CUfunction,
    gemm_16x32: CUfunction,
    gemm_16x32_p: CUfunction,
    gemm_32x32_p: CUfunction,
    gemm_32x64: CUfunction,
    gemm_64x32: CUfunction,
    gemm_64x32_p: CUfunction,
    gemm_64x64: CUfunction,
    gemm_64x64_p: CUfunction,
    rmsnorm_rows: CUfunction,
    gemv_q4_store_norm_k1024_l32_t256: CUfunction,
    gemv_q4_res_k1024_l32_t256: CUfunction,
    gemv_q4_res_k3072_l32_t256: CUfunction,
    gemv_q4_swiglu_norm_k1024_l32_r2_t256: CUfunction,
    gemv_q4_argmax_norm_k1024_l32_r4_t256: CUfunction,
    gemv_q4_r1_rows: CUfunction,
    gemv_q4_generic: CUfunction,
    gemv_q8_r1: CUfunction,
    gemv_q8_r2: CUfunction,
    gemv_q8_r4: CUfunction,
    gemv_q8_r1_rows: CUfunction,
    gemv_f16_r2: CUfunction,
    gemv_f16_r1_rows: CUfunction,
    quantize_rows_q4: CUfunction,
    quantize_rows_q8: CUfunction,
    qk_norm_rope: CUfunction,
    qk_norm_rope96: CUfunction,
    qk_norm_rope160: CUfunction,
    attn_enc: CUfunction,
    attn_enc_96: CUfunction,
    attn_enc_160: CUfunction,
    dwconv_silu: CUfunction,
    mel_frames: CUfunction,
    mel_stats: CUfunction,
    sub_conv0: CUfunction,
    sub_dw: CUfunction,
    cross_kv_norm_transpose: CUfunction,
    dec_embed: CUfunction,
    dec_prep: CUfunction,
    dec_self_attn: CUfunction,
    dec_self_attn_one: CUfunction,
    dec_cross_attn: CUfunction,
    dec_next: CUfunction,
    dec_next_cond: Option<CUfunction>,
}

struct EncBucket {
    max_t3: usize,
    graph: CUgraphExec,
}

pub struct CudaBackend {
    drv: &'static CudaDriver,
    device: CUdevice,
    ctx: CUcontext,
    module: CUmodule,
    cond_module: Option<CUmodule>,
    stream: CUstream,
    ev_start: CUevent,
    ev_enc: CUevent,
    ev_end: CUevent,
    ev_batch: [CUevent; 2],
    model: Arc<Model>,
    quant: QuantMode,
    info: DeviceInfo,
    kernels: Kernels,

    d_weights: DevBuf,
    d_packed: Option<DevBuf>,
    d_cross_kv_w: DevBuf,
    d_cross_kn_w: DevBuf,
    d_audio: DevBuf,
    d_mel: DevBuf,
    d_mel_stats: DevBuf,
    d_mel_tw: DevBuf,
    d_mel_bin_range: DevBuf,
    d_conv_w: DevBuf,
    sub_conv0_w_off: u64,
    sub_dw1_w_off: u64,
    sub_dw2_w_off: u64,
    enc_dw_w_offs: Vec<u64>,
    d_sub0: DevBuf,
    d_sub1: DevBuf,
    d_sub1p: DevBuf,
    d_sub2: DevBuf,
    d_sub2p: DevBuf,
    d_x: DevBuf,
    d_xn: DevBuf,
    d_h: DevBuf,
    d_qkv: DevBuf,
    d_ah: DevBuf,
    d_g: DevBuf,
    d_g2: DevBuf,
    d_enc: DevBuf,
    d_enc_cossin: DevBuf,
    d_dec_cossin: DevBuf,
    d_cross_kv: DevBuf,
    d_xd: DevBuf,
    d_dqkv: DevBuf,
    d_dah: DevBuf,
    d_dq: DevBuf,
    d_dh: DevBuf,
    d_logits: DevBuf,
    d_cache_k: DevBuf,
    d_cache_v: DevBuf,
    d_tokens: DevBuf,
    d_state: DevBuf,

    h_audio: PinnedBuf,
    h_done: PinnedBuf,
    h_state: PinnedBuf,
    h_tokens: PinnedBuf,

    dec_layers: Vec<DecLayerRefs>,
    dec_head: DecMatRef,
    dec_embed_ptr: CUdeviceptr,
    dec_final_norm_ptr: CUdeviceptr,

    // Pre-captured CUDA Graphs (encoder buckets + conditional decode loop + fallback step graphs)
    enc_buckets: Vec<EncBucket>,
    graph_dec_loop: Option<(usize, CUgraphExec)>,
    graph_while_step: Option<CUgraphExec>,
    graph_prompt: Option<(usize, CUgraphExec)>,
    graph_steps_4: CUgraphExec,
    graph_steps_8: CUgraphExec,

    max_t3: usize,
    max_audio_samples: usize,
    sm_major: i32,
}

unsafe impl Send for CudaBackend {}

impl CudaBackend {
    pub fn new(model: Arc<Model>, quant: QuantMode, device_index: usize) -> Result<Self> {
        let drv = CudaDriver::get()?;
        let devs = enumerate_devices();
        let info = devs
            .into_iter()
            .find(|d| d.index == device_index)
            .ok_or_else(|| Error::BackendUnavailable(format!("CUDA device #{device_index} not found")))?;

        let mut device: CUdevice = 0;
        drv.check(unsafe { (drv.cuDeviceGet)(&mut device, device_index as c_int) }, "cuDeviceGet")?;
        let mut ctx: CUcontext = std::ptr::null_mut();
        drv.check(unsafe { (drv.cuDevicePrimaryCtxRetain)(&mut ctx, device) }, "cuDevicePrimaryCtxRetain")?;
        drv.check(unsafe { (drv.cuCtxSetCurrent)(ctx) }, "cuCtxSetCurrent")?;

        let mut major = 0;
        unsafe {
            (drv.cuDeviceGetAttribute)(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
        }
        let ptx_slice = if major >= 8 { PTX_SM80 } else { PTX_SM75 };
        let mut ptx_nul = Vec::with_capacity(ptx_slice.len() + 1);
        ptx_nul.extend_from_slice(ptx_slice);
        ptx_nul.push(0);

        let mut module: CUmodule = std::ptr::null_mut();
        drv.check(
            unsafe { (drv.cuModuleLoadData)(&mut module, ptx_nul.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;

        // Optionally load conditional-graph companion PTX on CUDA 12.4+ drivers
        let has_cond_api = drv.cuGraphCreate.is_some()
            && drv.cuGraphConditionalHandleCreate.is_some()
            && drv.cuGraphAddNode.is_some()
            && drv.cuGraphAddChildGraphNode.is_some()
            && drv.cuStreamBeginCaptureToGraph.is_some();
        let (cond_module, dec_next_cond) = if has_cond_api {
            let cond_slice = if major >= 8 { PTX_COND_SM80 } else { PTX_COND_SM75 };
            let mut cond_nul = Vec::with_capacity(cond_slice.len() + 1);
            cond_nul.extend_from_slice(cond_slice);
            cond_nul.push(0);
            let mut cm: CUmodule = std::ptr::null_mut();
            if unsafe { (drv.cuModuleLoadData)(&mut cm, cond_nul.as_ptr() as *const c_void) } == CUDA_SUCCESS {
                if let Ok(f) = drv.get_function(cm, "dec_next_cond") {
                    (Some(cm), Some(f))
                } else {
                    unsafe { (drv.cuModuleUnload)(cm) };
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let kernels = Kernels {
            gemm_16x16: drv.get_function(module, "gemm_16x16")?,
            gemm_16x16_p: drv.get_function(module, "gemm_16x16_p")?,
            gemm_16x32: drv.get_function(module, "gemm_16x32")?,
            gemm_16x32_p: drv.get_function(module, "gemm_16x32_p")?,
            gemm_32x32_p: drv.get_function(module, "gemm_32x32_p")?,
            gemm_32x64: drv.get_function(module, "gemm_32x64")?,
            gemm_64x32: drv.get_function(module, "gemm_64x32")?,
            gemm_64x32_p: drv.get_function(module, "gemm_64x32_p")?,
            gemm_64x64: drv.get_function(module, "gemm_64x64")?,
            gemm_64x64_p: drv.get_function(module, "gemm_64x64_p")?,
            rmsnorm_rows: drv.get_function(module, "rmsnorm_rows")?,
            gemv_q4_store_norm_k1024_l32_t256: drv.get_function(module, "gemv_q4_store_norm_k1024_l32_t256")?,
            gemv_q4_res_k1024_l32_t256: drv.get_function(module, "gemv_q4_res_k1024_l32_t256")?,
            gemv_q4_res_k3072_l32_t256: drv.get_function(module, "gemv_q4_res_k3072_l32_t256")?,
            gemv_q4_swiglu_norm_k1024_l32_r2_t256: drv.get_function(module, "gemv_q4_swiglu_norm_k1024_l32_r2_t256")?,
            gemv_q4_argmax_norm_k1024_l32_r4_t256: drv.get_function(module, "gemv_q4_argmax_norm_k1024_l32_r4_t256")?,
            gemv_q4_r1_rows: drv.get_function(module, "gemv_q4_r1_rows")?,
            gemv_q4_generic: drv.get_function(module, "gemv_q4_generic")?,
            gemv_q8_r1: drv.get_function(module, "gemv_q8_r1")?,
            gemv_q8_r2: drv.get_function(module, "gemv_q8_r2")?,
            gemv_q8_r4: drv.get_function(module, "gemv_q8_r4")?,
            gemv_q8_r1_rows: drv.get_function(module, "gemv_q8_r1_rows")?,
            gemv_f16_r2: drv.get_function(module, "gemv_f16_r2")?,
            gemv_f16_r1_rows: drv.get_function(module, "gemv_f16_r1_rows")?,
            quantize_rows_q4: drv.get_function(module, "quantize_rows_q4")?,
            quantize_rows_q8: drv.get_function(module, "quantize_rows_q8")?,
            qk_norm_rope: drv.get_function(module, "qk_norm_rope")?,
            qk_norm_rope96: drv.get_function(module, "qk_norm_rope96")?,
            qk_norm_rope160: drv.get_function(module, "qk_norm_rope160")?,
            attn_enc: drv.get_function(module, "attn_enc")?,
            attn_enc_96: drv.get_function(module, "attn_enc_96")?,
            attn_enc_160: drv.get_function(module, "attn_enc_160")?,
            dwconv_silu: drv.get_function(module, "dwconv_silu")?,
            mel_frames: drv.get_function(module, "mel_frames")?,
            mel_stats: drv.get_function(module, "mel_stats")?,
            sub_conv0: drv.get_function(module, "sub_conv0")?,
            sub_dw: drv.get_function(module, "sub_dw")?,
            cross_kv_norm_transpose: drv.get_function(module, "cross_kv_norm_transpose")?,
            dec_embed: drv.get_function(module, "dec_embed")?,
            dec_prep: drv.get_function(module, "dec_prep")?,
            dec_self_attn: drv.get_function(module, "dec_self_attn")?,
            dec_self_attn_one: drv.get_function(module, "dec_self_attn_one")?,
            dec_cross_attn: drv.get_function(module, "dec_cross_attn")?,
            dec_next: drv.get_function(module, "dec_next")?,
            dec_next_cond,
        };

        let mut stream: CUstream = std::ptr::null_mut();
        drv.check(unsafe { (drv.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        let mut ev_start: CUevent = std::ptr::null_mut();
        let mut ev_enc: CUevent = std::ptr::null_mut();
        let mut ev_end: CUevent = std::ptr::null_mut();
        let mut ev_b0: CUevent = std::ptr::null_mut();
        let mut ev_b1: CUevent = std::ptr::null_mut();
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev_start, 0) }, "cuEventCreate")?;
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev_enc, 0) }, "cuEventCreate")?;
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev_end, 0) }, "cuEventCreate")?;
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev_b0, 0) }, "cuEventCreate")?;
        drv.check(unsafe { (drv.cuEventCreate)(&mut ev_b1, 0) }, "cuEventCreate")?;

        let d_weights = DevBuf::upload(drv, model.weights_bytes())?;

        let cfg = &model.config;
        let max_audio_samples = (cfg.mel.max_clip_s * 16000.0) as usize + 16000;
        let max_frames = (cfg.mel.max_clip_s * 16000.0) as usize / cfg.mel.hop + 1;
        let max_t1 = (max_frames - 1) / 2 + 1;
        let max_t2 = (max_t1 - 1) / 2 + 1;
        let max_t3 = (max_t2 - 1) / 2 + 1;
        let max_len = cfg.max_length;

        let d_enc_dim = cfg.encoder.dim;
        let f_enc = cfg.encoder.ffn;
        let sub_ch = cfg.encoder.sub_channels;
        let bins = cfg.mel.bins;
        let dd = cfg.decoder.dim;
        let l_dec = cfg.decoder.layers;
        let ckv_dim = cfg.decoder.cross_kv_heads() * cfg.decoder.head_dim;

        let mel_tw = compute_fft_twiddles(cfg.mel.n_fft);
        let mel_bin_range = compute_mel_bin_ranges(model.f32_slice("mel.filters")?, bins, cfg.mel.n_fft / 2 + 1);
        let enc_cossin = compute_rope_tables_packed(max_t3 + 8, cfg.encoder.head_dim(), cfg.encoder.rope_theta);
        let dec_cossin = compute_rope_tables_packed(max_len + 8, cfg.decoder.head_dim, cfg.decoder.rope_theta);

        // Transpose depthwise/conv0 weights from [C][KS] to [KS][C] once at load for coalesced GPU loads
        let mut conv_w_host: Vec<f32> = Vec::new();
        let mut push_conv_t = |name: &str, ch: usize, ks: usize| -> Result<u64> {
            let off = (conv_w_host.len() * 4) as u64;
            let t = transpose_conv_weights(model.f32_slice(name)?, ch, ks);
            conv_w_host.extend_from_slice(&t);
            Ok(off)
        };
        let sub_conv0_w_off = push_conv_t("sub.conv0.w", sub_ch, 9)?;
        let sub_dw1_w_off = push_conv_t("sub.dw1.w", sub_ch, 9)?;
        let sub_dw2_w_off = push_conv_t("sub.dw2.w", sub_ch, 9)?;
        let mut enc_dw_w_offs = Vec::with_capacity(cfg.encoder.layers);
        for i in 0..cfg.encoder.layers {
            enc_dw_w_offs.push(push_conv_t(&format!("enc.{i}.conv.dw.w"), d_enc_dim, cfg.encoder.conv_kernel)?);
        }

        let d_audio = DevBuf::alloc(drv, max_audio_samples * 4)?;
        let d_mel = DevBuf::alloc(drv, max_frames * bins * 4)?;
        let d_mel_stats = DevBuf::alloc(drv, bins * 8)?;
        let d_mel_tw = DevBuf::upload(drv, &mel_tw)?;
        let d_mel_bin_range = DevBuf::upload(drv, &mel_bin_range)?;
        let d_conv_w = DevBuf::upload(drv, &conv_w_host)?;

        // Reuse d_sub0 as scratch for the merged cross.kv.w GEMM at the end of the encoder
        let sub0_bytes = (max_t1 * (bins / 2) * sub_ch * 2).max(l_dec * max_t3 * 2 * ckv_dim * 2);
        let d_sub0 = DevBuf::alloc(drv, sub0_bytes)?;
        let d_sub1 = DevBuf::alloc(drv, max_t2 * (bins / 4) * sub_ch * 2)?;
        let d_sub1p = DevBuf::alloc(drv, max_t2 * (bins / 4) * sub_ch * 2)?;
        let d_sub2 = DevBuf::alloc(drv, max_t3 * (bins / 8) * sub_ch * 2)?;
        let d_sub2p = DevBuf::alloc(drv, max_t3 * (bins / 8) * sub_ch * 2)?;

        let d_x = DevBuf::alloc(drv, max_t3 * d_enc_dim * 4)?;
        let d_xn = DevBuf::alloc(drv, max_t3 * d_enc_dim * 2)?;
        let d_h = DevBuf::alloc(drv, max_t3 * f_enc * 2)?;
        let d_qkv = DevBuf::alloc(drv, (max_t3 + 32) * 3 * d_enc_dim * 2)?;
        let d_ah = DevBuf::alloc(drv, max_t3 * d_enc_dim * 2)?;
        let d_g = DevBuf::alloc(drv, max_t3 * d_enc_dim * 2)?;
        let d_g2 = DevBuf::alloc(drv, max_t3 * d_enc_dim * 2)?;
        let d_enc = DevBuf::alloc(drv, max_t3 * d_enc_dim * 2)?;
        let d_enc_cossin = DevBuf::upload(drv, &enc_cossin)?;
        let d_dec_cossin = DevBuf::upload(drv, &dec_cossin)?;

        // Merge all decoder layers' cross.kv.w and cross.kn on GPU so cross-KV runs as 1 GEMM + 1 transpose
        let ckv_layer_w_bytes = 2 * ckv_dim * d_enc_dim * 2;
        let ckn_layer_bytes = cfg.decoder.head_dim * 4;
        let d_cross_kv_w = DevBuf::alloc(drv, l_dec * ckv_layer_w_bytes)?;
        let d_cross_kn_w = DevBuf::alloc(drv, l_dec * ckn_layer_bytes)?;
        for i in 0..l_dec {
            let w_src = d_weights.ptr + model.offset(&format!("dec.{i}.cross.kv.w"))? as u64;
            let kn_src = d_weights.ptr + model.offset(&format!("dec.{i}.cross.kn"))? as u64;
            drv.check(
                unsafe { (drv.cuMemcpyDtoD_v2)(d_cross_kv_w.ptr + (i * ckv_layer_w_bytes) as u64, w_src, ckv_layer_w_bytes) },
                "merge cross.kv.w",
            )?;
            drv.check(
                unsafe { (drv.cuMemcpyDtoD_v2)(d_cross_kn_w.ptr + (i * ckn_layer_bytes) as u64, kn_src, ckn_layer_bytes) },
                "merge cross.kn",
            )?;
        }

        let d_cross_kv = DevBuf::alloc(drv, l_dec * max_t3 * 2 * ckv_dim * 2)?;
        let d_xd = DevBuf::alloc(drv, MAX_ROWS * dd * 4)?;
        let qkv_dec_dim = (cfg.decoder.heads + 2 * cfg.decoder.kv_heads) * cfg.decoder.head_dim;
        let d_dqkv = DevBuf::alloc(drv, MAX_ROWS * qkv_dec_dim * 2)?;
        let d_dah = DevBuf::alloc(drv, MAX_ROWS * dd * 2)?;
        let d_dq = DevBuf::alloc(drv, MAX_ROWS * dd * 2)?;
        let d_dh = DevBuf::alloc(drv, MAX_ROWS * cfg.decoder.ffn * 2)?;
        let d_logits = DevBuf::alloc(drv, cfg.decoder.vocab * 8)?;
        let cache_layer_bytes = cfg.decoder.kv_heads * max_len * cfg.decoder.head_dim * 2;
        let d_cache_k = DevBuf::alloc(drv, l_dec * cache_layer_bytes)?;
        let d_cache_v = DevBuf::alloc(drv, l_dec * cache_layer_bytes)?;
        let d_tokens = DevBuf::alloc(drv, max_len * 4)?;
        let d_state = DevBuf::alloc(drv, std::mem::size_of::<RunState>())?;

        let h_audio = PinnedBuf::alloc(drv, max_audio_samples * 4)?;
        let h_done = PinnedBuf::alloc(drv, 64)?;
        let h_state = PinnedBuf::alloc(drv, std::mem::size_of::<RunState>())?;
        let h_tokens = PinnedBuf::alloc(drv, max_len * 4)?;

        let (d_packed, dec_layers, dec_head) = Self::prepare_decoder(
            drv,
            stream,
            &kernels,
            &model,
            d_weights.ptr,
            d_cache_k.ptr,
            d_cache_v.ptr,
            d_cross_kv.ptr,
            cache_layer_bytes,
            max_t3 * 2 * ckv_dim * 2,
            quant,
        )?;

        let dec_embed_ptr = d_weights.ptr + model.offset("dec.embed")? as u64;
        let dec_final_norm_ptr = d_weights.ptr + model.offset("dec.norm")? as u64;

        let mut backend = Self {
            drv,
            device,
            ctx,
            module,
            cond_module,
            stream,
            ev_start,
            ev_enc,
            ev_end,
            ev_batch: [ev_b0, ev_b1],
            model,
            quant,
            info,
            kernels,
            d_weights,
            d_packed,
            d_cross_kv_w,
            d_cross_kn_w,
            d_audio,
            d_mel,
            d_mel_stats,
            d_mel_tw,
            d_mel_bin_range,
            d_conv_w,
            sub_conv0_w_off,
            sub_dw1_w_off,
            sub_dw2_w_off,
            enc_dw_w_offs,
            d_sub0,
            d_sub1,
            d_sub1p,
            d_sub2,
            d_sub2p,
            d_x,
            d_xn,
            d_h,
            d_qkv,
            d_ah,
            d_g,
            d_g2,
            d_enc,
            d_enc_cossin,
            d_dec_cossin,
            d_cross_kv,
            d_xd,
            d_dqkv,
            d_dah,
            d_dq,
            d_dh,
            d_logits,
            d_cache_k,
            d_cache_v,
            d_tokens,
            d_state,
            h_audio,
            h_done,
            h_state,
            h_tokens,
            dec_layers,
            dec_head,
            dec_embed_ptr,
            dec_final_norm_ptr,
            enc_buckets: Vec::new(),
            graph_dec_loop: None,
            graph_while_step: None,
            graph_prompt: None,
            graph_steps_4: std::ptr::null_mut(),
            graph_steps_8: std::ptr::null_mut(),
            max_t3,
            max_audio_samples,
            sm_major: major,
        };

        // Pre-capture bucketed encoder CUDA Graphs (covers any clip length 0..35 s in 1 cuGraphLaunch!)
        for &cap in &[32usize, 64, 112, 176, 288, max_t3] {
            let b_t3 = cap.min(max_t3);
            if backend.enc_buckets.last().is_some_and(|b| b.max_t3 == b_t3) {
                continue;
            }
            let g = backend.capture_encoder_graph(b_t3)?;
            backend.enc_buckets.push(EncBucket { max_t3: b_t3, graph: g });
        }

        // Pre-capture reusable decoder CUDA Graphs (+ conditional WHILE loop on CUDA 12.4+)
        backend.graph_steps_4 = backend.capture_decoder_graph(4, 1)?;
        backend.graph_steps_8 = backend.capture_decoder_graph(8, 1)?;
        if backend.kernels.dec_next_cond.is_some() {
            if let Ok(gw) = backend.capture_while_step_graph() {
                backend.graph_while_step = Some(gw);
            }
        }
        if let Some(p) = backend.model.config.prompts.values().next() {
            let plen = p.len();
            if plen > 0 && plen <= MAX_ROWS {
                if backend.kernels.dec_next_cond.is_some() {
                    if let Ok(gl) = backend.capture_dec_loop_graph(plen) {
                        backend.graph_dec_loop = Some((plen, gl));
                    }
                }
                if backend.graph_dec_loop.is_none() {
                    backend.graph_prompt = Some((plen, backend.capture_prompt_graph(plen)?));
                }
            }
        }
        Ok(backend)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_decoder(
        drv: &CudaDriver,
        stream: CUstream,
        kernels: &Kernels,
        model: &Model,
        w_base: CUdeviceptr,
        cache_k_base: CUdeviceptr,
        cache_v_base: CUdeviceptr,
        cross_kv_base: CUdeviceptr,
        cache_layer_bytes: usize,
        cross_kv_layer_bytes: usize,
        quant: QuantMode,
    ) -> Result<(Option<DevBuf>, Vec<DecLayerRefs>, DecMatRef)> {
        let dc = &model.config.decoder;
        let role_specs: [(&str, i32, i32, usize); 6] = [
            ("self.qkv.w", EPI_STORE, 1, 1),
            ("self.o.w", EPI_RESIDUAL, 0, 1),
            ("cross.q.w", EPI_STORE, 1, 1),
            ("cross.o.w", EPI_RESIDUAL, 0, 1),
            ("mlp.gu.w", EPI_SWIGLU, 1, 2),
            ("mlp.down.w", EPI_RESIDUAL, 0, 1),
        ];

        let q4_select = |epi: i32, norm: i32, k: usize| -> (CUfunction, usize, u32, bool) {
            match (norm != 0, epi, k) {
                (true, EPI_STORE, 1024) => (kernels.gemv_q4_store_norm_k1024_l32_t256, 8, 256, true),
                (false, EPI_RESIDUAL, 1024) => (kernels.gemv_q4_res_k1024_l32_t256, 8, 256, true),
                (false, EPI_RESIDUAL, 3072) => (kernels.gemv_q4_res_k3072_l32_t256, 8, 256, true),
                (true, EPI_SWIGLU, 1024) => (kernels.gemv_q4_swiglu_norm_k1024_l32_r2_t256, 16, 256, true),
                (true, EPI_ARGMAX, 1024) => (kernels.gemv_q4_argmax_norm_k1024_l32_r4_t256, 32, 256, true),
                _ => (kernels.gemv_q4_generic, 8, 256, false),
            }
        };

        let mut jobs: Vec<(String, i32, i32, usize)> = Vec::new();
        let head_rpw = match quant {
            QuantMode::Int4 => 4,
            QuantMode::Int8 => 4,
            QuantMode::Fp16 => 2,
        };
        jobs.push(("dec.embed".into(), EPI_ARGMAX, 1, head_rpw));
        for i in 0..dc.layers {
            for &(suffix, epi, norm, rpw_q4) in &role_specs {
                let rpw = match quant {
                    QuantMode::Int4 => rpw_q4,
                    QuantMode::Int8 => if epi == EPI_SWIGLU { 2 } else { 4 },
                    QuantMode::Fp16 => 2,
                };
                jobs.push((format!("dec.{i}.{suffix}"), epi, norm, rpw));
            }
        }

        let mut refs: std::collections::HashMap<String, DecMatRef> = std::collections::HashMap::new();
        let d_packed = if quant == QuantMode::Fp16 {
            for (name, epi, norm, rpw) in &jobs {
                let k = model.entry(name)?.shape[1];
                let (q4_func, q4_per_block, q4_threads, q4_specialized) = q4_select(*epi, *norm, k);
                let ptr = w_base + model.offset(name)? as u64;
                refs.insert(
                    name.clone(),
                    DecMatRef {
                        w_ptr: ptr,
                        s_ptr: 0,
                        rows_per_warp: *rpw,
                        q4_func,
                        q4_per_block,
                        q4_threads,
                        q4_specialized,
                        epi: *epi,
                        use_norm: *norm,
                    },
                );
            }
            None
        } else {
            let mut offsets: Vec<(String, usize, usize, usize, usize, i32, i32, usize)> = Vec::new();
            let mut total = 0usize;
            for (name, epi, norm, rpw) in &jobs {
                let entry = model.entry(name)?;
                let rows = entry.shape[0];
                let k = entry.shape[1];
                let q_off = total;
                let s_off = q_off + if quant == QuantMode::Int4 { rows * k / 2 } else { rows * k };
                let s_bytes = if quant == QuantMode::Int4 { (rows * k / 32) * 4 } else { rows * 4 };
                total = (s_off + s_bytes + 255) & !255;
                offsets.push((name.clone(), q_off, s_off, rows, k, *epi, *norm, *rpw));
            }
            let packed = DevBuf::alloc(drv, total)?;
            for (name, q_off, s_off, rows, k, epi, norm, rpw) in offsets {
                let src_ptr = w_base + model.offset(&name)? as u64;
                let q_ptr = packed.ptr + q_off as u64;
                let s_ptr = packed.ptr + s_off as u64;
                let rows_i = rows as i32;
                let k_i = k as i32;
                if quant == QuantMode::Int4 {
                    let g = (k / 32) as u32;
                    let mut params: [*mut c_void; 5] = [
                        &src_ptr as *const _ as *mut c_void,
                        &q_ptr as *const _ as *mut c_void,
                        &s_ptr as *const _ as *mut c_void,
                        &rows_i as *const _ as *mut c_void,
                        &k_i as *const _ as *mut c_void,
                    ];
                    drv.check(
                        unsafe {
                            (drv.cuLaunchKernel)(
                                kernels.quantize_rows_q4,
                                g.div_ceil(32), (rows as u32).div_ceil(8), 1,
                                32, 8, 1,
                                0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                            )
                        },
                        "quantize_rows_q4",
                    )?;
                } else {
                    let mut params: [*mut c_void; 4] = [
                        &src_ptr as *const _ as *mut c_void,
                        &q_ptr as *const _ as *mut c_void,
                        &s_ptr as *const _ as *mut c_void,
                        &k_i as *const _ as *mut c_void,
                    ];
                    drv.check(
                        unsafe {
                            (drv.cuLaunchKernel)(
                                kernels.quantize_rows_q8,
                                rows as u32, 1, 1,
                                256, 1, 1,
                                0, stream, params.as_mut_ptr(), std::ptr::null_mut(),
                            )
                        },
                        "quantize_rows_q8",
                    )?;
                }
                let (q4_func, q4_per_block, q4_threads, q4_specialized) = q4_select(epi, norm, k);
                refs.insert(
                    name,
                    DecMatRef {
                        w_ptr: q_ptr,
                        s_ptr,
                        rows_per_warp: rpw,
                        q4_func,
                        q4_per_block,
                        q4_threads,
                        q4_specialized,
                        epi,
                        use_norm: norm,
                    },
                );
            }
            drv.check(unsafe { (drv.cuStreamSynchronize)(stream) }, "quantize sync")?;
            Some(packed)
        };

        let mut layers = Vec::with_capacity(dc.layers);
        for i in 0..dc.layers {
            let o = format!("dec.{i}.");
            layers.push(DecLayerRefs {
                qkv: refs[&format!("{o}self.qkv.w")],
                self_o: refs[&format!("{o}self.o.w")],
                cross_q: refs[&format!("{o}cross.q.w")],
                cross_o: refs[&format!("{o}cross.o.w")],
                gate_up: refs[&format!("{o}mlp.gu.w")],
                down: refs[&format!("{o}mlp.down.w")],
                input_norm: w_base + model.offset(&format!("{o}input_layernorm"))? as u64,
                cross_norm: w_base + model.offset(&format!("{o}post_attention_layernorm"))? as u64,
                mlp_norm: w_base + model.offset(&format!("{o}final_layernorm"))? as u64,
                q_norm: w_base + model.offset(&format!("{o}self.qn"))? as u64,
                k_norm: w_base + model.offset(&format!("{o}self.kn"))? as u64,
                cross_q_norm: w_base + model.offset(&format!("{o}cross.qn"))? as u64,
                cache_k: cache_k_base + (i * cache_layer_bytes) as u64,
                cache_v: cache_v_base + (i * cache_layer_bytes) as u64,
                cross_kv: cross_kv_base + (i * cross_kv_layer_bytes) as u64,
            });
        }
        let head = refs["dec.embed"];
        Ok((d_packed, layers, head))
    }

    #[inline]
    fn w_ptr(&self, name: &str) -> Result<CUdeviceptr> {
        Ok(self.d_weights.ptr + self.model.offset(name)? as u64)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemm_ptr(
        &self,
        x_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        has_bias: i32,
        out_ptr: CUdeviceptr,
        grid_m: usize,
        m_mode: i32,
        m_mult: i32,
        n: usize,
        k: usize,
        epi: i32,
        scale: f32,
    ) -> Result<()> {
        let paired = epi == EPI_SWIGLU || epi == EPI_GLU;
        // Match tile size to (M, N) so short clips (<= 5s) never waste half a BM=64 tile or under-fill SMs,
        // while medium/long clips use 8-warp BK=64 tiles with M-major L2 weight reuse.
        let (func, bm, bn, threads) = if grid_m <= 64 {
            if n <= 1280 {
                (if paired { self.kernels.gemm_16x16_p } else { self.kernels.gemm_16x16 }, 16usize, 16usize, 64u32)
            } else {
                (if paired { self.kernels.gemm_16x32_p } else { self.kernels.gemm_16x32 }, 16usize, 32usize, 128u32)
            }
        } else if grid_m <= 112 {
            if n >= 3072 {
                (if paired { self.kernels.gemm_64x64_p } else { self.kernels.gemm_64x64 }, 64usize, 64usize, 256u32)
            } else if n >= 2048 {
                (if paired { self.kernels.gemm_64x32_p } else { self.kernels.gemm_64x32 }, 64usize, 32usize, 128u32)
            } else if paired {
                (self.kernels.gemm_32x32_p, 32usize, 32usize, 128u32)
            } else {
                (self.kernels.gemm_32x64, 32usize, 64usize, 256u32)
            }
        } else if grid_m <= 224 {
            if n >= 2048 {
                (if paired { self.kernels.gemm_64x64_p } else { self.kernels.gemm_64x64 }, 64usize, 64usize, 256u32)
            } else {
                (if paired { self.kernels.gemm_64x32_p } else { self.kernels.gemm_64x32 }, 64usize, 32usize, 128u32)
            }
        } else if paired && n <= 1280 {
            (self.kernels.gemm_64x32_p, 64usize, 32usize, 128u32)
        } else {
            (if paired { self.kernels.gemm_64x64_p } else { self.kernels.gemm_64x64 }, 64usize, 64usize, 256u32)
        };
        let m_blocks = grid_m.div_ceil(bm);
        let n_blocks = n.div_ceil(bn);
        let split_k: u32 = if epi == EPI_RESIDUAL && (m_blocks * n_blocks) < 192 {
            if k >= 2048 && (m_blocks * n_blocks) <= 128 {
                4
            } else if k >= 768 {
                2
            } else {
                1
            }
        } else {
            1
        };
        let n_i = n as i32;
        let k_i = k as i32;
        let mut params: [*mut c_void; 12] = [
            &x_ptr as *const _ as *mut c_void,
            &w_ptr as *const _ as *mut c_void,
            &b_ptr as *const _ as *mut c_void,
            &out_ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &m_mode as *const _ as *mut c_void,
            &m_mult as *const _ as *mut c_void,
            &n_i as *const _ as *mut c_void,
            &k_i as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
            &epi as *const _ as *mut c_void,
            &has_bias as *const _ as *mut c_void,
        ];
        // M-major grid order (grid_x = M tiles, grid_y = N tiles) keeps all M-tiles sharing the same W columns
        // resident in L2 simultaneously so weights stream from DRAM once instead of ceil(M/BM) times!
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    func,
                    m_blocks as u32,
                    n_blocks as u32,
                    split_k,
                    threads, 1, 1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "gemm",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemm(
        &self,
        x_ptr: CUdeviceptr,
        w_name: &str,
        bias_name: Option<&str>,
        out_ptr: CUdeviceptr,
        grid_m: usize,
        m_mode: i32,
        m_mult: i32,
        n: usize,
        k: usize,
        epi: i32,
        scale: f32,
    ) -> Result<()> {
        let w_ptr = self.w_ptr(w_name)?;
        let (b_ptr, has_bias) = match bias_name {
            Some(bn) => (self.w_ptr(bn)?, 1i32),
            None => (self.d_weights.ptr, 0i32),
        };
        self.launch_gemm_ptr(x_ptr, w_ptr, b_ptr, has_bias, out_ptr, grid_m, m_mode, m_mult, n, k, epi, scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemv(
        &self,
        mat: DecMatRef,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        n: usize,
        k: usize,
        rows: usize,
        norm_ptr: CUdeviceptr,
    ) -> Result<u32> {
        let eps = self.model.config.decoder.eps as f32;
        let scale = 1.0f32;
        let gated = 1i32;
        let n_i = n as i32;
        let k_i = k as i32;
        let m_i = rows as i32;
        let rpw = if rows > 1 { 1 } else { mat.rows_per_warp };
        let per_block = 8 * rpw;
        let grid_x = n.div_ceil(per_block) as u32;

        match self.quant {
            QuantMode::Int4 => {
                if rows > 1 || !mat.q4_specialized {
                    let func = if rows > 1 { self.kernels.gemv_q4_r1_rows } else { self.kernels.gemv_q4_generic };
                    let gx = n.div_ceil(8) as u32;
                    let mut params: [*mut c_void; 14] = [
                        &mat.w_ptr as *const _ as *mut c_void,
                        &x_ptr as *const _ as *mut c_void,
                        &mat.s_ptr as *const _ as *mut c_void,
                        &out_ptr as *const _ as *mut c_void,
                        &self.d_state.ptr as *const _ as *mut c_void,
                        &norm_ptr as *const _ as *mut c_void,
                        &n_i as *const _ as *mut c_void,
                        &k_i as *const _ as *mut c_void,
                        &m_i as *const _ as *mut c_void,
                        &scale as *const _ as *mut c_void,
                        &eps as *const _ as *mut c_void,
                        &mat.epi as *const _ as *mut c_void,
                        &mat.use_norm as *const _ as *mut c_void,
                        &gated as *const _ as *mut c_void,
                    ];
                    self.drv.check(
                        unsafe {
                            (self.drv.cuLaunchKernel)(
                                func, gx, 1, 1, 256, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                            )
                        },
                        "gemv_q4_rows",
                    )?;
                    Ok(gx)
                } else {
                    let gx = n.div_ceil(mat.q4_per_block) as u32;
                    let mut params: [*mut c_void; 8] = [
                        &mat.w_ptr as *const _ as *mut c_void,
                        &x_ptr as *const _ as *mut c_void,
                        &mat.s_ptr as *const _ as *mut c_void,
                        &out_ptr as *const _ as *mut c_void,
                        &self.d_state.ptr as *const _ as *mut c_void,
                        &norm_ptr as *const _ as *mut c_void,
                        &n_i as *const _ as *mut c_void,
                        &eps as *const _ as *mut c_void,
                    ];
                    self.drv.check(
                        unsafe {
                            (self.drv.cuLaunchKernel)(
                                mat.q4_func, gx, 1, 1, mat.q4_threads, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                            )
                        },
                        "gemv_q4_v2",
                    )?;
                    Ok(gx)
                }
            }
            QuantMode::Int8 => {
                let func = if rows > 1 {
                    self.kernels.gemv_q8_r1_rows
                } else {
                    match rpw {
                        1 => self.kernels.gemv_q8_r1,
                        2 => self.kernels.gemv_q8_r2,
                        _ => self.kernels.gemv_q8_r4,
                    }
                };
                let mut params: [*mut c_void; 14] = [
                    &mat.w_ptr as *const _ as *mut c_void,
                    &x_ptr as *const _ as *mut c_void,
                    &mat.s_ptr as *const _ as *mut c_void,
                    &out_ptr as *const _ as *mut c_void,
                    &self.d_state.ptr as *const _ as *mut c_void,
                    &norm_ptr as *const _ as *mut c_void,
                    &n_i as *const _ as *mut c_void,
                    &k_i as *const _ as *mut c_void,
                    &m_i as *const _ as *mut c_void,
                    &scale as *const _ as *mut c_void,
                    &eps as *const _ as *mut c_void,
                    &mat.epi as *const _ as *mut c_void,
                    &mat.use_norm as *const _ as *mut c_void,
                    &gated as *const _ as *mut c_void,
                ];
                self.drv.check(
                    unsafe {
                        (self.drv.cuLaunchKernel)(
                            func, grid_x, 1, 1, 256, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    },
                    "gemv_q8",
                )?;
                Ok(grid_x)
            }
            QuantMode::Fp16 => {
                let func = if rows > 1 {
                    self.kernels.gemv_f16_r1_rows
                } else {
                    self.kernels.gemv_f16_r2
                };
                let mut params: [*mut c_void; 13] = [
                    &mat.w_ptr as *const _ as *mut c_void,
                    &x_ptr as *const _ as *mut c_void,
                    &out_ptr as *const _ as *mut c_void,
                    &self.d_state.ptr as *const _ as *mut c_void,
                    &norm_ptr as *const _ as *mut c_void,
                    &n_i as *const _ as *mut c_void,
                    &k_i as *const _ as *mut c_void,
                    &m_i as *const _ as *mut c_void,
                    &scale as *const _ as *mut c_void,
                    &eps as *const _ as *mut c_void,
                    &mat.epi as *const _ as *mut c_void,
                    &mat.use_norm as *const _ as *mut c_void,
                    &gated as *const _ as *mut c_void,
                ];
                self.drv.check(
                    unsafe {
                        (self.drv.cuLaunchKernel)(
                            func, grid_x, 1, 1, 256, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    },
                    "gemv_f16",
                )?;
                Ok(grid_x)
            }
        }
    }

    fn launch_rmsnorm(&self, x_ptr: CUdeviceptr, w_name: &str, y_ptr: CUdeviceptr, grid_rows: usize, d: usize, eps: f32) -> Result<()> {
        let w_ptr = self.w_ptr(w_name)?;
        let d_i = d as i32;
        let mut params: [*mut c_void; 6] = [
            &x_ptr as *const _ as *mut c_void,
            &w_ptr as *const _ as *mut c_void,
            &y_ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &d_i as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        let threads = if (d % 128) == 0 && (d / 4) <= 512 { (d / 4) as u32 } else { 256u32 };
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    self.kernels.rmsnorm_rows,
                    grid_rows as u32, 1, 1,
                    threads, 1, 1,
                    0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "rmsnorm_rows",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_norm_rope(
        &self,
        buf_ptr: CUdeviceptr,
        hd: usize,
        grid_rows: usize,
        row_stride: usize,
        q_heads: usize,
        k_heads: usize,
        q_off: usize,
        k_off: usize,
        qw_name: Option<&str>,
        kw_name: &str,
        cossin_ptr: CUdeviceptr,
        do_rope: bool,
        eps: f32,
    ) -> Result<()> {
        let kw_ptr = self.w_ptr(kw_name)?;
        let qw_ptr = match qw_name {
            Some(n) => self.w_ptr(n)?,
            None => kw_ptr,
        };
        let rs_i = row_stride as i32;
        let qh_i = q_heads as i32;
        let kh_i = k_heads as i32;
        let qo_i = q_off as i32;
        let ko_i = k_off as i32;
        let rope_i = if do_rope { 1i32 } else { 0i32 };
        if hd == 96 || hd == 160 {
            let func = if hd == 96 { self.kernels.qk_norm_rope96 } else { self.kernels.qk_norm_rope160 };
            let nwarps = 4usize;
            let mut params: [*mut c_void; 12] = [
                &buf_ptr as *const _ as *mut c_void,
                &qw_ptr as *const _ as *mut c_void,
                &kw_ptr as *const _ as *mut c_void,
                &cossin_ptr as *const _ as *mut c_void,
                &self.d_state.ptr as *const _ as *mut c_void,
                &rs_i as *const _ as *mut c_void,
                &qh_i as *const _ as *mut c_void,
                &kh_i as *const _ as *mut c_void,
                &qo_i as *const _ as *mut c_void,
                &ko_i as *const _ as *mut c_void,
                &rope_i as *const _ as *mut c_void,
                &eps as *const _ as *mut c_void,
            ];
            return self.drv.check(
                unsafe {
                    (self.drv.cuLaunchKernel)(
                        func,
                        grid_rows as u32,
                        (q_heads + k_heads).div_ceil(nwarps) as u32,
                        1,
                        (32 * nwarps) as u32, 1, 1,
                        0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                },
                "qk_norm_rope_spec",
            );
        }
        let hd_i = hd as i32;
        let mut params: [*mut c_void; 13] = [
            &buf_ptr as *const _ as *mut c_void,
            &qw_ptr as *const _ as *mut c_void,
            &kw_ptr as *const _ as *mut c_void,
            &cossin_ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &hd_i as *const _ as *mut c_void,
            &rs_i as *const _ as *mut c_void,
            &qh_i as *const _ as *mut c_void,
            &kh_i as *const _ as *mut c_void,
            &qo_i as *const _ as *mut c_void,
            &ko_i as *const _ as *mut c_void,
            &rope_i as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
        ];
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    self.kernels.qk_norm_rope,
                    grid_rows as u32,
                    (q_heads + k_heads) as u32,
                    1,
                    32, 1, 1,
                    0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "qk_norm_rope",
        )
    }

    fn encode_encoder_for_bucket(&self, bucket_t3: usize) -> Result<()> {
        let mc = &self.model.config.mel;
        let ec = &self.model.config.encoder;
        let dc = &self.model.config.decoder;
        let d = ec.dim;
        let f = ec.ffn;
        let hd = ec.head_dim();
        let sub_ch = ec.sub_channels;
        let bins = mc.bins;
        let eps = ec.eps as f32;

        // Upper-bound frame counts that can map to `bucket_t3`
        let max_t2 = bucket_t3 * 2;
        let max_t1 = max_t2 * 2;
        let max_t = max_t1 * 2;

        // 1. Mel (512-pt Real FFT + sparse filter ranges + coalesced mel_stats)
        let mel_win_ptr = self.w_ptr("mel.window")?;
        let mel_filters_ptr = self.w_ptr("mel.filters")?;
        let preemph = mc.preemphasis as f32;
        let log_guard = mc.log_guard as f32;
        let mut p_mel: [*mut c_void; 9] = [
            &self.d_audio.ptr as *const _ as *mut c_void,
            &mel_win_ptr as *const _ as *mut c_void,
            &self.d_mel_tw.ptr as *const _ as *mut c_void,
            &mel_filters_ptr as *const _ as *mut c_void,
            &self.d_mel_bin_range.ptr as *const _ as *mut c_void,
            &self.d_mel.ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &preemph as *const _ as *mut c_void,
            &log_guard as *const _ as *mut c_void,
        ];
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    self.kernels.mel_frames,
                    max_t.div_ceil(4) as u32, 1, 1,
                    128, 1, 1,
                    0, self.stream, p_mel.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "mel_frames",
        )?;

        let norm_eps = mc.norm_eps as f32;
        let mut p_stats: [*mut c_void; 4] = [
            &self.d_mel.ptr as *const _ as *mut c_void,
            &self.d_mel_stats.ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &norm_eps as *const _ as *mut c_void,
        ];
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    self.kernels.mel_stats,
                    bins.div_ceil(32) as u32, 1, 1,
                    256, 1, 1,
                    0, self.stream, p_stats.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "mel_stats",
        )?;

        // 2. Subsampler (transposed [9][256] weights + 4 freq outputs/thread)
        let w0 = self.d_conv_w.ptr + self.sub_conv0_w_off;
        let b0 = self.w_ptr("sub.conv0.b")?;
        let sc_i = sub_ch as i32;
        let bins_i = bins as i32;
        let mut p_c0: [*mut c_void; 8] = [
            &self.d_mel.ptr as *const _ as *mut c_void,
            &w0 as *const _ as *mut c_void,
            &b0 as *const _ as *mut c_void,
            &self.d_sub0.ptr as *const _ as *mut c_void,
            &self.d_mel_stats.ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &sc_i as *const _ as *mut c_void,
            &bins_i as *const _ as *mut c_void,
        ];
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    self.kernels.sub_conv0,
                    1, (bins / 2).div_ceil(4) as u32, max_t1 as u32,
                    256, 1, 1,
                    0, self.stream, p_c0.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "sub_conv0",
        )?;

        let launch_sub_dw = |in_p: CUdeviceptr, out_p: CUdeviceptr, stage: i32, max_to: usize, fi: usize, w_off: u64, bn: &str| -> Result<()> {
            let wp = self.d_conv_w.ptr + w_off;
            let bp = self.w_ptr(bn)?;
            let fi_i = fi as i32;
            let mut p: [*mut c_void; 8] = [
                &in_p as *const _ as *mut c_void,
                &wp as *const _ as *mut c_void,
                &bp as *const _ as *mut c_void,
                &out_p as *const _ as *mut c_void,
                &self.d_state.ptr as *const _ as *mut c_void,
                &stage as *const _ as *mut c_void,
                &fi_i as *const _ as *mut c_void,
                &sc_i as *const _ as *mut c_void,
            ];
            self.drv.check(
                unsafe {
                    (self.drv.cuLaunchKernel)(
                        self.kernels.sub_dw,
                        1, (fi / 2).div_ceil(4) as u32, max_to as u32,
                        256, 1, 1,
                        0, self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
                    )
                },
                "sub_dw",
            )
        };

        launch_sub_dw(self.d_sub0.ptr, self.d_sub1.ptr, 1, max_t2, bins / 2, self.sub_dw1_w_off, "sub.dw1.b")?;
        self.launch_gemm(self.d_sub1.ptr, "sub.pw1.w", Some("sub.pw1.b"), self.d_sub1p.ptr, max_t2 * (bins / 4), 1, (bins / 4) as i32, sub_ch, sub_ch, EPI_SILU, 1.0)?;
        launch_sub_dw(self.d_sub1p.ptr, self.d_sub2.ptr, 2, bucket_t3, bins / 4, self.sub_dw2_w_off, "sub.dw2.b")?;
        self.launch_gemm(self.d_sub2.ptr, "sub.pw2.w", Some("sub.pw2.b"), self.d_sub2p.ptr, bucket_t3 * (bins / 8), 0, (bins / 8) as i32, sub_ch, sub_ch, EPI_SILU, 1.0)?;
        self.launch_gemm(self.d_sub2p.ptr, "sub.out.w", Some("sub.out.b"), self.d_x.ptr, bucket_t3, 0, 1, d, ec.sub_freq_out * sub_ch, EPI_FLOAT, 1.0)?;

        // 3. Conformer layers
        let d_i = d as i32;
        let hd_i = hd as i32;
        let ks_i = ec.conv_kernel as i32;
        let attn_smem = (2 * 32 * hd * 2) as u32;

        for i in 0..ec.layers {
            let o = format!("enc.{i}.");

            self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_feed_forward1"), self.d_xn.ptr, bucket_t3, d, eps)?;
            self.launch_gemm(self.d_xn.ptr, &format!("{o}ff1.gu.w"), Some(&format!("{o}ff1.gu.b")), self.d_h.ptr, bucket_t3, 0, 1, f, d, EPI_SWIGLU, 1.0)?;
            self.launch_gemm(self.d_h.ptr, &format!("{o}ff1.down.w"), Some(&format!("{o}ff1.down.b")), self.d_x.ptr, bucket_t3, 0, 1, d, f, EPI_RESIDUAL, 0.5)?;

            self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_self_att"), self.d_xn.ptr, bucket_t3, d, eps)?;
            self.launch_gemm(self.d_xn.ptr, &format!("{o}attn.qkv.w"), None, self.d_qkv.ptr, bucket_t3, 0, 1, 3 * d, d, EPI_STORE, 1.0)?;
            self.launch_norm_rope(
                self.d_qkv.ptr, hd, bucket_t3, 3 * d, ec.heads, ec.heads, 0, d,
                Some(&format!("{o}attn.qn")), &format!("{o}attn.kn"),
                self.d_enc_cossin.ptr, true, eps,
            )?;
            if self.sm_major >= 8 && (hd == 96 || hd == 160) {
                let func = if hd == 96 { self.kernels.attn_enc_96 } else { self.kernels.attn_enc_160 };
                let mut p_attn: [*mut c_void; 4] = [
                    &self.d_qkv.ptr as *const _ as *mut c_void,
                    &self.d_ah.ptr as *const _ as *mut c_void,
                    &self.d_state.ptr as *const _ as *mut c_void,
                    &d_i as *const _ as *mut c_void,
                ];
                self.drv.check(
                    unsafe {
                        (self.drv.cuLaunchKernel)(
                            func,
                            bucket_t3.div_ceil(64) as u32, ec.heads as u32, 1,
                            128, 1, 1,
                            0, self.stream, p_attn.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    },
                    "attn_enc_tc",
                )?;
            } else {
                let mut p_attn: [*mut c_void; 5] = [
                    &self.d_qkv.ptr as *const _ as *mut c_void,
                    &self.d_ah.ptr as *const _ as *mut c_void,
                    &self.d_state.ptr as *const _ as *mut c_void,
                    &d_i as *const _ as *mut c_void,
                    &hd_i as *const _ as *mut c_void,
                ];
                self.drv.check(
                    unsafe {
                        (self.drv.cuLaunchKernel)(
                            self.kernels.attn_enc,
                            bucket_t3.div_ceil(4) as u32, ec.heads as u32, 1,
                            128, 1, 1,
                            attn_smem, self.stream, p_attn.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    },
                    "attn_enc",
                )?;
            }
            self.launch_gemm(self.d_ah.ptr, &format!("{o}attn.o.w"), Some(&format!("{o}attn.o.b")), self.d_x.ptr, bucket_t3, 0, 1, d, d, EPI_RESIDUAL, 1.0)?;

            self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_conv"), self.d_xn.ptr, bucket_t3, d, eps)?;
            self.launch_gemm(self.d_xn.ptr, &format!("{o}conv.pw1.w"), Some(&format!("{o}conv.pw1.b")), self.d_g.ptr, bucket_t3, 0, 1, d, d, EPI_GLU, 1.0)?;
            let dw_w = self.d_conv_w.ptr + self.enc_dw_w_offs[i];
            let dw_b = self.w_ptr(&format!("{o}conv.dw.b"))?;
            let mut p_dw: [*mut c_void; 7] = [
                &self.d_g.ptr as *const _ as *mut c_void,
                &dw_w as *const _ as *mut c_void,
                &dw_b as *const _ as *mut c_void,
                &self.d_g2.ptr as *const _ as *mut c_void,
                &self.d_state.ptr as *const _ as *mut c_void,
                &d_i as *const _ as *mut c_void,
                &ks_i as *const _ as *mut c_void,
            ];
            self.drv.check(
                unsafe {
                    (self.drv.cuLaunchKernel)(
                        self.kernels.dwconv_silu,
                        d.div_ceil(256) as u32, bucket_t3.div_ceil(4) as u32, 1,
                        256, 1, 1,
                        0, self.stream, p_dw.as_mut_ptr(), std::ptr::null_mut(),
                    )
                },
                "dwconv_silu",
            )?;
            self.launch_gemm(self.d_g2.ptr, &format!("{o}conv.pw2.w"), Some(&format!("{o}conv.pw2.b")), self.d_x.ptr, bucket_t3, 0, 1, d, d, EPI_RESIDUAL, 1.0)?;

            self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_feed_forward2"), self.d_xn.ptr, bucket_t3, d, eps)?;
            self.launch_gemm(self.d_xn.ptr, &format!("{o}ff2.gu.w"), Some(&format!("{o}ff2.gu.b")), self.d_h.ptr, bucket_t3, 0, 1, f, d, EPI_SWIGLU, 1.0)?;
            self.launch_gemm(self.d_h.ptr, &format!("{o}ff2.down.w"), Some(&format!("{o}ff2.down.b")), self.d_x.ptr, bucket_t3, 0, 1, d, f, EPI_RESIDUAL, 0.5)?;
        }

        self.launch_rmsnorm(self.d_x.ptr, "enc.out_norm", self.d_enc.ptr, bucket_t3, d, eps)?;

        // 4. Merged Cross-attention K/V once per clip (1 GEMM into dead d_sub0 + 1 fused norm/transpose -> head-first layout)
        let ckv_heads = dc.cross_kv_heads();
        let ckv_dim = ckv_heads * dc.head_dim;
        let dec_eps = dc.eps as f32;
        self.launch_gemm_ptr(
            self.d_enc.ptr,
            self.d_cross_kv_w.ptr,
            self.d_weights.ptr,
            0,
            self.d_sub0.ptr,
            bucket_t3,
            0,
            1,
            dc.layers * 2 * ckv_dim,
            d,
            EPI_STORE,
            1.0,
        )?;
        let max_t3_i = self.max_t3 as i32;
        let l_dec_i = dc.layers as i32;
        let ckvh_i = ckv_heads as i32;
        let mut p_ckv: [*mut c_void; 8] = [
            &self.d_sub0.ptr as *const _ as *mut c_void,
            &self.d_cross_kn_w.ptr as *const _ as *mut c_void,
            &self.d_cross_kv.ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &max_t3_i as *const _ as *mut c_void,
            &l_dec_i as *const _ as *mut c_void,
            &ckvh_i as *const _ as *mut c_void,
            &dec_eps as *const _ as *mut c_void,
        ];
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    self.kernels.cross_kv_norm_transpose,
                    bucket_t3 as u32,
                    dc.layers as u32,
                    1,
                    (32 * ckv_heads) as u32,
                    1,
                    1,
                    0,
                    self.stream,
                    p_ckv.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cross_kv_norm_transpose",
        )?;
        Ok(())
    }

    fn encode_prompt_embed(&self, rows: usize) -> Result<()> {
        let dd = self.model.config.decoder.dim;
        let m_i = rows as i32;
        let dd_i = dd as i32;
        let total = rows * dd;
        let mut params: [*mut c_void; 6] = [
            &self.dec_embed_ptr as *const _ as *mut c_void,
            &self.d_tokens.ptr as *const _ as *mut c_void,
            &self.d_xd.ptr as *const _ as *mut c_void,
            &self.d_state.ptr as *const _ as *mut c_void,
            &m_i as *const _ as *mut c_void,
            &dd_i as *const _ as *mut c_void,
        ];
        self.drv.check(
            unsafe {
                (self.drv.cuLaunchKernel)(
                    self.kernels.dec_embed,
                    total.div_ceil(256) as u32, 1, 1,
                    256, 1, 1,
                    0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                )
            },
            "dec_embed",
        )
    }

    fn encode_decoder_steps(&self, count: usize, first_rows: usize, cond_handle: Option<CUgraphConditionalHandle>) -> Result<()> {
        let dc = &self.model.config.decoder;
        let dd = dc.dim;
        let heads = dc.heads;
        let kv_heads = dc.kv_heads;
        let ckv_heads = dc.cross_kv_heads();
        let qkv_n = (heads + 2 * kv_heads) * dc.head_dim;
        let eps = dc.eps as f32;
        let heads_i = heads as i32;
        let kvh_i = kv_heads as i32;
        let ckvh_i = ckv_heads as i32;
        let max_t3_i = self.max_t3 as i32;
        let dd_i = dd as i32;

        for step in 0..count {
            let rows = if step == 0 { first_rows } else { 1 };
            let m_i = rows as i32;
            for l in &self.dec_layers {
                self.launch_gemv(l.qkv, self.d_xd.ptr, self.d_dqkv.ptr, qkv_n, dd, rows, l.input_norm)?;
                if rows == 1 {
                    let mut p: [*mut c_void; 11] = [
                        &self.d_dqkv.ptr as *const _ as *mut c_void,
                        &l.q_norm as *const _ as *mut c_void,
                        &l.k_norm as *const _ as *mut c_void,
                        &self.d_dec_cossin.ptr as *const _ as *mut c_void,
                        &l.cache_k as *const _ as *mut c_void,
                        &l.cache_v as *const _ as *mut c_void,
                        &self.d_state.ptr as *const _ as *mut c_void,
                        &eps as *const _ as *mut c_void,
                        &self.d_dah.ptr as *const _ as *mut c_void,
                        &heads_i as *const _ as *mut c_void,
                        &kvh_i as *const _ as *mut c_void,
                    ];
                    self.drv.check(
                        unsafe {
                            (self.drv.cuLaunchKernel)(
                                self.kernels.dec_self_attn_one,
                                heads as u32, 1, 1,
                                DA_THREADS, 1, 1,
                                0, self.stream, p.as_mut_ptr(), std::ptr::null_mut(),
                            )
                        },
                        "dec_self_attn_one",
                    )?;
                } else {
                    let mut p_prep: [*mut c_void; 11] = [
                        &self.d_dqkv.ptr as *const _ as *mut c_void,
                        &l.q_norm as *const _ as *mut c_void,
                        &l.k_norm as *const _ as *mut c_void,
                        &self.d_dec_cossin.ptr as *const _ as *mut c_void,
                        &l.cache_k as *const _ as *mut c_void,
                        &l.cache_v as *const _ as *mut c_void,
                        &self.d_state.ptr as *const _ as *mut c_void,
                        &eps as *const _ as *mut c_void,
                        &m_i as *const _ as *mut c_void,
                        &heads_i as *const _ as *mut c_void,
                        &kvh_i as *const _ as *mut c_void,
                    ];
                    self.drv.check(
                        unsafe {
                            (self.drv.cuLaunchKernel)(
                                self.kernels.dec_prep,
                                (heads + kv_heads) as u32, rows as u32, 1,
                                32, 1, 1,
                                0, self.stream, p_prep.as_mut_ptr(), std::ptr::null_mut(),
                            )
                        },
                        "dec_prep",
                    )?;
                    let mut p_sa: [*mut c_void; 8] = [
                        &self.d_dqkv.ptr as *const _ as *mut c_void,
                        &l.cache_k as *const _ as *mut c_void,
                        &l.cache_v as *const _ as *mut c_void,
                        &self.d_dah.ptr as *const _ as *mut c_void,
                        &self.d_state.ptr as *const _ as *mut c_void,
                        &m_i as *const _ as *mut c_void,
                        &heads_i as *const _ as *mut c_void,
                        &kvh_i as *const _ as *mut c_void,
                    ];
                    self.drv.check(
                        unsafe {
                            (self.drv.cuLaunchKernel)(
                                self.kernels.dec_self_attn,
                                heads as u32, rows as u32, 1,
                                DA_THREADS_SELF_PROMPT, 1, 1,
                                0, self.stream, p_sa.as_mut_ptr(), std::ptr::null_mut(),
                            )
                        },
                        "dec_self_attn",
                    )?;
                }

                self.launch_gemv(l.self_o, self.d_dah.ptr, self.d_xd.ptr, dd, dd, rows, 0)?;
                self.launch_gemv(l.cross_q, self.d_xd.ptr, self.d_dq.ptr, dd, dd, rows, l.cross_norm)?;

                let mut p_ca: [*mut c_void; 9] = [
                    &self.d_dq.ptr as *const _ as *mut c_void,
                    &l.cross_q_norm as *const _ as *mut c_void,
                    &l.cross_kv as *const _ as *mut c_void,
                    &self.d_dah.ptr as *const _ as *mut c_void,
                    &self.d_state.ptr as *const _ as *mut c_void,
                    &eps as *const _ as *mut c_void,
                    &heads_i as *const _ as *mut c_void,
                    &ckvh_i as *const _ as *mut c_void,
                    &max_t3_i as *const _ as *mut c_void,
                ];
                self.drv.check(
                    unsafe {
                        (self.drv.cuLaunchKernel)(
                            self.kernels.dec_cross_attn,
                            heads as u32, rows as u32, 1,
                            DA_THREADS, 1, 1,
                            0, self.stream, p_ca.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    },
                    "dec_cross_attn",
                )?;

                self.launch_gemv(l.cross_o, self.d_dah.ptr, self.d_xd.ptr, dd, dd, rows, 0)?;
                self.launch_gemv(l.gate_up, self.d_xd.ptr, self.d_dh.ptr, dc.ffn, dd, rows, l.mlp_norm)?;
                self.launch_gemv(l.down, self.d_dh.ptr, self.d_xd.ptr, dd, dc.ffn, rows, 0)?;
            }

            let x_last_ptr = self.d_xd.ptr + ((rows - 1) * dd * 4) as u64;
            let num_pairs = self.launch_gemv(self.dec_head, x_last_ptr, self.d_logits.ptr, dc.vocab, dd, 1, self.dec_final_norm_ptr)? as i32;

            if let (Some(handle), Some(cond_fn)) = (cond_handle, self.kernels.dec_next_cond) {
                let mut p_next: [*mut c_void; 8] = [
                    &self.d_logits.ptr as *const _ as *mut c_void,
                    &self.d_tokens.ptr as *const _ as *mut c_void,
                    &self.d_state.ptr as *const _ as *mut c_void,
                    &handle as *const _ as *mut c_void,
                    &num_pairs as *const _ as *mut c_void,
                    &dd_i as *const _ as *mut c_void,
                    &self.dec_embed_ptr as *const _ as *mut c_void,
                    &self.d_xd.ptr as *const _ as *mut c_void,
                ];
                self.drv.check(
                    unsafe {
                        (self.drv.cuLaunchKernel)(
                            cond_fn,
                            1, 1, 1,
                            256, 1, 1,
                            0, self.stream, p_next.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    },
                    "dec_next_cond",
                )?;
            } else {
                let mut p_next: [*mut c_void; 8] = [
                    &self.d_logits.ptr as *const _ as *mut c_void,
                    &self.d_tokens.ptr as *const _ as *mut c_void,
                    &self.d_state.ptr as *const _ as *mut c_void,
                    &self.h_done.dev as *const _ as *mut c_void,
                    &num_pairs as *const _ as *mut c_void,
                    &dd_i as *const _ as *mut c_void,
                    &self.dec_embed_ptr as *const _ as *mut c_void,
                    &self.d_xd.ptr as *const _ as *mut c_void,
                ];
                self.drv.check(
                    unsafe {
                        (self.drv.cuLaunchKernel)(
                            self.kernels.dec_next,
                            1, 1, 1,
                            256, 1, 1,
                            0, self.stream, p_next.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    },
                    "dec_next",
                )?;
            }
        }
        Ok(())
    }

    fn capture_raw_graph<F: FnOnce() -> Result<()>>(&self, f: F) -> Result<CUgraph> {
        self.drv.check(
            unsafe { (self.drv.cuStreamBeginCapture_v2)(self.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture",
        )?;
        let cap_res = f();
        let mut graph: CUgraph = std::ptr::null_mut();
        let end_rc = unsafe { (self.drv.cuStreamEndCapture)(self.stream, &mut graph) };
        cap_res?;
        self.drv.check(end_rc, "cuStreamEndCapture")?;
        Ok(graph)
    }

    fn capture_graph<F: FnOnce() -> Result<()>>(&self, f: F) -> Result<CUgraphExec> {
        let graph = self.capture_raw_graph(f)?;
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let inst_rc = unsafe { (self.drv.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        unsafe { (self.drv.cuGraphDestroy)(graph) };
        self.drv.check(inst_rc, "cuGraphInstantiateWithFlags")?;
        Ok(exec)
    }

    /// Captures the ENTIRE autoregressive decode (prompt prefill -> GPU-side WHILE conditional loop until EOS/maxLen)
    /// into ONE executable CUDA Graph: zero wasted idle steps, zero CPU polling between tokens!
    fn capture_dec_loop_graph(&self, prompt_len: usize) -> Result<CUgraphExec> {
        let cu_graph_create = self.drv.cuGraphCreate.ok_or_else(|| Error::BackendUnavailable("no cuGraphCreate".into()))?;
        let cu_cond_create = self.drv.cuGraphConditionalHandleCreate.ok_or_else(|| Error::BackendUnavailable("no cuGraphConditionalHandleCreate".into()))?;
        let cu_add_node = self.drv.cuGraphAddNode.ok_or_else(|| Error::BackendUnavailable("no cuGraphAddNode".into()))?;
        let cu_add_child = self.drv.cuGraphAddChildGraphNode.ok_or_else(|| Error::BackendUnavailable("no cuGraphAddChildGraphNode".into()))?;
        let cu_cap_to = self.drv.cuStreamBeginCaptureToGraph.ok_or_else(|| Error::BackendUnavailable("no cuStreamBeginCaptureToGraph".into()))?;

        let mut outer: CUgraph = std::ptr::null_mut();
        self.drv.check(unsafe { cu_graph_create(&mut outer, 0) }, "cuGraphCreate")?;

        let mut handle: CUgraphConditionalHandle = 0;
        let rc = unsafe { cu_cond_create(&mut handle, outer, self.ctx, 1, CU_GRAPH_COND_ASSIGN_DEFAULT) };
        if rc != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            self.drv.check(rc, "cuGraphConditionalHandleCreate")?;
        }

        // Node 1: prompt embed + prompt decode step (clears handle if token 0 is already EOS)
        let prompt_g = match self.capture_raw_graph(|| {
            self.encode_prompt_embed(prompt_len)?;
            self.encode_decoder_steps(1, prompt_len, Some(handle))
        }) {
            Ok(g) => g,
            Err(e) => {
                unsafe { (self.drv.cuGraphDestroy)(outer) };
                return Err(e);
            }
        };
        let mut prompt_node: CUgraphNode = std::ptr::null_mut();
        let rc_child = unsafe { cu_add_child(&mut prompt_node, outer, std::ptr::null(), 0, prompt_g) };
        unsafe { (self.drv.cuGraphDestroy)(prompt_g) };
        if rc_child != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            self.drv.check(rc_child, "cuGraphAddChildGraphNode")?;
        }

        // Node 2: WHILE conditional node depending on prompt_node
        let mut node_params = CUgraphNodeParamsConditional {
            node_type: CU_GRAPH_NODE_TYPE_CONDITIONAL,
            reserved0: [0; 3],
            conditional: CUDA_CONDITIONAL_NODE_PARAMS {
                handle,
                node_type: CU_GRAPH_COND_TYPE_WHILE,
                size: 1,
                ph_graph_out: std::ptr::null_mut(),
                ctx: self.ctx,
            },
            pad: [0; 232 - std::mem::size_of::<CUDA_CONDITIONAL_NODE_PARAMS>()],
            reserved2: 0,
        };
        let mut cond_node: CUgraphNode = std::ptr::null_mut();
        let deps = [prompt_node];
        let rc_cond = unsafe { cu_add_node(&mut cond_node, outer, deps.as_ptr(), deps.len(), &mut node_params) };
        if rc_cond != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            self.drv.check(rc_cond, "cuGraphAddNode(WHILE)")?;
        }
        let body_graph = unsafe { *node_params.conditional.ph_graph_out };

        // Capture 1 single-token decode step directly into body_graph
        let rc_begin = unsafe {
            cu_cap_to(self.stream, body_graph, std::ptr::null(), std::ptr::null(), 0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        };
        if rc_begin != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            self.drv.check(rc_begin, "cuStreamBeginCaptureToGraph")?;
        }
        let body_res = self.encode_decoder_steps(1, 1, Some(handle));
        let mut out_body: CUgraph = std::ptr::null_mut();
        let rc_end = unsafe { (self.drv.cuStreamEndCapture)(self.stream, &mut out_body) };
        if body_res.is_err() || rc_end != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            body_res?;
            self.drv.check(rc_end, "cuStreamEndCapture(WHILE body)")?;
        }

        let mut exec: CUgraphExec = std::ptr::null_mut();
        let inst_rc = unsafe { (self.drv.cuGraphInstantiateWithFlags)(&mut exec, outer, 0) };
        unsafe { (self.drv.cuGraphDestroy)(outer) };
        self.drv.check(inst_rc, "cuGraphInstantiateWithFlags(dec_loop)")?;
        Ok(exec)
    }

    /// Standalone WHILE conditional graph (1 single-token step per iteration) for stepbench timing.
    fn capture_while_step_graph(&self) -> Result<CUgraphExec> {
        let cu_graph_create = self.drv.cuGraphCreate.ok_or_else(|| Error::BackendUnavailable("no cuGraphCreate".into()))?;
        let cu_cond_create = self.drv.cuGraphConditionalHandleCreate.ok_or_else(|| Error::BackendUnavailable("no cuGraphConditionalHandleCreate".into()))?;
        let cu_add_node = self.drv.cuGraphAddNode.ok_or_else(|| Error::BackendUnavailable("no cuGraphAddNode".into()))?;
        let cu_cap_to = self.drv.cuStreamBeginCaptureToGraph.ok_or_else(|| Error::BackendUnavailable("no cuStreamBeginCaptureToGraph".into()))?;

        let mut outer: CUgraph = std::ptr::null_mut();
        self.drv.check(unsafe { cu_graph_create(&mut outer, 0) }, "cuGraphCreate")?;
        let mut handle: CUgraphConditionalHandle = 0;
        let rc = unsafe { cu_cond_create(&mut handle, outer, self.ctx, 1, CU_GRAPH_COND_ASSIGN_DEFAULT) };
        if rc != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            self.drv.check(rc, "cuGraphConditionalHandleCreate")?;
        }
        let mut node_params = CUgraphNodeParamsConditional {
            node_type: CU_GRAPH_NODE_TYPE_CONDITIONAL,
            reserved0: [0; 3],
            conditional: CUDA_CONDITIONAL_NODE_PARAMS {
                handle,
                node_type: CU_GRAPH_COND_TYPE_WHILE,
                size: 1,
                ph_graph_out: std::ptr::null_mut(),
                ctx: self.ctx,
            },
            pad: [0; 232 - std::mem::size_of::<CUDA_CONDITIONAL_NODE_PARAMS>()],
            reserved2: 0,
        };
        let mut cond_node: CUgraphNode = std::ptr::null_mut();
        let rc_cond = unsafe { cu_add_node(&mut cond_node, outer, std::ptr::null(), 0, &mut node_params) };
        if rc_cond != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            self.drv.check(rc_cond, "cuGraphAddNode(WHILE)")?;
        }
        let body_graph = unsafe { *node_params.conditional.ph_graph_out };
        let rc_begin = unsafe {
            cu_cap_to(self.stream, body_graph, std::ptr::null(), std::ptr::null(), 0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        };
        if rc_begin != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            self.drv.check(rc_begin, "cuStreamBeginCaptureToGraph")?;
        }
        let body_res = self.encode_decoder_steps(1, 1, Some(handle));
        let mut out_body: CUgraph = std::ptr::null_mut();
        let rc_end = unsafe { (self.drv.cuStreamEndCapture)(self.stream, &mut out_body) };
        if body_res.is_err() || rc_end != CUDA_SUCCESS {
            unsafe { (self.drv.cuGraphDestroy)(outer) };
            body_res?;
            self.drv.check(rc_end, "cuStreamEndCapture(while_step)")?;
        }
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let inst_rc = unsafe { (self.drv.cuGraphInstantiateWithFlags)(&mut exec, outer, 0) };
        unsafe { (self.drv.cuGraphDestroy)(outer) };
        self.drv.check(inst_rc, "cuGraphInstantiateWithFlags(while_step)")?;
        Ok(exec)
    }

    fn capture_encoder_graph(&self, bucket_t3: usize) -> Result<CUgraphExec> {
        self.capture_graph(|| self.encode_encoder_for_bucket(bucket_t3))
    }

    fn capture_prompt_graph(&self, prompt_len: usize) -> Result<CUgraphExec> {
        self.capture_graph(|| {
            self.encode_prompt_embed(prompt_len)?;
            self.encode_decoder_steps(1, prompt_len, None)
        })
    }

    fn capture_decoder_graph(&self, steps: usize, first_rows: usize) -> Result<CUgraphExec> {
        self.capture_graph(|| self.encode_decoder_steps(steps, first_rows, None))
    }

    fn host_done(&self) -> i32 {
        unsafe { std::ptr::read_volatile(self.h_done.host as *const i32) }
    }
}

impl Backend for CudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    fn transcribe_chunk(&mut self, audio: &[f32], prompt: &[i32]) -> Result<ChunkOutput> {
        self.drv.check(unsafe { (self.drv.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")?;
        let t_wall0 = Instant::now();
        let mc = &self.model.config.mel;
        let t_frames = audio.len() / mc.hop;
        if t_frames < 2 {
            return Ok(ChunkOutput {
                token_ids: Vec::new(),
                timing: ChunkTiming::default(),
            });
        }
        if audio.len() > self.max_audio_samples {
            return Err(Error::Audio("audio chunk exceeds max_clip_s buffer".into()));
        }
        if prompt.len() > MAX_ROWS {
            return Err(Error::InvalidModel(format!("prompt length {} exceeds MAX_ROWS ({MAX_ROWS})", prompt.len())));
        }

        let t1 = (t_frames - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;

        unsafe {
            std::ptr::copy_nonoverlapping(audio.as_ptr(), self.h_audio.host as *mut f32, audio.len());
            std::ptr::copy_nonoverlapping(prompt.as_ptr(), self.h_tokens.host as *mut i32, prompt.len());
            std::ptr::write_volatile(self.h_done.host as *mut i32, 0);
            *(self.h_state.host as *mut RunState) = RunState {
                pos: (prompt.len() - 1) as i32,
                done: 0,
                prompt_len: prompt.len() as i32,
                max_len: self.model.config.max_length as i32,
                eos: self.model.config.eos,
                enc_len: t3 as i32,
                n_samples: audio.len() as i32,
                t: t_frames as i32,
                t1: t1 as i32,
                t2: t2 as i32,
                pad0: 0,
                pad1: 0,
            };
        }

        self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_start, self.stream) }, "ev_start")?;
        self.drv.check(
            unsafe { (self.drv.cuMemcpyHtoDAsync_v2)(self.d_audio.ptr, self.h_audio.host, audio.len() * 4, self.stream) },
            "upload audio",
        )?;
        self.drv.check(
            unsafe { (self.drv.cuMemcpyHtoDAsync_v2)(self.d_tokens.ptr, self.h_tokens.host, prompt.len() * 4, self.stream) },
            "upload prompt",
        )?;
        self.drv.check(
            unsafe {
                (self.drv.cuMemcpyHtoDAsync_v2)(
                    self.d_state.ptr,
                    self.h_state.host,
                    std::mem::size_of::<RunState>(),
                    self.stream,
                )
            },
            "upload state",
        )?;

        // Launch the entire encoder (mel + subsampler + 24/48 Conformer layers + crossKV) as ONE CUDA Graph!
        let enc_graph = self
            .enc_buckets
            .iter()
            .find(|b| t3 <= b.max_t3)
            .unwrap_or_else(|| self.enc_buckets.last().unwrap())
            .graph;
        self.drv.check(unsafe { (self.drv.cuGraphLaunch)(enc_graph, self.stream) }, "graph_encoder")?;
        self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_enc, self.stream) }, "ev_enc")?;

        // Launch the ENTIRE decoder (prompt prefill + autoregressive WHILE loop until EOS/maxLen) as ONE CUDA Graph!
        let mut used_cond_loop = false;
        let mut encoded_steps = 0usize;
        if self.kernels.dec_next_cond.is_some() {
            let loop_graph = match self.graph_dec_loop {
                Some((len, g)) if len == prompt.len() => Some(g),
                old => {
                    if let Some((_, g)) = old {
                        unsafe { (self.drv.cuGraphExecDestroy)(g) };
                        self.graph_dec_loop = None;
                    }
                    match self.capture_dec_loop_graph(prompt.len()) {
                        Ok(g) => {
                            self.graph_dec_loop = Some((prompt.len(), g));
                            Some(g)
                        }
                        Err(_) => None,
                    }
                }
            };
            if let Some(g) = loop_graph {
                self.drv.check(unsafe { (self.drv.cuGraphLaunch)(g, self.stream) }, "graph_dec_loop")?;
                used_cond_loop = true;
            }
        }

        if !used_cond_loop {
            // Fallback for older CUDA (< 12.4) drivers without conditional graph nodes
            let prompt_graph = match self.graph_prompt {
                Some((len, g)) if len == prompt.len() => g,
                old => {
                    if let Some((_, g)) = old {
                        unsafe { (self.drv.cuGraphExecDestroy)(g) };
                    }
                    let g = self.capture_prompt_graph(prompt.len())?;
                    self.graph_prompt = Some((prompt.len(), g));
                    g
                }
            };
            self.drv.check(unsafe { (self.drv.cuGraphLaunch)(prompt_graph, self.stream) }, "graph_prompt")?;

            let max_steps = self.model.config.max_length - prompt.len();
            let estimate = (1 + ((audio.len() as f64 / 16000.0) * 3.2) as usize).min(max_steps);
            encoded_steps = 1;

            while encoded_steps + 8 <= estimate && encoded_steps + 8 <= max_steps {
                self.drv.check(unsafe { (self.drv.cuGraphLaunch)(self.graph_steps_8, self.stream) }, "graph_steps_8")?;
                encoded_steps += 8;
            }
            while encoded_steps < estimate && encoded_steps + 4 <= max_steps {
                self.drv.check(unsafe { (self.drv.cuGraphLaunch)(self.graph_steps_4, self.stream) }, "graph_steps_4")?;
                encoded_steps += 4;
            }

            let mut slot = 0usize;
            self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_batch[slot], self.stream) }, "ev_batch")?;
            let mut inflight = 1usize;
            while encoded_steps < max_steps {
                if self.host_done() != 0 {
                    break;
                }
                if encoded_steps + 4 <= max_steps {
                    self.drv.check(unsafe { (self.drv.cuGraphLaunch)(self.graph_steps_4, self.stream) }, "graph_steps_4")?;
                    encoded_steps += 4;
                } else {
                    let rem = max_steps - encoded_steps;
                    self.encode_decoder_steps(rem, 1, None)?;
                    encoded_steps += rem;
                }
                slot ^= 1;
                self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_batch[slot], self.stream) }, "ev_batch")?;
                inflight += 1;
                if inflight >= 2 {
                    let prev = slot ^ 1;
                    self.drv.check(unsafe { (self.drv.cuEventSynchronize)(self.ev_batch[prev]) }, "ev_batch sync")?;
                    inflight -= 1;
                    if self.host_done() != 0 {
                        break;
                    }
                }
            }
        }

        self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_end, self.stream) }, "ev_end")?;
        self.drv.check(
            unsafe {
                (self.drv.cuMemcpyDtoHAsync_v2)(
                    self.h_state.host,
                    self.d_state.ptr,
                    std::mem::size_of::<RunState>(),
                    self.stream,
                )
            },
            "download state",
        )?;
        self.drv.check(unsafe { (self.drv.cuStreamSynchronize)(self.stream) }, "final sync")?;

        let final_state = unsafe { *(self.h_state.host as *const RunState) };
        let count = ((final_state.pos + 2) as usize).min(self.model.config.max_length);
        let gen_len = count.saturating_sub(prompt.len());
        if used_cond_loop {
            encoded_steps = gen_len;
        }
        let mut token_ids = vec![0i32; gen_len];
        if gen_len > 0 {
            self.drv.check(
                unsafe {
                    (self.drv.cuMemcpyDtoH_v2)(
                        token_ids.as_mut_ptr() as *mut c_void,
                        self.d_tokens.ptr + (prompt.len() * 4) as u64,
                        gen_len * 4,
                    )
                },
                "download tokens",
            )?;
        }

        let mut enc_ms = 0.0f32;
        let mut dec_ms = 0.0f32;
        unsafe {
            (self.drv.cuEventElapsedTime)(&mut enc_ms, self.ev_start, self.ev_enc);
            (self.drv.cuEventElapsedTime)(&mut dec_ms, self.ev_enc, self.ev_end);
        }
        let wall_s = t_wall0.elapsed().as_secs_f64();

        Ok(ChunkOutput {
            timing: ChunkTiming {
                mel_s: 0.0,
                encoder_s: (enc_ms as f64) * 1e-3,
                decoder_s: (dec_ms as f64) * 1e-3,
                total_s: wall_s,
                tokens: token_ids.len(),
                steps: encoded_steps,
            },
            token_ids,
        })
    }

    fn step_cost(&mut self, steps: usize, enc_frames: usize, idle: bool) -> Result<f64> {
        self.drv.check(unsafe { (self.drv.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")?;
        if let Some(gw) = self.graph_while_step {
            if !idle {
                let actual_steps = steps.min(self.model.config.max_length.saturating_sub(2)).max(1);
                let st = RunState {
                    pos: 0,
                    done: 0,
                    prompt_len: 1,
                    max_len: (actual_steps + 1) as i32,
                    eos: -1,
                    enc_len: enc_frames as i32,
                    ..Default::default()
                };
                unsafe {
                    *(self.h_state.host as *mut RunState) = st;
                    std::ptr::write_volatile(self.h_done.host as *mut i32, 0);
                }
                self.drv.check(
                    unsafe { (self.drv.cuMemcpyHtoDAsync_v2)(self.d_state.ptr, self.h_state.host, std::mem::size_of::<RunState>(), self.stream) },
                    "upload state",
                )?;
                self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_start, self.stream) }, "ev_start")?;
                self.drv.check(unsafe { (self.drv.cuGraphLaunch)(gw, self.stream) }, "graph_while_step")?;
                self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_end, self.stream) }, "ev_end")?;
                self.drv.check(unsafe { (self.drv.cuStreamSynchronize)(self.stream) }, "step_cost sync")?;
                let mut ms = 0.0f32;
                unsafe { (self.drv.cuEventElapsedTime)(&mut ms, self.ev_start, self.ev_end) };
                return Ok(ms as f64 / actual_steps as f64);
            } else {
                // Conditional WHILE exits immediately on EOS; idle steps never execute.
                return Ok(0.0);
            }
        }
        let st = RunState {
            pos: 0,
            done: if idle { 1 } else { 0 },
            prompt_len: 1,
            max_len: self.model.config.max_length as i32,
            eos: -1,
            enc_len: enc_frames as i32,
            ..Default::default()
        };
        unsafe {
            *(self.h_state.host as *mut RunState) = st;
            std::ptr::write_volatile(self.h_done.host as *mut i32, st.done);
        }
        self.drv.check(
            unsafe { (self.drv.cuMemcpyHtoDAsync_v2)(self.d_state.ptr, self.h_state.host, std::mem::size_of::<RunState>(), self.stream) },
            "upload state",
        )?;
        let n_batches = steps.div_ceil(8);
        let actual_steps = n_batches * 8;
        self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_start, self.stream) }, "ev_start")?;
        for _ in 0..n_batches {
            self.drv.check(unsafe { (self.drv.cuGraphLaunch)(self.graph_steps_8, self.stream) }, "graph_steps_8")?;
        }
        self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_end, self.stream) }, "ev_end")?;
        self.drv.check(unsafe { (self.drv.cuStreamSynchronize)(self.stream) }, "step_cost sync")?;
        let mut ms = 0.0f32;
        unsafe { (self.drv.cuEventElapsedTime)(&mut ms, self.ev_start, self.ev_end) };
        Ok(ms as f64 / actual_steps as f64)
    }

    fn profile_chunk(&mut self, audio: &[f32], prompt: &[i32]) -> Result<Vec<(String, f64, usize)>> {
        self.drv.check(unsafe { (self.drv.cuCtxSetCurrent)(self.ctx) }, "cuCtxSetCurrent")?;
        let mc = &self.model.config.mel;
        let ec = &self.model.config.encoder;
        let dc = &self.model.config.decoder;
        let t_frames = audio.len() / mc.hop;
        let t1 = (t_frames - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let t3 = (t2 - 1) / 2 + 1;

        unsafe {
            std::ptr::copy_nonoverlapping(audio.as_ptr(), self.h_audio.host as *mut f32, audio.len());
            std::ptr::copy_nonoverlapping(prompt.as_ptr(), self.h_tokens.host as *mut i32, prompt.len());
            std::ptr::write_volatile(self.h_done.host as *mut i32, 0);
            *(self.h_state.host as *mut RunState) = RunState {
                pos: (prompt.len() - 1) as i32,
                done: 0,
                prompt_len: prompt.len() as i32,
                max_len: self.model.config.max_length as i32,
                eos: self.model.config.eos,
                enc_len: t3 as i32,
                n_samples: audio.len() as i32,
                t: t_frames as i32,
                t1: t1 as i32,
                t2: t2 as i32,
                pad0: 0,
                pad1: 0,
            };
            self.drv.check((self.drv.cuMemcpyHtoD_v2)(self.d_audio.ptr, self.h_audio.host, audio.len() * 4), "up audio")?;
            self.drv.check((self.drv.cuMemcpyHtoD_v2)(self.d_tokens.ptr, self.h_tokens.host, prompt.len() * 4), "up tok")?;
            self.drv.check((self.drv.cuMemcpyHtoD_v2)(self.d_state.ptr, self.h_state.host, std::mem::size_of::<RunState>()), "up st")?;
        }

        let mut totals: std::collections::HashMap<&'static str, (f64, usize)> = std::collections::HashMap::new();
        let mut timed = |label: &'static str, f: &dyn Fn() -> Result<()>| -> Result<()> {
            self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_start, self.stream) }, "ev0")?;
            f()?;
            self.drv.check(unsafe { (self.drv.cuEventRecord)(self.ev_end, self.stream) }, "ev1")?;
            self.drv.check(unsafe { (self.drv.cuEventSynchronize)(self.ev_end) }, "evsync")?;
            let mut ms = 0.0f32;
            unsafe { (self.drv.cuEventElapsedTime)(&mut ms, self.ev_start, self.ev_end) };
            let e = totals.entry(label).or_insert((0.0, 0));
            e.0 += (ms as f64) * 1000.0;
            e.1 += 1;
            Ok(())
        };

        let d = ec.dim;
        let f = ec.ffn;
        let hd = ec.head_dim();
        let sub_ch = ec.sub_channels;
        let bins = mc.bins;
        let eps = ec.eps as f32;

        timed("mel", &|| {
            let mel_win_ptr = self.w_ptr("mel.window")?;
            let mel_filters_ptr = self.w_ptr("mel.filters")?;
            let preemph = mc.preemphasis as f32;
            let log_guard = mc.log_guard as f32;
            let mut p_mel: [*mut c_void; 9] = [
                &self.d_audio.ptr as *const _ as *mut c_void,
                &mel_win_ptr as *const _ as *mut c_void,
                &self.d_mel_tw.ptr as *const _ as *mut c_void,
                &mel_filters_ptr as *const _ as *mut c_void,
                &self.d_mel_bin_range.ptr as *const _ as *mut c_void,
                &self.d_mel.ptr as *const _ as *mut c_void,
                &self.d_state.ptr as *const _ as *mut c_void,
                &preemph as *const _ as *mut c_void,
                &log_guard as *const _ as *mut c_void,
            ];
            self.drv.check(unsafe { (self.drv.cuLaunchKernel)(self.kernels.mel_frames, t_frames.div_ceil(4) as u32, 1, 1, 128, 1, 1, 0, self.stream, p_mel.as_mut_ptr(), std::ptr::null_mut()) }, "mel")?;
            let norm_eps = mc.norm_eps as f32;
            let mut p_stats: [*mut c_void; 4] = [
                &self.d_mel.ptr as *const _ as *mut c_void,
                &self.d_mel_stats.ptr as *const _ as *mut c_void,
                &self.d_state.ptr as *const _ as *mut c_void,
                &norm_eps as *const _ as *mut c_void,
            ];
            self.drv.check(unsafe { (self.drv.cuLaunchKernel)(self.kernels.mel_stats, bins.div_ceil(32) as u32, 1, 1, 256, 1, 1, 0, self.stream, p_stats.as_mut_ptr(), std::ptr::null_mut()) }, "mel_stats")
        })?;

        timed("subsampler", &|| {
            let w0 = self.d_conv_w.ptr + self.sub_conv0_w_off;
            let b0 = self.w_ptr("sub.conv0.b")?;
            let sc_i = sub_ch as i32;
            let bins_i = bins as i32;
            let mut p_c0: [*mut c_void; 8] = [
                &self.d_mel.ptr as *const _ as *mut c_void, &w0 as *const _ as *mut c_void, &b0 as *const _ as *mut c_void,
                &self.d_sub0.ptr as *const _ as *mut c_void, &self.d_mel_stats.ptr as *const _ as *mut c_void,
                &self.d_state.ptr as *const _ as *mut c_void, &sc_i as *const _ as *mut c_void, &bins_i as *const _ as *mut c_void,
            ];
            self.drv.check(unsafe { (self.drv.cuLaunchKernel)(self.kernels.sub_conv0, 1, (bins / 2).div_ceil(4) as u32, t1 as u32, 256, 1, 1, 0, self.stream, p_c0.as_mut_ptr(), std::ptr::null_mut()) }, "c0")?;
            for &(in_p, out_p, stage, to, fi, w_off, bn) in &[
                (self.d_sub0.ptr, self.d_sub1.ptr, 1i32, t2, bins / 2, self.sub_dw1_w_off, "sub.dw1.b"),
                (self.d_sub1p.ptr, self.d_sub2.ptr, 2i32, t3, bins / 4, self.sub_dw2_w_off, "sub.dw2.b"),
            ] {
                let wp = self.d_conv_w.ptr + w_off;
                let bp = self.w_ptr(bn)?;
                let fi_i = fi as i32;
                let mut p: [*mut c_void; 8] = [
                    &in_p as *const _ as *mut c_void, &wp as *const _ as *mut c_void, &bp as *const _ as *mut c_void,
                    &out_p as *const _ as *mut c_void, &self.d_state.ptr as *const _ as *mut c_void,
                    &stage as *const _ as *mut c_void, &fi_i as *const _ as *mut c_void, &sc_i as *const _ as *mut c_void,
                ];
                self.drv.check(unsafe { (self.drv.cuLaunchKernel)(self.kernels.sub_dw, 1, (fi / 2).div_ceil(4) as u32, to as u32, 256, 1, 1, 0, self.stream, p.as_mut_ptr(), std::ptr::null_mut()) }, "dw")?;
                if stage == 1 {
                    self.launch_gemm(self.d_sub1.ptr, "sub.pw1.w", Some("sub.pw1.b"), self.d_sub1p.ptr, t2 * (bins / 4), 1, (bins / 4) as i32, sub_ch, sub_ch, EPI_SILU, 1.0)?;
                } else {
                    self.launch_gemm(self.d_sub2.ptr, "sub.pw2.w", Some("sub.pw2.b"), self.d_sub2p.ptr, t3 * (bins / 8), 0, (bins / 8) as i32, sub_ch, sub_ch, EPI_SILU, 1.0)?;
                }
            }
            self.launch_gemm(self.d_sub2p.ptr, "sub.out.w", Some("sub.out.b"), self.d_x.ptr, t3, 0, 1, d, ec.sub_freq_out * sub_ch, EPI_FLOAT, 1.0)
        })?;

        let d_i = d as i32;
        let hd_i = hd as i32;
        let ks_i = ec.conv_kernel as i32;
        let attn_smem = (2 * 32 * hd * 2) as u32;
        for i in 0..ec.layers {
            let o = format!("enc.{i}.");
            timed("enc rmsnorm", &|| self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_feed_forward1"), self.d_xn.ptr, t3, d, eps))?;
            timed("enc gemm ff_gu", &|| self.launch_gemm(self.d_xn.ptr, &format!("{o}ff1.gu.w"), Some(&format!("{o}ff1.gu.b")), self.d_h.ptr, t3, 0, 1, f, d, EPI_SWIGLU, 1.0))?;
            timed("enc gemm ff_down", &|| self.launch_gemm(self.d_h.ptr, &format!("{o}ff1.down.w"), Some(&format!("{o}ff1.down.b")), self.d_x.ptr, t3, 0, 1, d, f, EPI_RESIDUAL, 0.5))?;
            timed("enc rmsnorm", &|| self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_self_att"), self.d_xn.ptr, t3, d, eps))?;
            timed("enc gemm qkv", &|| self.launch_gemm(self.d_xn.ptr, &format!("{o}attn.qkv.w"), None, self.d_qkv.ptr, t3, 0, 1, 3 * d, d, EPI_STORE, 1.0))?;
            timed("enc qk_rope", &|| self.launch_norm_rope(self.d_qkv.ptr, hd, t3, 3 * d, ec.heads, ec.heads, 0, d, Some(&format!("{o}attn.qn")), &format!("{o}attn.kn"), self.d_enc_cossin.ptr, true, eps))?;
            timed("enc attn", &|| {
                if self.sm_major >= 8 && (hd == 96 || hd == 160) {
                    let func = if hd == 96 { self.kernels.attn_enc_96 } else { self.kernels.attn_enc_160 };
                    let mut p_attn: [*mut c_void; 4] = [
                        &self.d_qkv.ptr as *const _ as *mut c_void, &self.d_ah.ptr as *const _ as *mut c_void,
                        &self.d_state.ptr as *const _ as *mut c_void, &d_i as *const _ as *mut c_void,
                    ];
                    self.drv.check(unsafe { (self.drv.cuLaunchKernel)(func, t3.div_ceil(64) as u32, ec.heads as u32, 1, 128, 1, 1, 0, self.stream, p_attn.as_mut_ptr(), std::ptr::null_mut()) }, "attn_tc")
                } else {
                    let mut p_attn: [*mut c_void; 5] = [
                        &self.d_qkv.ptr as *const _ as *mut c_void, &self.d_ah.ptr as *const _ as *mut c_void,
                        &self.d_state.ptr as *const _ as *mut c_void, &d_i as *const _ as *mut c_void, &hd_i as *const _ as *mut c_void,
                    ];
                    self.drv.check(unsafe { (self.drv.cuLaunchKernel)(self.kernels.attn_enc, t3.div_ceil(4) as u32, ec.heads as u32, 1, 128, 1, 1, attn_smem, self.stream, p_attn.as_mut_ptr(), std::ptr::null_mut()) }, "attn")
                }
            })?;
            timed("enc gemm attn_o", &|| self.launch_gemm(self.d_ah.ptr, &format!("{o}attn.o.w"), Some(&format!("{o}attn.o.b")), self.d_x.ptr, t3, 0, 1, d, d, EPI_RESIDUAL, 1.0))?;
            timed("enc rmsnorm", &|| self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_conv"), self.d_xn.ptr, t3, d, eps))?;
            timed("enc gemm conv_pw1", &|| self.launch_gemm(self.d_xn.ptr, &format!("{o}conv.pw1.w"), Some(&format!("{o}conv.pw1.b")), self.d_g.ptr, t3, 0, 1, d, d, EPI_GLU, 1.0))?;
            timed("enc dwconv", &|| {
                let dw_w = self.d_conv_w.ptr + self.enc_dw_w_offs[i];
                let dw_b = self.w_ptr(&format!("{o}conv.dw.b"))?;
                let mut p_dw: [*mut c_void; 7] = [
                    &self.d_g.ptr as *const _ as *mut c_void, &dw_w as *const _ as *mut c_void, &dw_b as *const _ as *mut c_void,
                    &self.d_g2.ptr as *const _ as *mut c_void, &self.d_state.ptr as *const _ as *mut c_void, &d_i as *const _ as *mut c_void, &ks_i as *const _ as *mut c_void,
                ];
                self.drv.check(unsafe { (self.drv.cuLaunchKernel)(self.kernels.dwconv_silu, d.div_ceil(256) as u32, t3.div_ceil(4) as u32, 1, 256, 1, 1, 0, self.stream, p_dw.as_mut_ptr(), std::ptr::null_mut()) }, "dwconv")
            })?;
            timed("enc gemm conv_pw2", &|| self.launch_gemm(self.d_g2.ptr, &format!("{o}conv.pw2.w"), Some(&format!("{o}conv.pw2.b")), self.d_x.ptr, t3, 0, 1, d, d, EPI_RESIDUAL, 1.0))?;
            timed("enc rmsnorm", &|| self.launch_rmsnorm(self.d_x.ptr, &format!("{o}norm_feed_forward2"), self.d_xn.ptr, t3, d, eps))?;
            timed("enc gemm ff_gu", &|| self.launch_gemm(self.d_xn.ptr, &format!("{o}ff2.gu.w"), Some(&format!("{o}ff2.gu.b")), self.d_h.ptr, t3, 0, 1, f, d, EPI_SWIGLU, 1.0))?;
            timed("enc gemm ff_down", &|| self.launch_gemm(self.d_h.ptr, &format!("{o}ff2.down.w"), Some(&format!("{o}ff2.down.b")), self.d_x.ptr, t3, 0, 1, d, f, EPI_RESIDUAL, 0.5))?;
        }
        timed("enc rmsnorm", &|| self.launch_rmsnorm(self.d_x.ptr, "enc.out_norm", self.d_enc.ptr, t3, d, eps))?;

        let ckv_heads = dc.cross_kv_heads();
        let ckv_dim = ckv_heads * dc.head_dim;
        let dec_eps = dc.eps as f32;
        timed("cross_kv", &|| {
            self.launch_gemm_ptr(self.d_enc.ptr, self.d_cross_kv_w.ptr, self.d_weights.ptr, 0, self.d_sub0.ptr, t3, 0, 1, dc.layers * 2 * ckv_dim, d, EPI_STORE, 1.0)?;
            let max_t3_i = self.max_t3 as i32;
            let l_dec_i = dc.layers as i32;
            let ckvh_i = ckv_heads as i32;
            let mut p_ckv: [*mut c_void; 8] = [
                &self.d_sub0.ptr as *const _ as *mut c_void,
                &self.d_cross_kn_w.ptr as *const _ as *mut c_void,
                &self.d_cross_kv.ptr as *const _ as *mut c_void,
                &self.d_state.ptr as *const _ as *mut c_void,
                &max_t3_i as *const _ as *mut c_void,
                &l_dec_i as *const _ as *mut c_void,
                &ckvh_i as *const _ as *mut c_void,
                &dec_eps as *const _ as *mut c_void,
            ];
            self.drv.check(
                unsafe {
                    (self.drv.cuLaunchKernel)(
                        self.kernels.cross_kv_norm_transpose,
                        t3 as u32, dc.layers as u32, 1,
                        (32 * ckv_heads) as u32, 1, 1,
                        0, self.stream, p_ckv.as_mut_ptr(), std::ptr::null_mut(),
                    )
                },
                "cross_kv_norm_transpose",
            )
        })?;

        Ok(totals.into_iter().map(|(k, (us, n))| (k.to_string(), us, n)).collect())
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.drv.cuCtxSetCurrent)(self.ctx);
            for b in &self.enc_buckets {
                (self.drv.cuGraphExecDestroy)(b.graph);
            }
            if let Some((_, g)) = self.graph_dec_loop {
                (self.drv.cuGraphExecDestroy)(g);
            }
            if let Some(g) = self.graph_while_step {
                (self.drv.cuGraphExecDestroy)(g);
            }
            if let Some((_, g)) = self.graph_prompt {
                (self.drv.cuGraphExecDestroy)(g);
            }
            if !self.graph_steps_4.is_null() {
                (self.drv.cuGraphExecDestroy)(self.graph_steps_4);
            }
            if !self.graph_steps_8.is_null() {
                (self.drv.cuGraphExecDestroy)(self.graph_steps_8);
            }
            (self.drv.cuEventDestroy_v2)(self.ev_start);
            (self.drv.cuEventDestroy_v2)(self.ev_enc);
            (self.drv.cuEventDestroy_v2)(self.ev_end);
            (self.drv.cuEventDestroy_v2)(self.ev_batch[0]);
            (self.drv.cuEventDestroy_v2)(self.ev_batch[1]);
            (self.drv.cuStreamDestroy_v2)(self.stream);

            let bufs = [
                &self.d_weights, &self.d_cross_kv_w, &self.d_cross_kn_w, &self.d_audio, &self.d_mel, &self.d_mel_stats,
                &self.d_mel_tw, &self.d_mel_bin_range, &self.d_conv_w, &self.d_sub0, &self.d_sub1, &self.d_sub1p,
                &self.d_sub2, &self.d_sub2p, &self.d_x, &self.d_xn, &self.d_h, &self.d_qkv, &self.d_ah, &self.d_g,
                &self.d_g2, &self.d_enc, &self.d_enc_cossin, &self.d_dec_cossin, &self.d_cross_kv, &self.d_xd,
                &self.d_dqkv, &self.d_dah, &self.d_dq, &self.d_dh, &self.d_logits, &self.d_cache_k, &self.d_cache_v,
                &self.d_tokens, &self.d_state,
            ];
            for b in bufs {
                (self.drv.cuMemFree_v2)(b.ptr);
            }
            if let Some(p) = &self.d_packed {
                (self.drv.cuMemFree_v2)(p.ptr);
            }
            for h in [&self.h_audio, &self.h_done, &self.h_state, &self.h_tokens] {
                (self.drv.cuMemFreeHost)(h.host);
            }
            if let Some(cm) = self.cond_module {
                (self.drv.cuModuleUnload)(cm);
            }
            (self.drv.cuModuleUnload)(self.module);
            (self.drv.cuDevicePrimaryCtxRelease_v2)(self.device);
        }
    }
}
