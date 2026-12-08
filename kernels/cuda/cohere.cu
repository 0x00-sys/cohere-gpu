// Cohere Transcribe 2.0 (Nano & 2B): hand-written CUDA kernels.
//
// Design:
//   - All dimensions (encoder dim, head_dim, ffn, conv_kernel, subsampler channels, decoder heads/kv_heads/dim/ffn)
//     are parameterized so the exact same PTX runs both 450M Nano and 2B models.
//   - Encoder sequence GEMMs use SM80+ Tensor Cores (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) with BK=64,
//     separate paired/unpaired instantiations to minimize register pressure, and register-level fused epilogues.
//   - Both encoder and decoder read clip dimensions from GPU-resident RunState so pre-captured bucketed encoder
//     CUDA Graphs and multi-step decoder CUDA Graphs run any clip length with minimal host/WDDM launch overhead.

#include <cuda_fp16.h>
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;

#define EPI_STORE    0
#define EPI_SWIGLU   1
#define EPI_GLU      2
#define EPI_SILU     3
#define EPI_RESIDUAL 4
#define EPI_FLOAT    5

struct RunState {
    int pos;
    int done;
    int promptLen;
    int maxLen;
    int eos;
    int encLen;     // T3
    int nSamples;
    int T;
    int T1;
    int T2;
    int pad0;
    int pad1;
};

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// =====================================================================================================================
// 1. Sequence GEMM with Tensor Cores (SM80+ mma.sync.aligned.m16n8k16, BK=64) + fused epilogues
// =====================================================================================================================

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16(void *smem_ptr, const void *gmem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
#endif

__device__ __forceinline__ void store_gemm_single(
    void *out, const float *bias, int M, int N, int m, int n,
    float a, float scale, int epi, int has_bias, int split_k, int k_slice)
{
    if (m >= M || n >= N) return;
    if (has_bias && k_slice == 0) a += bias[n];
    if (epi == EPI_RESIDUAL) {
        if (split_k > 1) {
            atomicAdd(&((float *)out)[(size_t)m * N + n], scale * a);
        } else {
            ((float *)out)[(size_t)m * N + n] += scale * a;
        }
    } else if (epi == EPI_FLOAT) {
        ((float *)out)[(size_t)m * N + n] = a;
    } else {
        float y = (epi == EPI_SILU) ? silu_f(a) : a;
        ((half *)out)[(size_t)m * N + n] = __float2half(y);
    }
}

__device__ __forceinline__ void store_gemm_paired(
    void *out, const float *bias, int M, int N, int m, int n,
    float a, float b, int epi, int has_bias)
{
    if (m >= M || n >= N) return;
    if (has_bias) {
        a += bias[n];
        b += bias[n + N];
    }
    float y = (epi == EPI_SWIGLU) ? (silu_f(a) * b) : (a * sigmoid_f(b));
    ((half *)out)[(size_t)m * N + n] = __float2half(y);
}

// 2-stage cp.async double-buffered Tensor Core GEMM (BK=32) with Split-K support for EPI_RESIDUAL
template <int WARP_M, int WARP_N, int WM, int WN, bool PAIRED>
__device__ void gemm_tc_impl(
    const half *__restrict__ X,
    const half *__restrict__ W,
    const float *__restrict__ bias,
    void *__restrict__ out,
    const RunState *__restrict__ st,
    int m_mode, int m_mult, int N, int K,
    float scale, int epi, int has_bias)
{
    constexpr int BM = WARP_M * WM * 16;
    constexpr int BN = WARP_N * WN * 8;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8; // 40 halves = 80 bytes (16-byte aligned, bank-conflict free)
    constexpr int THREADS = WARP_M * WARP_N * 32;

    const int M = (m_mode == 1) ? (st->T2 * m_mult) : (st->encLen * m_mult);
    const int m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const int n0 = blockIdx.x * BN;
    if (n0 >= N) return;

    const int split_k = gridDim.z;
    const int k_slice = blockIdx.z;
    const int k_tiles_total = (K + BK - 1) / BK;
    const int k_tiles_per = (k_tiles_total + split_k - 1) / split_k;
    const int kt_begin = k_slice * k_tiles_per;
    const int kt_end = min(kt_begin + k_tiles_per, k_tiles_total);
    if (kt_begin >= kt_end) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / WARP_N;
    const int warp_n = warp % WARP_N;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    __shared__ half sA[2][BM * STRIDE];
    __shared__ half sB[2][BN * STRIDE];
    __shared__ half sB2[PAIRED ? 2 : 1][PAIRED ? (BN * STRIDE) : 1];

    float acc[WM][WN][4];
    float acc2[PAIRED ? WM : 1][PAIRED ? WN : 1][4];
    #pragma unroll
    for (int i = 0; i < WM; ++i)
        #pragma unroll
        for (int j = 0; j < WN; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[i][j][c] = 0.0f;
                if constexpr (PAIRED) acc2[i][j][c] = 0.0f;
            }

    const int W_rows = PAIRED ? (2 * N) : N;

    auto issue_load = [&](int stage, int k0) {
        constexpr int VECS = BK / 8; // 4 vecs of 8 halves per row
        // Load sA
        for (int idx = tid; idx < BM * VECS; idx += THREADS) {
            const int r = idx / VECS;
            const int c = (idx % VECS) * 8;
            const int gr = m0 + r;
            half *dst = &sA[stage][r * STRIDE + c];
            #if __CUDA_ARCH__ >= 800
            if (gr < M && k0 + c + 8 <= K) {
                cp_async_16(dst, X + (size_t)gr * K + k0 + c);
            } else {
                *(uint4 *)dst = make_uint4(0, 0, 0, 0);
            }
            #else
            *(uint4 *)dst = (gr < M && k0 + c + 8 <= K) ? *(const uint4 *)(X + (size_t)gr * K + k0 + c) : make_uint4(0, 0, 0, 0);
            #endif
        }
        // Load sB
        for (int idx = tid; idx < BN * VECS; idx += THREADS) {
            const int r = idx / VECS;
            const int c = (idx % VECS) * 8;
            const int gr = n0 + r;
            half *dst = &sB[stage][r * STRIDE + c];
            #if __CUDA_ARCH__ >= 800
            if (gr < W_rows && k0 + c + 8 <= K) {
                cp_async_16(dst, W + (size_t)gr * K + k0 + c);
            } else {
                *(uint4 *)dst = make_uint4(0, 0, 0, 0);
            }
            #else
            *(uint4 *)dst = (gr < W_rows && k0 + c + 8 <= K) ? *(const uint4 *)(W + (size_t)gr * K + k0 + c) : make_uint4(0, 0, 0, 0);
            #endif
        }
        if constexpr (PAIRED) {
            for (int idx = tid; idx < BN * VECS; idx += THREADS) {
                const int r = idx / VECS;
                const int c = (idx % VECS) * 8;
                const int gr = n0 + N + r;
                half *dst = &sB2[stage][r * STRIDE + c];
                #if __CUDA_ARCH__ >= 800
                if (gr < W_rows && k0 + c + 8 <= K) {
                    cp_async_16(dst, W + (size_t)gr * K + k0 + c);
                } else {
                    *(uint4 *)dst = make_uint4(0, 0, 0, 0);
                }
                #else
                *(uint4 *)dst = (gr < W_rows && k0 + c + 8 <= K) ? *(const uint4 *)(W + (size_t)gr * K + k0 + c) : make_uint4(0, 0, 0, 0);
                #endif
            }
        }
        #if __CUDA_ARCH__ >= 800
        cp_async_commit();
        #endif
    };

    auto compute_stage = [&](int stage) {
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            #if __CUDA_ARCH__ >= 800
            uint32_t a_frag[WM][4];
            #pragma unroll
            for (int i = 0; i < WM; ++i) {
                const int rm = (warp_m * WM + i) * 16;
                const half *p0 = &sA[stage][(rm + group_id) * STRIDE + kk + tid_in_grp * 2];
                const half *p1 = &sA[stage][(rm + group_id + 8) * STRIDE + kk + tid_in_grp * 2];
                a_frag[i][0] = *(const uint32_t *)p0;
                a_frag[i][1] = *(const uint32_t *)p1;
                a_frag[i][2] = *(const uint32_t *)(p0 + 8);
                a_frag[i][3] = *(const uint32_t *)(p1 + 8);
            }
            #pragma unroll
            for (int j = 0; j < WN; ++j) {
                const int rn = (warp_n * WN + j) * 8;
                const half *pb = &sB[stage][(rn + group_id) * STRIDE + kk + tid_in_grp * 2];
                const uint32_t b0 = *(const uint32_t *)pb;
                const uint32_t b1 = *(const uint32_t *)(pb + 8);
                #pragma unroll
                for (int i = 0; i < WM; ++i) {
                    mma_m16n8k16_f32_f16(
                        acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                        a_frag[i][0], a_frag[i][1], a_frag[i][2], a_frag[i][3],
                        b0, b1);
                }
                if constexpr (PAIRED) {
                    const half *pb2 = &sB2[stage][(rn + group_id) * STRIDE + kk + tid_in_grp * 2];
                    const uint32_t b20 = *(const uint32_t *)pb2;
                    const uint32_t b21 = *(const uint32_t *)(pb2 + 8);
                    #pragma unroll
                    for (int i = 0; i < WM; ++i) {
                        mma_m16n8k16_f32_f16(
                            acc2[i][j][0], acc2[i][j][1], acc2[i][j][2], acc2[i][j][3],
                            a_frag[i][0], a_frag[i][1], a_frag[i][2], a_frag[i][3],
                            b20, b21);
                    }
                }
            }
            #else
            #pragma unroll
            for (int i = 0; i < WM; ++i) {
                const int r0 = (warp_m * WM + i) * 16 + group_id;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int j = 0; j < WN; ++j) {
                    const int c0 = (warp_n * WN + j) * 8 + tid_in_grp * 2;
                    const int c1 = c0 + 1;
                    float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
                    float t00 = 0, t01 = 0, t10 = 0, t11 = 0;
                    for (int t = 0; t < 16; ++t) {
                        const float a0 = __half2float(sA[stage][r0 * STRIDE + kk + t]);
                        const float a1 = __half2float(sA[stage][r1 * STRIDE + kk + t]);
                        const float b0 = __half2float(sB[stage][c0 * STRIDE + kk + t]);
                        const float b1 = __half2float(sB[stage][c1 * STRIDE + kk + t]);
                        s00 += a0 * b0; s01 += a0 * b1; s10 += a1 * b0; s11 += a1 * b1;
                        if constexpr (PAIRED) {
                            const float u0 = __half2float(sB2[stage][c0 * STRIDE + kk + t]);
                            const float u1 = __half2float(sB2[stage][c1 * STRIDE + kk + t]);
                            t00 += a0 * u0; t01 += a0 * u1; t10 += a1 * u0; t11 += a1 * u1;
                        }
                    }
                    acc[i][j][0] += s00; acc[i][j][1] += s01; acc[i][j][2] += s10; acc[i][j][3] += s11;
                    if constexpr (PAIRED) {
                        acc2[i][j][0] += t00; acc2[i][j][1] += t01; acc2[i][j][2] += t10; acc2[i][j][3] += t11;
                    }
                }
            }
            #endif
        }
    };

    // Prologue: prefetch tile 0
    issue_load(0, kt_begin * BK);

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int cur = (kt - kt_begin) & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < kt_end) {
            issue_load(nxt, (kt + 1) * BK);
            #if __CUDA_ARCH__ >= 800
            cp_async_wait_1();
            #endif
        } else {
            #if __CUDA_ARCH__ >= 800
            cp_async_wait_all();
            #endif
        }
        __syncthreads();
        compute_stage(cur);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < WM; ++i) {
        const int rm = m0 + (warp_m * WM + i) * 16;
        #pragma unroll
        for (int j = 0; j < WN; ++j) {
            const int rn = n0 + (warp_n * WN + j) * 8;
            if constexpr (PAIRED) {
                store_gemm_paired(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2,     acc[i][j][0], acc2[i][j][0], epi, has_bias);
                store_gemm_paired(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2 + 1, acc[i][j][1], acc2[i][j][1], epi, has_bias);
                store_gemm_paired(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2,     acc[i][j][2], acc2[i][j][2], epi, has_bias);
                store_gemm_paired(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2 + 1, acc[i][j][3], acc2[i][j][3], epi, has_bias);
            } else {
                store_gemm_single(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2,     acc[i][j][0], scale, epi, has_bias, split_k, k_slice);
                store_gemm_single(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2 + 1, acc[i][j][1], scale, epi, has_bias, split_k, k_slice);
                store_gemm_single(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2,     acc[i][j][2], scale, epi, has_bias, split_k, k_slice);
                store_gemm_single(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2 + 1, acc[i][j][3], scale, epi, has_bias, split_k, k_slice);
            }
        }
    }
}

extern "C" __global__ void gemm_16x16(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 2, 1, 1, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_16x16_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 2, 1, 1, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_16x32(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 4, 1, 1, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_16x32_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 4, 1, 1, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_32x32(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 2, 1, 2, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_32x32_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 2, 1, 2, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_64x64(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 2, 2, 4, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_64x64_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 2, 2, 4, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}

// =====================================================================================================================
// 2. RMSNorm (fp32 rows -> fp16 rows, reads row count from st->encLen)
// =====================================================================================================================

extern "C" __global__ void rmsnorm_rows(
    const float *__restrict__ x,
    const float *__restrict__ w,
    half *__restrict__ y,
    const RunState *__restrict__ st,
    int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= st->encLen) return;
    __shared__ float part[32];
    const int tid = threadIdx.x;
    const int tpg = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float *xr = x + (size_t)row * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += tpg) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < ((tpg + 31) >> 5)) ? part[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) part[0] = t;
    }
    __syncthreads();
    const float r = rsqrtf(part[0] / (float)D + eps);
    half *yr = y + (size_t)row * D;
    for (int i = tid; i < D; i += tpg) {
        yr[i] = __float2half(xr[i] * r * w[i]);
    }
}

// =====================================================================================================================
// 3. Decoder GEMV: 4-bit (group 32), int8 (per-row), and fp16 — with fused RMSNorm + epilogue + GPU done gating
// =====================================================================================================================

template <int GV_ROWS, int NV>
__device__ __forceinline__ void gemv_store_impl(
    float (&acc)[GV_ROWS][NV], float (&acc2)[GV_ROWS][NV], float (&ss)[NV],
    void *out, int N, int K, int M, float scale, float eps, int epi, int use_norm, int row0, int lane)
{
    const bool paired = (epi == EPI_SWIGLU);
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        if (v >= M) break;
        const float inv = use_norm ? rsqrtf(warp_sum(ss[v]) / (float)K + eps) : 1.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) {
            const float a = warp_sum(acc[r][v]) * inv;
            const float b = paired ? (warp_sum(acc2[r][v]) * inv) : 0.0f;
            if (lane != 0) continue;
            const int n = row0 + r;
            if (n >= N) continue;
            const size_t o = (size_t)v * N + n;
            if (epi == EPI_SWIGLU)        ((half *)out)[o] = __float2half(silu_f(a) * b);
            else if (epi == EPI_RESIDUAL) ((float *)out)[o] += scale * a;
            else if (epi == EPI_FLOAT)    ((float *)out)[o] = a;
            else                          ((half *)out)[o] = __float2half(a);
        }
    }
}

template <int GV_ROWS, int NV>
__device__ void gemv_q4_impl(
    const uint4 *__restrict__ W,
    const void *__restrict__ xin,
    const half2 *__restrict__ sm,
    void *__restrict__ out,
    const RunState *__restrict__ st,
    const float *__restrict__ normW,
    int N, int K, int M_in, float scale, float eps, int epi, int use_norm, int gated)
{
    if (gated && st->done) return;
    const bool paired = (epi == EPI_SWIGLU);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * GV_ROWS;
    if (row0 >= N) return;

    const int G = K >> 5;
    const int M = (NV == 1) ? 1 : M_in;

    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }

    for (int g = lane; g < G; g += 32) {
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            float4 xv[8];
            if (use_norm) {
                const float4 *xf = (const float4 *)((const float *)xin + (size_t)v * K + g * 32);
                const float4 *nw = (const float4 *)(normW + g * 32);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 a = xf[i];
                    ss[v] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                    float4 n = nw[i];
                    xv[i] = make_float4(a.x * n.x, a.y * n.y, a.z * n.z, a.w * n.w);
                }
            } else {
                const half2 *xh = (const half2 *)((const half *)xin + (size_t)v * K + g * 32);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 lo = __half22float2(xh[i * 2]);
                    float2 hi = __half22float2(xh[i * 2 + 1]);
                    xv[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            float4 xs4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xs4.x += xv[i].x; xs4.y += xv[i].y; xs4.z += xv[i].z; xs4.w += xv[i].w;
            }
            const float xsum = xs4.x + xs4.y + xs4.z + xs4.w;

            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= N) break;
                for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                    const size_t row = (size_t)(row0 + r + half_ * N);
                    const uint4 w = W[row * G + g];
                    const float2 m = __half22float2(sm[row * G + g]);
                    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                    float d = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint32_t u = ww[k];
                        d = fmaf((float)(u & 15u), xv[k].x, d);
                        d = fmaf((float)((u >> 8) & 15u), xv[k].y, d);
                        d = fmaf((float)((u >> 16) & 15u), xv[k].z, d);
                        d = fmaf((float)((u >> 24) & 15u), xv[k].w, d);
                        d = fmaf((float)((u >> 4) & 15u), xv[k + 4].x, d);
                        d = fmaf((float)((u >> 12) & 15u), xv[k + 4].y, d);
                        d = fmaf((float)((u >> 20) & 15u), xv[k + 4].z, d);
                        d = fmaf((float)((u >> 28) & 15u), xv[k + 4].w, d);
                    }
                    const float val = fmaf(m.x, d, m.y * xsum);
                    if (half_ == 0) acc[r][v] += val; else acc2[r][v] += val;
                }
            }
        }
    }
    gemv_store_impl<GV_ROWS, NV>(acc, acc2, ss, out, N, K, M, scale, eps, epi, use_norm, row0, lane);
}

// Specialized 4-bit GEMV with compile-time USE_NORM and EPI to cut register pressure and eliminate branches
template <int GV_ROWS, int NV, bool USE_NORM, int EPI_KIND>
__device__ void gemv_q4_spec_impl(
    const uint4 *__restrict__ W,
    const void *__restrict__ xin,
    const half2 *__restrict__ sm,
    void *__restrict__ out,
    const RunState *__restrict__ st,
    const float *__restrict__ normW,
    int N, int K, int M_in, float eps)
{
    if (st->done) return;
    constexpr bool PAIRED = (EPI_KIND == EPI_SWIGLU);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * GV_ROWS;
    if (row0 >= N) return;

    const int G = K >> 5;
    const int M = (NV == 1) ? 1 : M_in;

    float acc[GV_ROWS][NV];
    float acc2[PAIRED ? GV_ROWS : 1][PAIRED ? NV : 1];
    float ss[USE_NORM ? NV : 1];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        if constexpr (USE_NORM) ss[v] = 0.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) {
            acc[r][v] = 0.0f;
            if constexpr (PAIRED) acc2[r][v] = 0.0f;
        }
    }

    for (int g = lane; g < G; g += 32) {
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            float4 xv[8];
            if constexpr (USE_NORM) {
                const float4 *xf = (const float4 *)((const float *)xin + (size_t)v * K + g * 32);
                const float4 *nw = (const float4 *)(normW + g * 32);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 a = xf[i];
                    ss[v] = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss[v]))));
                    float4 n = nw[i];
                    xv[i] = make_float4(a.x * n.x, a.y * n.y, a.z * n.z, a.w * n.w);
                }
            } else {
                const half2 *xh = (const half2 *)((const half *)xin + (size_t)v * K + g * 32);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 lo = __half22float2(xh[i * 2]);
                    float2 hi = __half22float2(xh[i * 2 + 1]);
                    xv[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            float4 xs4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xs4.x += xv[i].x; xs4.y += xv[i].y; xs4.z += xv[i].z; xs4.w += xv[i].w;
            }
            const float xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);

            auto dot_row = [&](size_t row) -> float {
                const uint4 w = __ldg(&W[row * G + g]);
                const float2 m = __half22float2(__ldg(&sm[row * G + g]));
                const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                float d = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t u = ww[k];
                    d = fmaf((float)(u & 15u), xv[k].x, d);
                    d = fmaf((float)((u >> 8) & 15u), xv[k].y, d);
                    d = fmaf((float)((u >> 16) & 15u), xv[k].z, d);
                    d = fmaf((float)((u >> 24) & 15u), xv[k].w, d);
                    d = fmaf((float)((u >> 4) & 15u), xv[k + 4].x, d);
                    d = fmaf((float)((u >> 12) & 15u), xv[k + 4].y, d);
                    d = fmaf((float)((u >> 20) & 15u), xv[k + 4].z, d);
                    d = fmaf((float)((u >> 28) & 15u), xv[k + 4].w, d);
                }
                return fmaf(m.x, d, m.y * xsum);
            };

            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= N) break;
                acc[r][v] += dot_row((size_t)(row0 + r));
                if constexpr (PAIRED) {
                    acc2[r][v] += dot_row((size_t)(row0 + r + N));
                }
            }
        }
    }

    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        if (v >= M) break;
        const float inv = USE_NORM ? rsqrtf(warp_sum(ss[v]) / (float)K + eps) : 1.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) {
            const float a = warp_sum(acc[r][v]) * inv;
            float b = 0.0f;
            if constexpr (PAIRED) b = warp_sum(acc2[r][v]) * inv;
            if (lane != 0) continue;
            const int n = row0 + r;
            if (n >= N) continue;
            const size_t o = (size_t)v * N + n;
            if constexpr (EPI_KIND == EPI_SWIGLU)        ((half *)out)[o] = __float2half(silu_f(a) * b);
            else if constexpr (EPI_KIND == EPI_RESIDUAL) ((float *)out)[o] += a;
            else if constexpr (EPI_KIND == EPI_FLOAT)    ((float *)out)[o] = a;
            else                                         ((half *)out)[o] = __float2half(a);
        }
    }
}

extern "C" __global__ void gemv_q4_store_norm_r1(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float eps) {
    gemv_q4_spec_impl<1, 1, true, EPI_STORE>(W, xin, sm, out, st, normW, N, K, M, eps);
}
extern "C" __global__ void gemv_q4_res_r1(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float eps) {
    gemv_q4_spec_impl<1, 1, false, EPI_RESIDUAL>(W, xin, sm, out, st, normW, N, K, M, eps);
}
extern "C" __global__ void gemv_q4_swiglu_norm_r1(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float eps) {
    gemv_q4_spec_impl<1, 1, true, EPI_SWIGLU>(W, xin, sm, out, st, normW, N, K, M, eps);
}
extern "C" __global__ void gemv_q4_swiglu_norm_r2(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float eps) {
    gemv_q4_spec_impl<2, 1, true, EPI_SWIGLU>(W, xin, sm, out, st, normW, N, K, M, eps);
}
extern "C" __global__ void gemv_q4_float_norm_r2(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float eps) {
    gemv_q4_spec_impl<2, 1, true, EPI_FLOAT>(W, xin, sm, out, st, normW, N, K, M, eps);
}
extern "C" __global__ void gemv_q4_float_norm_r4(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float eps) {
    gemv_q4_spec_impl<4, 1, true, EPI_FLOAT>(W, xin, sm, out, st, normW, N, K, M, eps);
}
extern "C" __global__ void gemv_q4_r1_rows(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_q4_impl<1, 8>(W, xin, sm, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}

template <int GV_ROWS, int NV>
__device__ void gemv_q8_impl(
    const int8_t *__restrict__ W,
    const void *__restrict__ xin,
    const float *__restrict__ rowScale,
    void *__restrict__ out,
    const RunState *__restrict__ st,
    const float *__restrict__ normW,
    int N, int K, int M_in, float scale, float eps, int epi, int use_norm, int gated)
{
    if (gated && st->done) return;
    const bool paired = (epi == EPI_SWIGLU);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * GV_ROWS;
    if (row0 >= N) return;
    const int M = (NV == 1) ? 1 : M_in;

    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }

    for (int k = lane * 16; k < K; k += 512) {
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            float4 xv[4];
            if (use_norm) {
                const float4 *xf = (const float4 *)((const float *)xin + (size_t)v * K + k);
                const float4 *nw = (const float4 *)(normW + k);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4 a = xf[i];
                    ss[v] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                    float4 n = nw[i];
                    xv[i] = make_float4(a.x * n.x, a.y * n.y, a.z * n.z, a.w * n.w);
                }
            } else {
                const half2 *xh = (const half2 *)((const half *)xin + (size_t)v * K + k);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 lo = __half22float2(xh[i * 2]);
                    float2 hi = __half22float2(xh[i * 2 + 1]);
                    xv[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= N) break;
                for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                    const size_t row = (size_t)(row0 + r + half_ * N);
                    const uint4 w = *(const uint4 *)(W + row * K + k);
                    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int32_t packed = (int32_t)ww[i];
                        d = fmaf((float)(int8_t)(packed), xv[i].x, d);
                        d = fmaf((float)(int8_t)(packed >> 8), xv[i].y, d);
                        d = fmaf((float)(int8_t)(packed >> 16), xv[i].z, d);
                        d = fmaf((float)(int8_t)(packed >> 24), xv[i].w, d);
                    }
                    d *= rowScale[row];
                    if (half_ == 0) acc[r][v] += d; else acc2[r][v] += d;
                }
            }
        }
    }
    gemv_store_impl<GV_ROWS, NV>(acc, acc2, ss, out, N, K, M, scale, eps, epi, use_norm, row0, lane);
}

extern "C" __global__ void gemv_q8_r1(const int8_t *W, const void *xin, const float *s, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_q8_impl<1, 1>(W, xin, s, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}
extern "C" __global__ void gemv_q8_r2(const int8_t *W, const void *xin, const float *s, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_q8_impl<2, 1>(W, xin, s, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}
extern "C" __global__ void gemv_q8_r4(const int8_t *W, const void *xin, const float *s, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_q8_impl<4, 1>(W, xin, s, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}
extern "C" __global__ void gemv_q8_r1_rows(const int8_t *W, const void *xin, const float *s, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_q8_impl<1, 8>(W, xin, s, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}

template <int GV_ROWS, int NV>
__device__ void gemv_f16_impl(
    const half *__restrict__ W,
    const void *__restrict__ xin,
    void *__restrict__ out,
    const RunState *__restrict__ st,
    const float *__restrict__ normW,
    int N, int K, int M_in, float scale, float eps, int epi, int use_norm, int gated)
{
    if (gated && st->done) return;
    const bool paired = (epi == EPI_SWIGLU);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * GV_ROWS;
    if (row0 >= N) return;
    const int M = (NV == 1) ? 1 : M_in;

    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }

    for (int k = lane * 8; k < K; k += 256) {
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            if (v >= M) break;
            float4 xv[2];
            if (use_norm) {
                const float4 *xf = (const float4 *)((const float *)xin + (size_t)v * K + k);
                const float4 *nw = (const float4 *)(normW + k);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float4 a = xf[i];
                    ss[v] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                    float4 n = nw[i];
                    xv[i] = make_float4(a.x * n.x, a.y * n.y, a.z * n.z, a.w * n.w);
                }
            } else {
                const half2 *xh = (const half2 *)((const half *)xin + (size_t)v * K + k);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float2 lo = __half22float2(xh[i * 2]);
                    float2 hi = __half22float2(xh[i * 2 + 1]);
                    xv[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r >= N) break;
                for (int half_ = 0; half_ < (paired ? 2 : 1); ++half_) {
                    const size_t row = (size_t)(row0 + r + half_ * N);
                    const half2 *wh = (const half2 *)(W + row * K + k);
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float2 lo = __half22float2(wh[i * 2]);
                        float2 hi = __half22float2(wh[i * 2 + 1]);
                        d += lo.x * xv[i].x + lo.y * xv[i].y + hi.x * xv[i].z + hi.y * xv[i].w;
                    }
                    if (half_ == 0) acc[r][v] += d; else acc2[r][v] += d;
                }
            }
        }
    }
    gemv_store_impl<GV_ROWS, NV>(acc, acc2, ss, out, N, K, M, scale, eps, epi, use_norm, row0, lane);
}

extern "C" __global__ void gemv_f16_r2(const half *W, const void *xin, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_f16_impl<2, 1>(W, xin, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}
extern "C" __global__ void gemv_f16_r1_rows(const half *W, const void *xin, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_f16_impl<1, 8>(W, xin, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}

// =====================================================================================================================
// 4. GPU-side quantization at load
// =====================================================================================================================

extern "C" __global__ void quantize_rows_q4(const half *W, uint8_t *Q, half2 *SM, int rows, int K) {
    const int G = K >> 5;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (g >= G || row >= rows) return;

    const half *w = W + (size_t)row * K + g * 32;
    float lo = 65504.0f, hi = -65504.0f;
    for (int j = 0; j < 32; ++j) {
        float v = __half2float(w[j]);
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    half sh = __float2half((hi - lo) / 15.0f);
    half oh = __float2half(lo);
    const float scale = __half2float(sh);
    const float offset = __half2float(oh);
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint8_t *q = Q + ((size_t)row * G + g) * 16;
    for (int j = 0; j < 16; ++j) {
        int a = (int)fminf(fmaxf(rintf((__half2float(w[j]) - offset) * inv), 0.0f), 15.0f);
        int b = (int)fminf(fmaxf(rintf((__half2float(w[j + 16]) - offset) * inv), 0.0f), 15.0f);
        q[j] = (uint8_t)(a | (b << 4));
    }
    SM[(size_t)row * G + g] = __halves2half2(sh, oh);
}

extern "C" __global__ void quantize_rows_q8(const half *W, int8_t *Q, float *S, int K) {
    __shared__ float part[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const half *w = W + (size_t)row * K;
    float mx = 0.0f;
    for (int i = tid; i < K; i += 256) mx = fmaxf(mx, fabsf(__half2float(w[i])));
    mx = warp_max(mx);
    if (lane == 0) part[warp] = mx;
    __syncthreads();
    float M = 0.0f;
    for (int g = 0; g < 8; ++g) M = fmaxf(M, part[g]);
    const float inv = (M > 0.0f) ? (127.0f / M) : 0.0f;
    for (int i = tid; i < K; i += 256) {
        Q[(size_t)row * K + i] = (int8_t)fminf(fmaxf(rintf(__half2float(w[i]) * inv), -127.0f), 127.0f);
    }
    if (tid == 0) S[row] = M / 127.0f;
}

// =====================================================================================================================
// 5. Encoder QK-Norm + RoPE (reads row count from st->encLen)
// =====================================================================================================================

extern "C" __global__ void qk_norm_rope(
    half *buf, const float *qw, const float *kw, const float *cosT, const float *sinT,
    const RunState *st, int hd, int rowStride, int qHeads, int kHeads, int qOff, int kOff, int doRope, float eps)
{
    const int row = blockIdx.x;
    if (row >= st->encLen) return;
    __shared__ float t[256];
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const bool isQ = h < qHeads;
    half *v = buf + (size_t)row * rowStride + (isQ ? qOff + h * hd : kOff + (h - qHeads) * hd);
    const float *w = isQ ? qw : kw;

    float ss = 0.0f;
    for (int d = lane; d < hd; d += 32) {
        float x = __half2float(v[d]);
        ss += x * x;
    }
    const float r = rsqrtf(warp_sum(ss) / (float)hd + eps);
    for (int d = lane; d < hd; d += 32) {
        t[d] = __half2float(v[d]) * r * w[d];
    }
    __syncwarp();
    const int half_d = hd >> 1;
    for (int d = lane; d < hd; d += 32) {
        float val = t[d];
        if (doRope) {
            const int f = (d < half_d) ? d : (d - half_d);
            const float c = cosT[row * half_d + f];
            const float s = sinT[row * half_d + f];
            const float partner = (d < half_d) ? -t[d + half_d] : t[d - half_d];
            val = val * c + partner * s;
        }
        v[d] = __float2half(val);
    }
}

// =====================================================================================================================
// 6. Encoder Bidirectional FlashAttention-2 on Tensor Cores (mma.sync.aligned.m16n8k16)
//    Specialized for HD=96 (Nano) and HD=160 (2B), plus fallback for other HD / pre-SM80.
//    Grid: (ceil(T / 64), heads), Block: 128 threads (4 warps, 16 query rows per warp).
//    Online softmax runs 100% in registers; ZERO local memory stack.
// =====================================================================================================================

#if __CUDA_ARCH__ >= 800
template <int HD>
__device__ void attn_enc_tc_impl(
    const half *__restrict__ qkv,
    half *__restrict__ out,
    const RunState *__restrict__ st,
    int D)
{
    constexpr int BK = 32;
    constexpr int SSTR = HD + 8; // bank-conflict-free & 16-byte aligned
    constexpr int DT = HD / 16;  // 6 for Nano (96), 10 for 2B (160)
    constexpr int ODT = HD / 8;  // 12 for Nano (96), 20 for 2B (160)

    const int T = st->encLen;
    if (blockIdx.x * 64 >= T) return;

    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int q_base = blockIdx.x * 64 + warp * 16;
    const int q_lo = q_base + group_id;
    const int q_hi = q_lo + 8;
    const int ST = 3 * D;

    __shared__ half Ks[BK * SSTR];
    __shared__ half Vs[BK * SSTR];

    const float scale = rsqrtf((float)HD);
    uint32_t q_frag[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        const int c0 = dt * 16 + tid_in_grp * 2;
        if (q_lo < T) {
            const half *p = qkv + (size_t)q_lo * ST + h * HD + c0;
            float2 v0 = __half22float2(*(const half2 *)p);
            float2 v2 = __half22float2(*(const half2 *)(p + 8));
            half2 h0 = __floats2half2_rn(v0.x * scale, v0.y * scale);
            half2 h2 = __floats2half2_rn(v2.x * scale, v2.y * scale);
            q_frag[dt][0] = *(const uint32_t *)&h0;
            q_frag[dt][2] = *(const uint32_t *)&h2;
        } else {
            q_frag[dt][0] = 0;
            q_frag[dt][2] = 0;
        }
        if (q_hi < T) {
            const half *p = qkv + (size_t)q_hi * ST + h * HD + c0;
            float2 v1 = __half22float2(*(const half2 *)p);
            float2 v3 = __half22float2(*(const half2 *)(p + 8));
            half2 h1 = __floats2half2_rn(v1.x * scale, v1.y * scale);
            half2 h3 = __floats2half2_rn(v3.x * scale, v3.y * scale);
            q_frag[dt][1] = *(const uint32_t *)&h1;
            q_frag[dt][3] = *(const uint32_t *)&h3;
        } else {
            q_frag[dt][1] = 0;
            q_frag[dt][3] = 0;
        }
    }

    float o_acc[ODT][4];
    #pragma unroll
    for (int d = 0; d < ODT; ++d) {
        o_acc[d][0] = 0.0f; o_acc[d][1] = 0.0f; o_acc[d][2] = 0.0f; o_acc[d][3] = 0.0f;
    }

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;

    constexpr int VECS = HD / 8;
    for (int k0 = 0; k0 < T; k0 += BK) {
        // Cooperative load of K and V [BK, HD] via 128-bit loads
        for (int idx = tid; idx < BK * VECS; idx += 128) {
            const int r = idx / VECS;
            const int c = (idx % VECS) * 8;
            const int j = k0 + r;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (j < T) {
                kk = *(const uint4 *)(qkv + (size_t)j * ST + D + h * HD + c);
                vv = *(const uint4 *)(qkv + (size_t)j * ST + 2 * D + h * HD + c);
            }
            *(uint4 *)(Ks + r * SSTR + c) = kk;
            *(uint4 *)(Vs + r * SSTR + c) = vv;
        }
        __syncthreads();

        if (q_base < T) {
            // S[16 x 32] = Q * K^T
            float s[4][4];
            #pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                s[jt][0] = 0.0f; s[jt][1] = 0.0f; s[jt][2] = 0.0f; s[jt][3] = 0.0f;
                const int kr = jt * 8 + group_id;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    const half *pb = Ks + kr * SSTR + dt * 16 + tid_in_grp * 2;
                    uint32_t b0 = *(const uint32_t *)pb;
                    uint32_t b1 = *(const uint32_t *)(pb + 8);
                    mma_m16n8k16_f32_f16(
                        s[jt][0], s[jt][1], s[jt][2], s[jt][3],
                        q_frag[dt][0], q_frag[dt][1], q_frag[dt][2], q_frag[dt][3],
                        b0, b1);
                }
                const int col0 = k0 + jt * 8 + tid_in_grp * 2;
                if (col0 >= T) { s[jt][0] = -1e30f; s[jt][2] = -1e30f; }
                if (col0 + 1 >= T) { s[jt][1] = -1e30f; s[jt][3] = -1e30f; }
            }

            // Online softmax 100% in registers (4 lanes share each row)
            float mx_lo = -1e30f, mx_hi = -1e30f;
            #pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                mx_lo = fmaxf(mx_lo, fmaxf(s[jt][0], s[jt][1]));
                mx_hi = fmaxf(mx_hi, fmaxf(s[jt][2], s[jt][3]));
            }
            mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
            mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
            mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
            mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));

            const float mn_lo = fmaxf(m_lo, mx_lo), corr_lo = __expf(m_lo - mn_lo);
            const float mn_hi = fmaxf(m_hi, mx_hi), corr_hi = __expf(m_hi - mn_hi);

            float p[4][4];
            float sum_lo = 0.0f, sum_hi = 0.0f;
            #pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                p[jt][0] = __expf(s[jt][0] - mn_lo);
                p[jt][1] = __expf(s[jt][1] - mn_lo);
                p[jt][2] = __expf(s[jt][2] - mn_hi);
                p[jt][3] = __expf(s[jt][3] - mn_hi);
                sum_lo += p[jt][0] + p[jt][1];
                sum_hi += p[jt][2] + p[jt][3];
            }
            sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
            sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
            sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);
            sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);

            l_lo = l_lo * corr_lo + sum_lo; m_lo = mn_lo;
            l_hi = l_hi * corr_hi + sum_hi; m_hi = mn_hi;

            #pragma unroll
            for (int d = 0; d < ODT; ++d) {
                o_acc[d][0] *= corr_lo; o_acc[d][1] *= corr_lo;
                o_acc[d][2] *= corr_hi; o_acc[d][3] *= corr_hi;
            }

            // Pack P directly into 2 m16k16 A-fragments (matches mma register layout exactly)
            uint32_t pf[2][4];
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                half2 a0 = __floats2half2_rn(p[kp * 2][0],     p[kp * 2][1]);
                half2 a1 = __floats2half2_rn(p[kp * 2][2],     p[kp * 2][3]);
                half2 a2 = __floats2half2_rn(p[kp * 2 + 1][0], p[kp * 2 + 1][1]);
                half2 a3 = __floats2half2_rn(p[kp * 2 + 1][2], p[kp * 2 + 1][3]);
                pf[kp][0] = *(const uint32_t *)&a0;
                pf[kp][1] = *(const uint32_t *)&a1;
                pf[kp][2] = *(const uint32_t *)&a2;
                pf[kp][3] = *(const uint32_t *)&a3;
            }

            // O += P[16 x 32] * V[32 x HD]
            #pragma unroll
            for (int d = 0; d < ODT; ++d) {
                const int col = d * 8 + group_id;
                #pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const int r0 = kp * 16 + tid_in_grp * 2;
                    half2 b0h = __halves2half2(Vs[r0 * SSTR + col], Vs[(r0 + 1) * SSTR + col]);
                    half2 b1h = __halves2half2(Vs[(r0 + 8) * SSTR + col], Vs[(r0 + 9) * SSTR + col]);
                    uint32_t b0 = *(const uint32_t *)&b0h;
                    uint32_t b1 = *(const uint32_t *)&b1h;
                    mma_m16n8k16_f32_f16(
                        o_acc[d][0], o_acc[d][1], o_acc[d][2], o_acc[d][3],
                        pf[kp][0], pf[kp][1], pf[kp][2], pf[kp][3],
                        b0, b1);
                }
            }
        }
        __syncthreads();
    }

    const float inv_lo = 1.0f / l_lo;
    const float inv_hi = 1.0f / l_hi;
    if (q_lo < T) {
        half *op = out + (size_t)q_lo * D + h * HD;
        #pragma unroll
        for (int d = 0; d < ODT; ++d) {
            const int c = d * 8 + tid_in_grp * 2;
            *(half2 *)(op + c) = __floats2half2_rn(o_acc[d][0] * inv_lo, o_acc[d][1] * inv_lo);
        }
    }
    if (q_hi < T) {
        half *op = out + (size_t)q_hi * D + h * HD;
        #pragma unroll
        for (int d = 0; d < ODT; ++d) {
            const int c = d * 8 + tid_in_grp * 2;
            *(half2 *)(op + c) = __floats2half2_rn(o_acc[d][2] * inv_hi, o_acc[d][3] * inv_hi);
        }
    }
}
#endif

extern "C" __global__ void attn_enc_96(const half *qkv, half *out, const RunState *st, int D) {
#if __CUDA_ARCH__ >= 800
    attn_enc_tc_impl<96>(qkv, out, st, D);
#endif
}

extern "C" __global__ void attn_enc_160(const half *qkv, half *out, const RunState *st, int D) {
#if __CUDA_ARCH__ >= 800
    attn_enc_tc_impl<160>(qkv, out, st, D);
#endif
}

// Generic fallback for pre-Ampere GPUs or other head_dim values (scores in shared memory, zero stack frame)
extern "C" __global__ void attn_enc(
    const half *__restrict__ qkv,
    half *__restrict__ out,
    const RunState *__restrict__ st,
    int D, int HD)
{
    constexpr int BK = 32;
    const int T = st->encLen;
    if (blockIdx.x * 4 >= T) return;

    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_row = blockIdx.x * 4 + warp;
    const int ST = 3 * D;

    extern __shared__ half smem[];
    half *Ks = smem;
    half *Vs = smem + BK * HD;
    __shared__ float scores[4][BK];

    float qv0 = 0, qv1 = 0, qv2 = 0, qv3 = 0, qv4 = 0;
    float ov0 = 0, ov1 = 0, ov2 = 0, ov3 = 0, ov4 = 0;
    const float scale = rsqrtf((float)HD);

    if (q_row < T) {
        const half *qp = qkv + (size_t)q_row * ST + h * HD;
        if (lane < HD) qv0 = __half2float(qp[lane]) * scale;
        if (lane + 32 < HD) qv1 = __half2float(qp[lane + 32]) * scale;
        if (lane + 64 < HD) qv2 = __half2float(qp[lane + 64]) * scale;
        if (lane + 96 < HD) qv3 = __half2float(qp[lane + 96]) * scale;
        if (lane + 128 < HD) qv4 = __half2float(qp[lane + 128]) * scale;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int tid = threadIdx.x;
    const int total_el = BK * HD;

    for (int k0 = 0; k0 < T; k0 += BK) {
        for (int idx = tid * 2; idx < total_el; idx += 256) {
            const int r = idx / HD;
            const int c = idx % HD;
            const int j = k0 + r;
            half2 kk = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            half2 vv = kk;
            if (j < T) {
                kk = *(const half2 *)(qkv + (size_t)j * ST + D + h * HD + c);
                vv = *(const half2 *)(qkv + (size_t)j * ST + 2 * D + h * HD + c);
            }
            *(half2 *)(Ks + idx) = kk;
            *(half2 *)(Vs + idx) = vv;
        }
        __syncthreads();

        if (q_row < T) {
            const int valid = min(BK, T - k0);
            float mx = -1e30f;
            for (int r = 0; r < valid; ++r) {
                const half *kr = Ks + r * HD;
                float dot = 0.0f;
                if (lane < HD) dot = fmaf(qv0, __half2float(kr[lane]), dot);
                if (lane + 32 < HD) dot = fmaf(qv1, __half2float(kr[lane + 32]), dot);
                if (lane + 64 < HD) dot = fmaf(qv2, __half2float(kr[lane + 64]), dot);
                if (lane + 96 < HD) dot = fmaf(qv3, __half2float(kr[lane + 96]), dot);
                if (lane + 128 < HD) dot = fmaf(qv4, __half2float(kr[lane + 128]), dot);
                float s = warp_sum(dot);
                if (lane == 0) scores[warp][r] = s;
                mx = fmaxf(mx, s);
            }
            __syncwarp();
            const float mn = fmaxf(m, mx);
            const float corr = __expf(m - mn);
            l *= corr;
            ov0 *= corr; ov1 *= corr; ov2 *= corr; ov3 *= corr; ov4 *= corr;

            for (int r = 0; r < valid; ++r) {
                const float p = __expf(scores[warp][r] - mn);
                l += p;
                const half *vr = Vs + r * HD;
                if (lane < HD) ov0 = fmaf(p, __half2float(vr[lane]), ov0);
                if (lane + 32 < HD) ov1 = fmaf(p, __half2float(vr[lane + 32]), ov1);
                if (lane + 64 < HD) ov2 = fmaf(p, __half2float(vr[lane + 64]), ov2);
                if (lane + 96 < HD) ov3 = fmaf(p, __half2float(vr[lane + 96]), ov3);
                if (lane + 128 < HD) ov4 = fmaf(p, __half2float(vr[lane + 128]), ov4);
            }
            m = mn;
        }
        __syncthreads();
    }

    if (q_row < T) {
        const float inv_l = 1.0f / l;
        half *op = out + (size_t)q_row * D + h * HD;
        if (lane < HD) op[lane] = __float2half(ov0 * inv_l);
        if (lane + 32 < HD) op[lane + 32] = __float2half(ov1 * inv_l);
        if (lane + 64 < HD) op[lane + 64] = __float2half(ov2 * inv_l);
        if (lane + 96 < HD) op[lane + 96] = __float2half(ov3 * inv_l);
        if (lane + 128 < HD) op[lane + 128] = __float2half(ov4 * inv_l);
    }
}

// =====================================================================================================================
// 7. Depthwise 1D Conv + SiLU (reads T from st->encLen)
// =====================================================================================================================

extern "C" __global__ void dwconv_silu(
    const half *__restrict__ g,
    const float *__restrict__ w,
    const float *__restrict__ b,
    half *__restrict__ y,
    const RunState *__restrict__ st,
    int C, int KS)
{
    const int T = st->encLen;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= C || t >= T) return;
    const int pad = KS >> 1;
    float acc = b[c];
    for (int k = 0; k < KS; ++k) {
        const int s = t + k - pad;
        if (s >= 0 && s < T) acc = fmaf(w[c * KS + k], __half2float(g[(size_t)s * C + c]), acc);
    }
    y[(size_t)t * C + c] = __float2half(silu_f(acc));
}

// =====================================================================================================================
// 8. GPU Mel Spectrogram & Subsampler (reads nSamples, T, T1, T2, encLen from RunState)
// =====================================================================================================================

extern "C" __global__ void mel_frames(
    const float *__restrict__ audio,
    const float *__restrict__ C,
    const float *__restrict__ Sn,
    const float *__restrict__ F,
    float *__restrict__ mel,
    const RunState *__restrict__ st,
    float preemph, float log_guard)
{
    constexpr int MF = 8, HOP = 160, WIN = 400, NB = 257, SPAN = HOP * (MF - 1) + WIN;
    const int T = st->T;
    const int f0 = blockIdx.x * MF;
    if (f0 >= T) return;
    const int n_samples = st->nSamples;

    __shared__ float xs[SPAN];
    __shared__ float pw[MF][NB];
    const int tid = threadIdx.x;
    const int s0 = f0 * HOP - 200;

    for (int i = tid; i < SPAN; i += 256) {
        const int t = s0 + i;
        float v = 0.0f;
        if (t == 0) v = audio[0];
        else if (t > 0 && t < n_samples) v = audio[t] - preemph * audio[t - 1];
        xs[i] = v;
    }
    __syncthreads();

    for (int k = tid; k < NB; k += 256) {
        float re[MF], im[MF];
        #pragma unroll
        for (int j = 0; j < MF; ++j) { re[j] = 0.0f; im[j] = 0.0f; }
        for (int i = 0; i < WIN; ++i) {
            const float c = C[i * NB + k], sn = Sn[i * NB + k];
            #pragma unroll
            for (int j = 0; j < MF; ++j) {
                const float x = xs[j * HOP + i];
                re[j] = fmaf(x, c, re[j]);
                im[j] = fmaf(x, sn, im[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < MF; ++j) pw[j][k] = re[j] * re[j] + im[j] * im[j];
    }
    __syncthreads();

    for (int o = tid; o < 128 * MF; o += 256) {
        const int j = o >> 7, b = o & 127, f = f0 + j;
        if (f >= T) continue;
        float m = 0.0f;
        for (int k = 0; k < NB; ++k) m = fmaf(pw[j][k], F[b * NB + k], m);
        mel[(size_t)f * 128 + b] = logf(m + log_guard);
    }
}

extern "C" __global__ void mel_stats(
    const float *__restrict__ mel,
    float2 *__restrict__ stats,
    const RunState *__restrict__ st,
    float eps)
{
    const int T = st->T;
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float s = 0.0f;
    for (int t = tid; t < T; t += 256) s += mel[(size_t)t * 128 + b];
    s = warp_sum(s);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    float total = 0.0f;
    for (int g = 0; g < 8; ++g) total += part[g];
    const float mean = total / (float)T;
    __syncthreads();

    float v = 0.0f;
    for (int t = tid; t < T; t += 256) {
        float d = mel[(size_t)t * 128 + b] - mean;
        v += d * d;
    }
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float var = 0.0f;
        for (int g = 0; g < 8; ++g) var += part[g];
        stats[b] = make_float2(mean, 1.0f / (sqrtf(var / (float)(T - 1)) + eps));
    }
}

extern "C" __global__ void sub_conv0(
    const float *__restrict__ mel,
    const float *__restrict__ w,
    const float *__restrict__ b,
    half *__restrict__ y,
    const float2 *__restrict__ stats,
    const RunState *__restrict__ st,
    int sub_ch, int bins)
{
    const int T = st->T, T1 = st->T1;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int f = blockIdx.y;
    const int t = blockIdx.z;
    const int fo = bins >> 1;
    if (c >= sub_ch || f >= fo || t >= T1) return;
    float acc = b[c];
    for (int dt = 0; dt < 3; ++dt) {
        const int ti = 2 * t + dt - 1;
        if (ti < 0 || ti >= T) continue;
        for (int df = 0; df < 3; ++df) {
            const int fi = 2 * f + df - 1;
            if (fi < 0 || fi >= bins) continue;
            float2 s = stats[fi];
            acc = fmaf(w[c * 9 + dt * 3 + df], (mel[(size_t)ti * bins + fi] - s.x) * s.y, acc);
        }
    }
    y[((size_t)t * fo + f) * sub_ch + c] = __float2half(silu_f(acc));
}

extern "C" __global__ void sub_dw(
    const half *__restrict__ x,
    const float *__restrict__ w,
    const float *__restrict__ b,
    half *__restrict__ y,
    const RunState *__restrict__ st,
    int stage, int Fi, int sub_ch)
{
    const int Ti = (stage == 1) ? st->T1 : st->T2;
    const int To = (stage == 1) ? st->T2 : st->encLen;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int f = blockIdx.y;
    const int t = blockIdx.z;
    const int Fo = Fi >> 1;
    if (c >= sub_ch || f >= Fo || t >= To) return;
    float acc = b[c];
    for (int dt = 0; dt < 3; ++dt) {
        const int ti = 2 * t + dt - 1;
        if (ti < 0 || ti >= Ti) continue;
        for (int df = 0; df < 3; ++df) {
            const int fi = 2 * f + df - 1;
            if (fi < 0 || fi >= Fi) continue;
            acc = fmaf(w[c * 9 + dt * 3 + df], __half2float(x[((size_t)ti * Fi + fi) * sub_ch + c]), acc);
        }
    }
    y[((size_t)t * Fo + f) * sub_ch + c] = __float2half(acc);
}

// =====================================================================================================================
// 9. Decoder per-token kernels (DA_WARPS = 8 -> 256 threads for minimal launch & reduction overhead)
// =====================================================================================================================

extern "C" __global__ void dec_embed(
    const half *__restrict__ E,
    const int *__restrict__ tokens,
    float *__restrict__ x,
    const RunState *__restrict__ st,
    int M, int DD)
{
    if (st->done) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * DD) return;
    const int row = i / DD, d = i % DD;
    const int tok = tokens[st->pos - (M - 1) + row];
    x[i] = __half2float(E[(size_t)tok * DD + d]);
}

__device__ __forceinline__ void norm_rope128(
    const half *v, const float *w, const float *cosT, const float *sinT,
    int pos, float eps, int lane, float *t, float *x)
{
    constexpr int HD = 128, PER = 4, HALF = 64;
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        x[i] = __half2float(v[lane + 32 * i]);
        ss += x[i] * x[i];
    }
    const float r = rsqrtf(warp_sum(ss) / (float)HD + eps);
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = lane + 32 * i;
        x[i] *= r * w[d];
        t[d] = x[i];
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = lane + 32 * i;
        const int f = d & 63;
        const float c = cosT[pos * HALF + f], s = sinT[pos * HALF + f];
        x[i] = x[i] * c + (d < HALF ? -t[d + HALF] : t[d - HALF]) * s;
    }
}

extern "C" __global__ void dec_prep(
    half *qkv, const float *qw, const float *kw, const float *cosT, const float *sinT,
    half *cacheK, half *cacheV, const RunState *st, float eps, int M, int heads, int kv_heads)
{
    if (st->done) return;
    constexpr int HD = 128, PER = 4;
    __shared__ float t[HD];
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int pos = st->pos - (M - 1) + row;
    const int q_dim = heads * HD;
    const int kv_dim = kv_heads * HD;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const bool isQ = h < heads;
    half *base = qkv + (size_t)row * qkv_stride;
    half *v = base + (isQ ? h * HD : q_dim + (h - heads) * HD);
    float x[PER];
    norm_rope128(v, isQ ? qw : kw, cosT, sinT, pos, eps, lane, t, x);
    if (isQ) {
        #pragma unroll
        for (int i = 0; i < PER; ++i) v[lane + 32 * i] = __float2half(x[i]);
    } else {
        const int kvh = h - heads;
        half *ck = cacheK + ((size_t)kvh * st->maxLen + pos) * HD;
        half *cv = cacheV + ((size_t)kvh * st->maxLen + pos) * HD;
        const half *vv = base + q_dim + kv_dim + kvh * HD;
        #pragma unroll
        for (int i = 0; i < PER; ++i) {
            ck[lane + 32 * i] = __float2half(x[i]);
            cv[lane + 32 * i] = vv[lane + 32 * i];
        }
    }
}

constexpr int DA_WARPS = 8; // 256 threads/block: 4x less smem & reduction overhead than 1024

__device__ __forceinline__ float attend_dec(
    const float *q, const half *K, const half *V, int stride, int nkeys,
    int tid, int lane, int warp, float *red,
    const half *k_last = nullptr, const half *v_last = nullptr)
{
    const float4 qv = *(const float4 *)(q + lane * 4);
    float m = -1e30f, l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j0 = warp * 4; j0 < nkeys; j0 += DA_WARPS * 4) {
        float s[4];
        float4 vv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = min(j0 + u, nkeys - 1);
            const half *k_src = (k_last && j == nkeys - 1) ? k_last : (K + (size_t)j * stride);
            const half *v_src = (v_last && j == nkeys - 1) ? v_last : (V + (size_t)j * stride);
            const half2 *kp = (const half2 *)(k_src + lane * 4);
            const half2 *vp = (const half2 *)(v_src + lane * 4);
            float2 k0 = __half22float2(kp[0]), k1 = __half22float2(kp[1]);
            float2 v0 = __half22float2(vp[0]), v1 = __half22float2(vp[1]);
            s[u] = k0.x * qv.x + k0.y * qv.y + k1.x * qv.z + k1.y * qv.w;
            vv[u] = make_float4(v0.x, v0.y, v1.x, v1.y);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float ws = warp_sum(s[u]);
            s[u] = (j0 + u < nkeys) ? ws : -1e30f;
        }
        const float mn = fmaxf(m, fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])));
        const float corr = __expf(m - mn);
        l *= corr;
        o.x *= corr; o.y *= corr; o.z *= corr; o.w *= corr;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float pk = __expf(s[u] - mn);
            l += pk;
            o.x = fmaf(pk, vv[u].x, o.x);
            o.y = fmaf(pk, vv[u].y, o.y);
            o.z = fmaf(pk, vv[u].z, o.z);
            o.w = fmaf(pk, vv[u].w, o.w);
        }
        m = mn;
    }

    float *rm = red + DA_WARPS * 128;
    float *rl = rm + DA_WARPS;
    *(float4 *)(red + warp * 128 + lane * 4) = o;
    if (lane == 0) { rm[warp] = m; rl[warp] = l; }
    __syncthreads();
    if (tid >= 128) return 0.0f;
    float M = -1e30f;
    #pragma unroll
    for (int g = 0; g < DA_WARPS; ++g) M = fmaxf(M, rm[g]);
    float acc = 0.0f, L = 0.0f;
    #pragma unroll
    for (int g = 0; g < DA_WARPS; ++g) {
        const float w = __expf(rm[g] - M);
        acc = fmaf(w, red[g * 128 + tid], acc);
        L = fmaf(w, rl[g], L);
    }
    return acc / L;
}

extern "C" __global__ void dec_self_attn(
    const half *qkv, const half *cacheK, const half *cacheV, half *out,
    const RunState *st, int M, int heads, int kv_heads)
{
    if (st->done) return;
    constexpr int HD = 128;
    __shared__ float q[HD];
    __shared__ float red[DA_WARPS * (HD + 2)];
    const int h = blockIdx.x, row = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = st->pos - (M - 1) + row;
    const int q_dim = heads * HD;
    const int qkv_stride = q_dim + 2 * kv_heads * HD;
    if (tid < HD) q[tid] = __half2float(qkv[(size_t)row * qkv_stride + h * HD + tid]) * rsqrtf((float)HD);
    __syncthreads();
    const int kvh = h / (heads / kv_heads);
    const float o = attend_dec(q, cacheK + (size_t)kvh * st->maxLen * HD, cacheV + (size_t)kvh * st->maxLen * HD, HD, pos + 1, tid, lane, warp, red);
    if (tid < HD) out[(size_t)row * q_dim + h * HD + tid] = __float2half(o);
}

extern "C" __global__ void dec_self_attn_one(
    const half *qkv, const float *qw, const float *kw, const float *cosT, const float *sinT,
    half *cacheK, half *cacheV, const RunState *st, float eps, half *out, int heads, int kv_heads)
{
    if (st->done) return;
    constexpr int HD = 128, PER = 4;
    __shared__ float q[HD], tq[HD], tk[HD];
    __shared__ half k_cur[HD], v_cur[HD];
    __shared__ float red[DA_WARPS * (HD + 2)];
    const int h = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = st->pos;
    const int gqa = heads / kv_heads;
    const int kvh = h / gqa;
    const bool owner = (h % gqa) == 0;
    const int q_dim = heads * HD;
    const int kv_dim = kv_heads * HD;
    half *ck = cacheK + (size_t)kvh * st->maxLen * HD;
    half *cv = cacheV + (size_t)kvh * st->maxLen * HD;
    float x[PER];
    if (warp == 0) {
        norm_rope128(qkv + h * HD, qw, cosT, sinT, pos, eps, lane, tq, x);
        #pragma unroll
        for (int i = 0; i < PER; ++i) q[lane + 32 * i] = x[i] * rsqrtf((float)HD);
    } else if (warp == 1) {
        norm_rope128(qkv + q_dim + kvh * HD, kw, cosT, sinT, pos, eps, lane, tk, x);
        #pragma unroll
        for (int i = 0; i < PER; ++i) {
            half hv = __float2half(x[i]);
            k_cur[lane + 32 * i] = hv;
            if (owner) ck[(size_t)pos * HD + lane + 32 * i] = hv;
        }
    } else if (warp == 2) {
        #pragma unroll
        for (int i = 0; i < PER; ++i) {
            half hv = qkv[q_dim + kv_dim + kvh * HD + lane + 32 * i];
            v_cur[lane + 32 * i] = hv;
            if (owner) cv[(size_t)pos * HD + lane + 32 * i] = hv;
        }
    }
    __syncthreads();
    const float o = attend_dec(q, ck, cv, HD, pos + 1, tid, lane, warp, red, k_cur, v_cur);
    if (tid < HD) out[h * HD + tid] = __float2half(o);
}

extern "C" __global__ void dec_cross_attn(
    const half *qin, const float *qw, const half *kv, half *out,
    const RunState *st, float eps, int heads, int cross_kv_heads)
{
    if (st->done) return;
    constexpr int HD = 128, PER = 4;
    __shared__ float q[HD];
    __shared__ float red[DA_WARPS * (HD + 2)];
    const int h = blockIdx.x, row = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int q_dim = heads * HD;
    if (warp == 0) {
        float x[PER];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER; ++i) {
            x[i] = __half2float(qin[(size_t)row * q_dim + h * HD + lane + 32 * i]);
            ss += x[i] * x[i];
        }
        const float r = rsqrtf(warp_sum(ss) / (float)HD + eps) * rsqrtf((float)HD);
        #pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int d = lane + 32 * i;
            q[d] = x[i] * r * qw[d];
        }
    }
    __syncthreads();
    const int ckvh = h / (heads / cross_kv_heads);
    const int ckv_dim = cross_kv_heads * HD;
    const int S = st->encLen;
    const float o = attend_dec(q, kv + ckvh * HD, kv + ckv_dim + ckvh * HD, 2 * ckv_dim, S, tid, lane, warp, red);
    if (tid < HD) out[(size_t)row * q_dim + h * HD + tid] = __float2half(o);
}

extern "C" __global__ void dec_next(
    const float *__restrict__ logits,
    int *__restrict__ tokens,
    RunState *__restrict__ st,
    volatile int *__restrict__ host_done,
    int V, int DD,
    const half *__restrict__ E,
    float *__restrict__ x)
{
    if (st->done) return;
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int next_tok, finished;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos = st->pos;

    float best = -1e38f;
    int idx = 0;
    for (int i = tid; i < V; i += 1024) {
        const float v = logits[i];
        if (v > best) { best = v; idx = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, off);
        const int oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
    __syncthreads();
    if (tid == 0) {
        for (int s = 1; s < 32; ++s) {
            if (bv[s] > best || (bv[s] == best && bi[s] < idx)) { best = bv[s]; idx = bi[s]; }
        }
        tokens[pos + 1] = idx;
        next_tok = idx;
        finished = (idx == st->eos || pos + 2 >= st->maxLen) ? 1 : 0;
    }
    __syncthreads();
    if (finished) {
        if (tid == 0) {
            st->done = 1;
            if (host_done) *host_done = 1;
        }
        return;
    }
    for (int d = tid; d < DD; d += 1024) {
        x[d] = __half2float(E[(size_t)next_tok * DD + d]);
    }
    if (tid == 0) st->pos = pos + 1;
}
