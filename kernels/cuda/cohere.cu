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
#define EPI_ARGMAX   6

struct ArgmaxPair {
    float val;
    int idx;
};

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
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
#endif

__device__ __forceinline__ void store_gemm_single(
    void *out, const float *bias, int M, int N, int m, int n,
    float a, float scale, int epi, int has_bias, int split_k, int k_slice, bool inside)
{
    if (!inside && (m >= M || n >= N)) return;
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
    float a, float b, int epi, int has_bias, bool inside)
{
    if (!inside && (m >= M || n >= N)) return;
    if (has_bias) {
        a += bias[n];
        b += bias[n + N];
    }
    float y = (epi == EPI_SWIGLU) ? (silu_f(a) * b) : (a * sigmoid_f(b));
    ((half *)out)[(size_t)m * N + n] = __float2half(y);
}

// 2-stage cp.async double-buffered Tensor Core GEMM (parameterized BK=32/64, ldmatrix.sync) with M-major grid order
// (blockIdx.x = m_tile, blockIdx.y = n_tile) so all M-tiles sharing the same W columns hit L2 concurrently
// and stream weights from DRAM only ONCE instead of ceil(M/BM) times!
template <int WARP_M, int WARP_N, int WM, int WN, int BK, bool PAIRED>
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
    constexpr int STRIDE = BK + 8; // 40 or 72 halves (16-byte aligned, bank-conflict free)
    constexpr int THREADS = WARP_M * WARP_N * 32;

    const int M = (m_mode == 1) ? (st->T2 * m_mult) : (st->encLen * m_mult);
    const int m0 = blockIdx.x * BM;
    if (m0 >= M) return;
    const int n0 = blockIdx.y * BN;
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
    const bool inside_m = (m0 + BM <= M);
    const bool inside_n = (n0 + BN <= N);
    const bool inside = inside_m && inside_n;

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
        #pragma unroll
        for (int idx = tid; idx < BM * VECS; idx += THREADS) {
            const int r = idx / VECS;
            const int c = (idx % VECS) * 8;
            const int gr = m0 + r;
            half *dst = &sA[stage][r * STRIDE + c];
            #if __CUDA_ARCH__ >= 800
            if ((inside_m || gr < M) && k0 + c + 8 <= K) {
                cp_async_16(dst, X + (size_t)gr * K + k0 + c);
            } else {
                *(uint4 *)dst = make_uint4(0, 0, 0, 0);
            }
            #else
            *(uint4 *)dst = ((inside_m || gr < M) && k0 + c + 8 <= K) ? *(const uint4 *)(X + (size_t)gr * K + k0 + c) : make_uint4(0, 0, 0, 0);
            #endif
        }
        // Load sB
        #pragma unroll
        for (int idx = tid; idx < BN * VECS; idx += THREADS) {
            const int r = idx / VECS;
            const int c = (idx % VECS) * 8;
            const int gr = n0 + r;
            half *dst = &sB[stage][r * STRIDE + c];
            #if __CUDA_ARCH__ >= 800
            if ((inside_n || gr < W_rows) && k0 + c + 8 <= K) {
                cp_async_16(dst, W + (size_t)gr * K + k0 + c);
            } else {
                *(uint4 *)dst = make_uint4(0, 0, 0, 0);
            }
            #else
            *(uint4 *)dst = ((inside_n || gr < W_rows) && k0 + c + 8 <= K) ? *(const uint4 *)(W + (size_t)gr * K + k0 + c) : make_uint4(0, 0, 0, 0);
            #endif
        }
        if constexpr (PAIRED) {
            #pragma unroll
            for (int idx = tid; idx < BN * VECS; idx += THREADS) {
                const int r = idx / VECS;
                const int c = (idx % VECS) * 8;
                const int gr = n0 + N + r;
                half *dst = &sB2[stage][r * STRIDE + c];
                #if __CUDA_ARCH__ >= 800
                if ((inside_n || gr < W_rows) && k0 + c + 8 <= K) {
                    cp_async_16(dst, W + (size_t)gr * K + k0 + c);
                } else {
                    *(uint4 *)dst = make_uint4(0, 0, 0, 0);
                }
                #else
                *(uint4 *)dst = ((inside_n || gr < W_rows) && k0 + c + 8 <= K) ? *(const uint4 *)(W + (size_t)gr * K + k0 + c) : make_uint4(0, 0, 0, 0);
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
                // ldmatrix.x4: lanes 0..15 point to rows 0..15 col kk; lanes 16..31 point to rows 0..15 col kk+8
                const half *pa = &sA[stage][(rm + (lane & 15)) * STRIDE + kk + ((lane >> 4) * 8)];
                ldmatrix_x4(a_frag[i][0], a_frag[i][1], a_frag[i][2], a_frag[i][3], pa);
            }
            #pragma unroll
            for (int j = 0; j < WN; ++j) {
                const int rn = (warp_n * WN + j) * 8;
                // ldmatrix.x2: lanes 0..7 -> rows 0..7 col kk; lanes 8..15 -> rows 0..7 col kk+8
                const half *pb = &sB[stage][(rn + (lane & 7)) * STRIDE + kk + (((lane >> 3) & 1) * 8)];
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, pb);
                #pragma unroll
                for (int i = 0; i < WM; ++i) {
                    mma_m16n8k16_f32_f16(
                        acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                        a_frag[i][0], a_frag[i][1], a_frag[i][2], a_frag[i][3],
                        b0, b1);
                }
                if constexpr (PAIRED) {
                    const half *pb2 = &sB2[stage][(rn + (lane & 7)) * STRIDE + kk + (((lane >> 3) & 1) * 8)];
                    uint32_t b20, b21;
                    ldmatrix_x2(b20, b21, pb2);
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
                store_gemm_paired(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2,     acc[i][j][0], acc2[i][j][0], epi, has_bias, inside);
                store_gemm_paired(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2 + 1, acc[i][j][1], acc2[i][j][1], epi, has_bias, inside);
                store_gemm_paired(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2,     acc[i][j][2], acc2[i][j][2], epi, has_bias, inside);
                store_gemm_paired(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2 + 1, acc[i][j][3], acc2[i][j][3], epi, has_bias, inside);
            } else {
                store_gemm_single(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2,     acc[i][j][0], scale, epi, has_bias, split_k, k_slice, inside);
                store_gemm_single(out, bias, M, N, rm + group_id,     rn + tid_in_grp * 2 + 1, acc[i][j][1], scale, epi, has_bias, split_k, k_slice, inside);
                store_gemm_single(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2,     acc[i][j][2], scale, epi, has_bias, split_k, k_slice, inside);
                store_gemm_single(out, bias, M, N, rm + group_id + 8, rn + tid_in_grp * 2 + 1, acc[i][j][3], scale, epi, has_bias, split_k, k_slice, inside);
            }
        }
    }
}

extern "C" __global__ void gemm_16x16(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 2, 1, 1, 64, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_16x16_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 2, 1, 1, 32, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_16x32(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 4, 1, 1, 64, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_16x32_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<1, 4, 1, 1, 32, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_32x32_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 2, 1, 2, 32, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_32x64(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 4, 1, 2, 64, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_64x32(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 2, 2, 2, 64, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_64x32_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 2, 2, 2, 32, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_64x64(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 4, 2, 2, 64, false>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}
extern "C" __global__ void gemm_64x64_p(const half *X, const half *W, const float *b, void *o, const RunState *st, int mm, int mu, int N, int K, float sc, int epi, int hb) {
    gemm_tc_impl<2, 4, 2, 2, 32, true>(X, W, b, o, st, mm, mu, N, K, sc, epi, hb);
}

// =====================================================================================================================
// 2. Vectorized RMSNorm (fp32 rows -> fp16 rows, exact 1 float4/thread single-pass for D=768 (192t) & D=1280 (320t))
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
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int D4 = D >> 2;
    const float4 *xr4 = (const float4 *)(x + (size_t)row * D);
    const float4 *w4 = (const float4 *)w;
    uint2 *yr4 = (uint2 *)(y + (size_t)row * D);

    __shared__ float part[16];
    if (blockDim.x == D4) {
        const float4 v = xr4[tid];
        float ss = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        if (lane == 0) part[warp] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int g = 0; g < nwarps; ++g) tot += part[g];
        const float r = rsqrtf(tot / (float)D + eps);
        const float4 wi = w4[tid];
        half2 h0 = __floats2half2_rn(v.x * r * wi.x, v.y * r * wi.y);
        half2 h1 = __floats2half2_rn(v.z * r * wi.z, v.w * r * wi.w);
        uint2 out;
        out.x = *(const uint32_t *)&h0;
        out.y = *(const uint32_t *)&h1;
        yr4[tid] = out;
        return;
    }

    const int tpg = blockDim.x;
    float ss = 0.0f;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = xr4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = warp_sum(ss);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int g = 0; g < nwarps; ++g) tot += part[g];
    const float r = rsqrtf(tot / (float)D + eps);
    for (int i = tid; i < D4; i += tpg) {
        float4 v = xr4[i];
        float4 wi = w4[i];
        half2 h0 = __floats2half2_rn(v.x * r * wi.x, v.y * r * wi.y);
        half2 h1 = __floats2half2_rn(v.z * r * wi.z, v.w * r * wi.w);
        uint2 out;
        out.x = *(const uint32_t *)&h0;
        out.y = *(const uint32_t *)&h1;
        yr4[i] = out;
    }
}

// =====================================================================================================================
// 3. Decoder GEMV: 4-bit (group 32), int8 (per-row), and fp16 — with fused RMSNorm + epilogue + argmax + GPU gating
// =====================================================================================================================

template <int LANES>
__device__ __forceinline__ float subwarp_sum(float v) {
    if constexpr (LANES == 32) {
        return warp_sum(v);
    } else {
        if constexpr (LANES >= 16) v += __shfl_xor_sync(0xffffffffu, v, 8);
        if constexpr (LANES >= 8)  v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    }
}

template <int GV_ROWS, int NV, int LANES = 32>
__device__ __forceinline__ void gemv_store_impl(
    float (&acc)[GV_ROWS][NV], float (&acc2)[GV_ROWS][NV], float (&ss)[NV],
    void *out, int N, int K, int M, float scale, float eps, int epi, int use_norm,
    int row0, int lane, int slane, int warp, int nwarps, ArgmaxPair *tgArg, float inv_pre = -1.0f)
{
    if (epi == EPI_ARGMAX) {
        float best = -3.402823466e+38f;
        int best_idx = 0x7FFFFFFF;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) {
            const float a = subwarp_sum<LANES>(acc[r][0]);
            const int n = row0 + r;
            if (slane == 0 && n < N) {
                if (a > best || (a == best && n < best_idx)) { best = a; best_idx = n; }
            }
        }
        #pragma unroll
        for (int off = 16; off >= LANES; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const int oi = __shfl_down_sync(0xffffffffu, best_idx, off);
            if (ov > best || (ov == best && oi < best_idx)) { best = ov; best_idx = oi; }
        }
        if (nwarps == 1) {
            if (lane == 0) ((ArgmaxPair *)out)[blockIdx.x] = ArgmaxPair{best, best_idx};
            return;
        }
        if (lane == 0) tgArg[warp] = ArgmaxPair{best, best_idx};
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nwarps) ? tgArg[lane].val : -3.402823466e+38f;
            int idx = (lane < nwarps) ? tgArg[lane].idx : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int oi = __shfl_down_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) ((ArgmaxPair *)out)[blockIdx.x] = ArgmaxPair{v, idx};
        }
        return;
    }

    const bool paired = (epi == EPI_SWIGLU);
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        if (v >= M) break;
        const float inv = (inv_pre >= 0.0f) ? inv_pre : (use_norm ? rsqrtf(subwarp_sum<LANES>(ss[v]) / (float)K + eps) : 1.0f);
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) {
            const float a = subwarp_sum<LANES>(acc[r][v]) * inv;
            const float b = paired ? (subwarp_sum<LANES>(acc2[r][v]) * inv) : 0.0f;
            if (slane != 0) continue;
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

__device__ __forceinline__ float q4_dot_f32_noshift(uint4 w, const float4 xv[8]) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float d = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t u = ww[k];
        d = fmaf((float)(u & 0x0Fu), xv[k].x, d);
        d = fmaf((float)((u >> 8) & 0x0Fu), xv[k].y, d);
        d = fmaf((float)((u >> 16) & 0x0Fu), xv[k].z, d);
        d = fmaf((float)((u >> 24) & 0x0Fu), xv[k].w, d);
        d = fmaf((float)(u & 0xF0u), xv[k + 4].x, d);
        d = fmaf((float)((u >> 8) & 0xF0u), xv[k + 4].y, d);
        d = fmaf((float)((u >> 16) & 0xF0u), xv[k + 4].z, d);
        d = fmaf((float)((u >> 24) & 0xF0u), xv[k + 4].w, d);
    }
    return d;
}

// Fast half2 Q4 dot: extracts pairs of nibbles into exact FP16 integers 0..15 via 0x6400 (1024.0h) bitcast + hsub2,
// then accumulates with dual independent __hfma2 chains for 2x FMA throughput and zero I2F conversions.
__device__ __forceinline__ float q4_dot_h2(uint4 w, const half2 xe[8], const half2 xo[8]) {
    const uint32_t H1024_BITS = 0x64006400u;
    half2 h1024;
    *(uint32_t *)&h1024 = H1024_BITS;
    half2 s0 = __float2half2_rn(0.0f);
    half2 s1 = __float2half2_rn(0.0f);
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = ww[k];
        uint32_t b_le = (u & 0x000F000Fu) | H1024_BITS;
        uint32_t b_lo = ((u >> 8) & 0x000F000Fu) | H1024_BITS;
        uint32_t b_he = ((u >> 4) & 0x000F000Fu) | H1024_BITS;
        uint32_t b_ho = ((u >> 12) & 0x000F000Fu) | H1024_BITS;
        half2 q_le, q_lo, q_he, q_ho;
        *(uint32_t *)&q_le = b_le;
        *(uint32_t *)&q_lo = b_lo;
        *(uint32_t *)&q_he = b_he;
        *(uint32_t *)&q_ho = b_ho;
        s0 = __hfma2(__hsub2(q_le, h1024), xe[k],     s0);
        s1 = __hfma2(__hsub2(q_lo, h1024), xo[k],     s1);
        s0 = __hfma2(__hsub2(q_he, h1024), xe[k + 4], s0);
        s1 = __hfma2(__hsub2(q_ho, h1024), xo[k + 4], s1);
    }
    float2 f0 = __half22float2(s0);
    float2 f1 = __half22float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// Multi-row Q4 GEMV (prompt prefill, NV=8): loads weights, scales, and normW ONCE across all M prompt rows!
template <int GV_ROWS, int NV>
__device__ void gemv_q4_rows_impl(
    const uint4 *__restrict__ W,
    const void *__restrict__ xin,
    const half2 *__restrict__ sm,
    void *__restrict__ out,
    const RunState *__restrict__ st,
    const float *__restrict__ normW,
    int N, int K, int M_in, float scale, float eps, int epi, int use_norm, int gated)
{
    if (gated && st->done) return;
    __shared__ ArgmaxPair tgArg[8];
    const bool paired = (epi == EPI_SWIGLU);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * GV_ROWS;
    if (row0 >= N && epi != EPI_ARGMAX) return;

    const int G = K >> 5;
    const int M = (NV == 1) ? 1 : M_in;

    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }

    if (row0 < N) {
        for (int g = lane; g < G; g += 32) {
            float4 nw[8];
            if (use_norm) {
                const float4 *nwp = (const float4 *)(normW + g * 32);
                #pragma unroll
                for (int i = 0; i < 8; ++i) nw[i] = nwp[i];
            }
            uint4 wg[GV_ROWS], wu[GV_ROWS];
            float2 mg[GV_ROWS], mu[GV_ROWS];
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r < N) {
                    const size_t row = (size_t)(row0 + r);
                    wg[r] = __ldg(&W[row * G + g]);
                    mg[r] = __half22float2(__ldg(&sm[row * G + g]));
                    if (paired) {
                        wu[r] = __ldg(&W[(row + N) * G + g]);
                        mu[r] = __half22float2(__ldg(&sm[(row + N) * G + g]));
                    }
                }
            }
            for (int v = 0; v < NV; ++v) {
                if (v >= M) break;
                float4 xv[8];
                if (use_norm) {
                    const float4 *xf = (const float4 *)((const float *)xin + (size_t)v * K + g * 32);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float4 a = xf[i];
                        ss[v] = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss[v]))));
                        xv[i] = make_float4(a.x * nw[i].x, a.y * nw[i].y, a.z * nw[i].z, a.w * nw[i].w);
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
                #pragma unroll
                for (int i = 4; i < 8; ++i) {
                    xv[i].x *= 0.0625f; xv[i].y *= 0.0625f; xv[i].z *= 0.0625f; xv[i].w *= 0.0625f;
                }
                #pragma unroll
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r < N) {
                        acc[r][v] += fmaf(mg[r].x, q4_dot_f32_noshift(wg[r], xv), mg[r].y * xsum);
                        if (paired) {
                            acc2[r][v] += fmaf(mu[r].x, q4_dot_f32_noshift(wu[r], xv), mu[r].y * xsum);
                        }
                    }
                }
            }
        }
    }
    gemv_store_impl<GV_ROWS, NV, 32>(acc, acc2, ss, out, N, K, M, scale, eps, epi, use_norm, row0, lane, lane, warp, nwarps, tgArg);
}

// Specialized single-token 4-bit GEMV with cooperative shared-memory x cache (TG_CACHE), bank-conflict-free
// transposed half2 layout, pre-applied RMSNorm inv (overflow-proof), half2 bitcast dot, compile-time G_CONST,
// sub-warp LANES, and fused EPI_ARGMAX.
template <int GV_ROWS, int LANES, bool USE_NORM, int EPI_KIND, int G_CONST, int THREADS>
__device__ void gemv_q4_v2_impl(
    const uint4 *__restrict__ W,
    const void *__restrict__ xin,
    const half2 *__restrict__ sm,
    void *__restrict__ out,
    const RunState *__restrict__ st,
    const float *__restrict__ normW,
    int N, float eps)
{
    if (st->done) return;
    constexpr bool PAIRED = (EPI_KIND == EPI_SWIGLU);
    constexpr bool IS_ARGMAX = (EPI_KIND == EPI_ARGMAX);
    constexpr int NWARPS = THREADS >> 5;
    constexpr int SUBS = 32 / LANES;
    constexpr int G = G_CONST;
    constexpr int STR = G + 1; // odd stride -> zero shared memory bank conflicts across 32 lanes
    constexpr int K = G * 32;
    constexpr int K4 = G * 8;

    __shared__ half2 xs_e[8][STR];
    __shared__ half2 xs_o[8][STR];
    __shared__ float xsum_s[G];
    __shared__ float ss_part[NWARPS];
    __shared__ ArgmaxPair tgArg[NWARPS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Cooperative load of x (and normW if USE_NORM) ONCE per threadblock — SINGLE __syncthreads() barrier!
    // For USE_NORM, pre-scale by 0.125 (exact 2^-3) before fp16 packing to prevent fp16 overflow, then multiply by 8*inv at store.
    constexpr bool NEED_SS = USE_NORM && !IS_ARGMAX;
    if constexpr (USE_NORM) {
        constexpr int V_PER_T = K4 / THREADS;
        const float4 *xf = (const float4 *)xin;
        const float4 *nw = (const float4 *)normW;
        float ss_loc = 0.0f;
        #pragma unroll
        for (int it = 0; it < V_PER_T; ++it) {
            const int idx = it * THREADS + tid;
            float4 a = xf[idx];
            if constexpr (NEED_SS) {
                ss_loc = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss_loc))));
            }
            float4 n = nw[idx];
            float4 v = make_float4(
                a.x * n.x * 0.125f,
                a.y * n.y * 0.125f,
                a.z * n.z * 0.125f,
                a.w * n.w * 0.125f);
            float s4 = (v.x + v.y) + (v.z + v.w);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 4);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 2);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 1);
            const int g = idx >> 3;
            const int slot = idx & 7;
            if (slot == 0) xsum_s[g] = s4;
            xs_e[slot][g] = __floats2half2_rn(v.x, v.z);
            xs_o[slot][g] = __floats2half2_rn(v.y, v.w);
        }
        if constexpr (NEED_SS) {
            ss_loc = warp_sum(ss_loc);
            if (lane == 0) ss_part[warp] = ss_loc;
        }
        __syncthreads();
    } else {
        const uint2 *xh4 = (const uint2 *)xin;
        for (int idx = tid; idx < K4; idx += THREADS) {
            uint2 raw = xh4[idx];
            half2 h0, h1;
            *(uint32_t *)&h0 = raw.x;
            *(uint32_t *)&h1 = raw.y;
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            float s4 = (f0.x + f0.y) + (f1.x + f1.y);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 4);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 2);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 1);
            const int g = idx >> 3;
            const int slot = idx & 7;
            if (slot == 0) xsum_s[g] = s4;
            xs_e[slot][g] = __halves2half2(__low2half(h0), __low2half(h1));
            xs_o[slot][g] = __halves2half2(__high2half(h0), __high2half(h1));
        }
        __syncthreads();
    }

    float inv = 1.0f;
    if constexpr (NEED_SS) {
        float s_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) s_tot += ss_part[w];
        inv = rsqrtf(s_tot / (float)K + eps) * 8.0f;
    }

    const int sub = lane / LANES;
    const int slane = lane % LANES;
    const int row0 = ((blockIdx.x * NWARPS + warp) * SUBS + sub) * GV_ROWS;
    if constexpr (!IS_ARGMAX) {
        if (row0 >= N) return;
    }

    float acc[GV_ROWS];
    float acc2[PAIRED ? GV_ROWS : 1];
    #pragma unroll
    for (int r = 0; r < GV_ROWS; ++r) {
        acc[r] = 0.0f;
        if constexpr (PAIRED) acc2[r] = 0.0f;
    }

    if (row0 < N) {
        constexpr int N_ITER = G / LANES;
        #pragma unroll
        for (int it = 0; it < N_ITER; ++it) {
            const int g = it * LANES + slane;
            half2 xe[8], xo[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xe[i] = xs_e[i][g];
                xo[i] = xs_o[i][g];
            }
            const float xsum = xsum_s[g];

            uint4 wg[GV_ROWS];
            half2 mg[GV_ROWS];
            uint4 wu[PAIRED ? GV_ROWS : 1];
            half2 mu[PAIRED ? GV_ROWS : 1];
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r < N) {
                    const size_t row = (size_t)(row0 + r);
                    wg[r] = __ldg(&W[row * G + g]);
                    mg[r] = __ldg(&sm[row * G + g]);
                    if constexpr (PAIRED) {
                        wu[r] = __ldg(&W[(row + N) * G + g]);
                        mu[r] = __ldg(&sm[(row + N) * G + g]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r < N) {
                    const float2 m = __half22float2(mg[r]);
                    acc[r] += fmaf(m.x, q4_dot_h2(wg[r], xe, xo), m.y * xsum);
                    if constexpr (PAIRED) {
                        const float2 m2 = __half22float2(mu[r]);
                        acc2[r] += fmaf(m2.x, q4_dot_h2(wu[r], xe, xo), m2.y * xsum);
                    }
                }
            }
        }
    }

    if constexpr (IS_ARGMAX) {
        float best = -3.402823466e+38f;
        int best_idx = 0x7FFFFFFF;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) {
            const float a = subwarp_sum<LANES>(acc[r]);
            const int n = row0 + r;
            if (slane == 0 && n < N) {
                if (a > best || (a == best && n < best_idx)) { best = a; best_idx = n; }
            }
        }
        #pragma unroll
        for (int off = 16; off >= LANES; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const int oi = __shfl_down_sync(0xffffffffu, best_idx, off);
            if (ov > best || (ov == best && oi < best_idx)) { best = ov; best_idx = oi; }
        }
        if constexpr (NWARPS == 1) {
            if (lane == 0) ((ArgmaxPair *)out)[blockIdx.x] = ArgmaxPair{best, best_idx};
        } else {
            if (lane == 0) tgArg[warp] = ArgmaxPair{best, best_idx};
            __syncthreads();
            if (warp == 0) {
                float v = (lane < NWARPS) ? tgArg[lane].val : -3.402823466e+38f;
                int idx = (lane < NWARPS) ? tgArg[lane].idx : 0x7FFFFFFF;
                #pragma unroll
                for (int off = (NWARPS >> 1); off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, v, off);
                    const int oi = __shfl_down_sync(0xffffffffu, idx, off);
                    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
                }
                if (lane == 0) ((ArgmaxPair *)out)[blockIdx.x] = ArgmaxPair{v, idx};
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) {
            const float a = subwarp_sum<LANES>(acc[r]) * inv;
            float b = 0.0f;
            if constexpr (PAIRED) b = subwarp_sum<LANES>(acc2[r]) * inv;
            if (slane != 0) continue;
            const int n = row0 + r;
            if (n >= N) continue;
            if constexpr (EPI_KIND == EPI_SWIGLU)        ((half *)out)[n] = __float2half(silu_f(a) * b);
            else if constexpr (EPI_KIND == EPI_RESIDUAL) ((float *)out)[n] += a;
            else if constexpr (EPI_KIND == EPI_FLOAT)    ((float *)out)[n] = a;
            else                                         ((half *)out)[n] = __float2half(a);
        }
    }
}

// Tuned Q4 single-token entry points for K=1024 (G=32) and K=3072 (G=96)
extern "C" __global__ void gemv_q4_store_norm_k1024_l32_t256(const uint4 *W, const void *xin, const half2 *sm, void *out, const RunState *st, const float *normW, int N, float eps) {
    gemv_q4_v2_impl<1, 32, true, EPI_STORE, 32, 256>(W, xin, sm, out, st, normW, N, eps);
}
extern "C" __global__ void gemv_q4_res_k1024_l32_t256(const uint4 *W, const void *xin, const half2 *sm, void *out, const RunState *st, const float *normW, int N, float eps) {
    gemv_q4_v2_impl<1, 32, false, EPI_RESIDUAL, 32, 256>(W, xin, sm, out, st, normW, N, eps);
}
extern "C" __global__ void gemv_q4_res_k3072_l32_t256(const uint4 *W, const void *xin, const half2 *sm, void *out, const RunState *st, const float *normW, int N, float eps) {
    gemv_q4_v2_impl<1, 32, false, EPI_RESIDUAL, 96, 256>(W, xin, sm, out, st, normW, N, eps);
}
extern "C" __global__ void gemv_q4_swiglu_norm_k1024_l32_r2_t256(const uint4 *W, const void *xin, const half2 *sm, void *out, const RunState *st, const float *normW, int N, float eps) {
    gemv_q4_v2_impl<2, 32, true, EPI_SWIGLU, 32, 256>(W, xin, sm, out, st, normW, N, eps);
}
extern "C" __global__ void gemv_q4_argmax_norm_k1024_l32_r4_t256(const uint4 *W, const void *xin, const half2 *sm, void *out, const RunState *st, const float *normW, int N, float eps) {
    gemv_q4_v2_impl<4, 32, true, EPI_ARGMAX, 32, 256>(W, xin, sm, out, st, normW, N, eps);
}
extern "C" __global__ void gemv_q4_r1_rows(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_q4_rows_impl<1, 8>(W, xin, sm, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
}
extern "C" __global__ void gemv_q4_generic(const uint4 *W, const void *xin, const half2 *sm, void *out,
    const RunState *st, const float *normW, int N, int K, int M, float scale, float eps, int epi, int use_norm, int gated) {
    gemv_q4_rows_impl<1, 1>(W, xin, sm, out, st, normW, N, K, M, scale, eps, epi, use_norm, gated);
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
    __shared__ ArgmaxPair tgArg[8];
    const bool paired = (epi == EPI_SWIGLU);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * GV_ROWS;
    if (row0 >= N && epi != EPI_ARGMAX) return;
    const int M = (NV == 1) ? 1 : M_in;

    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }

    if (row0 < N) {
        if constexpr (NV == 1) {
            const bool need_ss = use_norm && (epi != EPI_ARGMAX);
            for (int k = lane * 16; k < K; k += 512) {
                float4 xv[4];
                if (use_norm) {
                    const float4 *xf = (const float4 *)((const float *)xin + k);
                    const float4 *nw = (const float4 *)(normW + k);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float4 a = xf[i];
                        if (need_ss) ss[0] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                        float4 n = nw[i];
                        xv[i] = make_float4(a.x * n.x, a.y * n.y, a.z * n.z, a.w * n.w);
                    }
                } else {
                    const half2 *xh = (const half2 *)((const half *)xin + k);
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
                        if (half_ == 0) acc[r][0] += d; else acc2[r][0] += d;
                    }
                }
            }
        } else {
            float sg_s[GV_ROWS], su_s[GV_ROWS];
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                sg_s[r] = (row0 + r < N) ? rowScale[row0 + r] : 0.0f;
                su_s[r] = (paired && row0 + r < N) ? rowScale[row0 + r + N] : 0.0f;
            }
            for (int k = lane * 16; k < K; k += 512) {
                float4 nw[4];
                if (use_norm) {
                    const float4 *nwp = (const float4 *)(normW + k);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) nw[i] = nwp[i];
                }
                uint4 wg[GV_ROWS], wu[GV_ROWS];
                #pragma unroll
                for (int r = 0; r < GV_ROWS; ++r) {
                    if (row0 + r < N) {
                        const size_t row = (size_t)(row0 + r);
                        wg[r] = *(const uint4 *)(W + row * K + k);
                        if (paired) wu[r] = *(const uint4 *)(W + (row + N) * K + k);
                    }
                }
                for (int v = 0; v < NV; ++v) {
                    if (v >= M) break;
                    float4 xv[4];
                    if (use_norm) {
                        const float4 *xf = (const float4 *)((const float *)xin + (size_t)v * K + k);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float4 a = xf[i];
                            ss[v] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                            xv[i] = make_float4(a.x * nw[i].x, a.y * nw[i].y, a.z * nw[i].z, a.w * nw[i].w);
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
                        {
                            const uint32_t ww[4] = {wg[r].x, wg[r].y, wg[r].z, wg[r].w};
                            float d = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                int32_t packed = (int32_t)ww[i];
                                d = fmaf((float)(int8_t)(packed), xv[i].x, d);
                                d = fmaf((float)(int8_t)(packed >> 8), xv[i].y, d);
                                d = fmaf((float)(int8_t)(packed >> 16), xv[i].z, d);
                                d = fmaf((float)(int8_t)(packed >> 24), xv[i].w, d);
                            }
                            acc[r][v] += d * sg_s[r];
                        }
                        if (paired) {
                            const uint32_t ww[4] = {wu[r].x, wu[r].y, wu[r].z, wu[r].w};
                            float d = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                int32_t packed = (int32_t)ww[i];
                                d = fmaf((float)(int8_t)(packed), xv[i].x, d);
                                d = fmaf((float)(int8_t)(packed >> 8), xv[i].y, d);
                                d = fmaf((float)(int8_t)(packed >> 16), xv[i].z, d);
                                d = fmaf((float)(int8_t)(packed >> 24), xv[i].w, d);
                            }
                            acc2[r][v] += d * su_s[r];
                        }
                    }
                }
            }
        }
    }
    gemv_store_impl<GV_ROWS, NV, 32>(acc, acc2, ss, out, N, K, M, scale, eps, epi, use_norm, row0, lane, lane, warp, nwarps, tgArg);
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
    __shared__ ArgmaxPair tgArg[8];
    const bool paired = (epi == EPI_SWIGLU);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nwarps + warp) * GV_ROWS;
    if (row0 >= N && epi != EPI_ARGMAX) return;
    const int M = (NV == 1) ? 1 : M_in;

    float acc[GV_ROWS][NV], acc2[GV_ROWS][NV], ss[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        ss[v] = 0.0f;
        #pragma unroll
        for (int r = 0; r < GV_ROWS; ++r) { acc[r][v] = 0.0f; acc2[r][v] = 0.0f; }
    }

    if (row0 < N) {
        for (int k = lane * 8; k < K; k += 256) {
            float4 nw[2];
            if (use_norm) {
                const float4 *nwp = (const float4 *)(normW + k);
                nw[0] = nwp[0]; nw[1] = nwp[1];
            }
            uint4 wg[GV_ROWS], wu[GV_ROWS];
            #pragma unroll
            for (int r = 0; r < GV_ROWS; ++r) {
                if (row0 + r < N) {
                    const size_t row = (size_t)(row0 + r);
                    wg[r] = *(const uint4 *)(W + row * K + k);
                    if (paired) wu[r] = *(const uint4 *)(W + (row + N) * K + k);
                }
            }
            for (int v = 0; v < NV; ++v) {
                if (v >= M) break;
                float4 xv[2];
                if (use_norm) {
                    const float4 *xf = (const float4 *)((const float *)xin + (size_t)v * K + k);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float4 a = xf[i];
                        if (epi != EPI_ARGMAX) ss[v] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                        xv[i] = make_float4(a.x * nw[i].x, a.y * nw[i].y, a.z * nw[i].z, a.w * nw[i].w);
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
                    auto dot_u4 = [&](uint4 wu4) -> float {
                        half2 h0, h1, h2, h3;
                        *(uint32_t *)&h0 = wu4.x; *(uint32_t *)&h1 = wu4.y;
                        *(uint32_t *)&h2 = wu4.z; *(uint32_t *)&h3 = wu4.w;
                        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                        float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                        return f0.x * xv[0].x + f0.y * xv[0].y + f1.x * xv[0].z + f1.y * xv[0].w
                             + f2.x * xv[1].x + f2.y * xv[1].y + f3.x * xv[1].z + f3.y * xv[1].w;
                    };
                    acc[r][v] += dot_u4(wg[r]);
                    if (paired) acc2[r][v] += dot_u4(wu[r]);
                }
            }
        }
    }
    gemv_store_impl<GV_ROWS, NV, 32>(acc, acc2, ss, out, N, K, M, scale, eps, epi, use_norm, row0, lane, lane, warp, nwarps, tgArg);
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
// 4. GPU-side quantization at load (vectorized 128-bit stores for Q4)
// =====================================================================================================================

extern "C" __global__ void quantize_rows_q4(const half *W, uint8_t *Q, half2 *SM, int rows, int K) {
    const int G = K >> 5;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (g >= G || row >= rows) return;

    const half2 *w2 = (const half2 *)(W + (size_t)row * K + g * 32);
    float v[32];
    float lo = 65504.0f, hi = -65504.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float2 f = __half22float2(w2[i]);
        v[i * 2] = f.x;
        v[i * 2 + 1] = f.y;
        lo = fminf(lo, fminf(f.x, f.y));
        hi = fmaxf(hi, fmaxf(f.x, f.y));
    }
    half sh = __float2half((hi - lo) / 15.0f);
    half oh = __float2half(lo);
    const float scale = __half2float(sh);
    const float offset = __half2float(oh);
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint32_t packed[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t word = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int j = i * 4 + b;
            uint32_t a = (uint32_t)fminf(fmaxf(rintf((v[j] - offset) * inv), 0.0f), 15.0f);
            uint32_t hi4 = (uint32_t)fminf(fmaxf(rintf((v[j + 16] - offset) * inv), 0.0f), 15.0f);
            word |= (a | (hi4 << 4)) << (b * 8);
        }
        packed[i] = word;
    }
    *(uint4 *)(Q + ((size_t)row * G + g) * 16) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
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
// 5. Encoder QK-Norm + RoPE (zero-smem shuffle RoPE for HD=96 & HD=160, 4 warps/block, packed float2 cosSin)
// =====================================================================================================================

extern "C" __global__ void qk_norm_rope96(
    half *__restrict__ buf, const float *__restrict__ qw, const float *__restrict__ kw,
    const float2 *__restrict__ cosSin, const RunState *__restrict__ st,
    int rowStride, int qHeads, int kHeads, int qOff, int kOff, int doRope, float eps)
{
    constexpr int HD = 96, PER = 3, HALF = 48;
    const int row = blockIdx.x;
    if (row >= st->encLen) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int h = blockIdx.y * nwarps + warp;
    if (h >= qHeads + kHeads) return;
    const bool isQ = h < qHeads;
    half *v = buf + (size_t)row * rowStride + (isQ ? qOff + h * HD : kOff + (h - qHeads) * HD);
    const float *w = isQ ? qw : kw;

    float x[PER];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        x[i] = __half2float(v[lane + 32 * i]);
        ss = fmaf(x[i], x[i], ss);
    }
    const float r = rsqrtf(warp_sum(ss) / (float)HD + eps);
    #pragma unroll
    for (int i = 0; i < PER; ++i) x[i] *= r * w[lane + 32 * i];

    if (doRope) {
        const float p0 = __shfl_xor_sync(0xffffffffu, x[0], 16);
        const float p1 = __shfl_xor_sync(0xffffffffu, x[1], 16);
        const float p2 = __shfl_xor_sync(0xffffffffu, x[2], 16);
        const float2 *cs = cosSin + (size_t)row * HALF;
        const float2 cs0 = cs[lane];
        const float2 cs1 = cs[lane < 16 ? (lane + 32) : (lane - 16)];
        const float2 cs2 = cs[lane + 16];
        if (lane < 16) {
            x[0] = fmaf(x[0], cs0.x, -p1 * cs0.y);
            x[1] = fmaf(x[1], cs1.x, -p2 * cs1.y);
            x[2] = fmaf(x[2], cs2.x,  p0 * cs2.y);
        } else {
            x[0] = fmaf(x[0], cs0.x, -p2 * cs0.y);
            x[1] = fmaf(x[1], cs1.x,  p0 * cs1.y);
            x[2] = fmaf(x[2], cs2.x,  p1 * cs2.y);
        }
    }
    #pragma unroll
    for (int i = 0; i < PER; ++i) v[lane + 32 * i] = __float2half(x[i]);
}

extern "C" __global__ void qk_norm_rope160(
    half *__restrict__ buf, const float *__restrict__ qw, const float *__restrict__ kw,
    const float2 *__restrict__ cosSin, const RunState *__restrict__ st,
    int rowStride, int qHeads, int kHeads, int qOff, int kOff, int doRope, float eps)
{
    constexpr int HD = 160, PER = 5, HALF = 80;
    const int row = blockIdx.x;
    if (row >= st->encLen) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const int h = blockIdx.y * nwarps + warp;
    if (h >= qHeads + kHeads) return;
    const bool isQ = h < qHeads;
    half *v = buf + (size_t)row * rowStride + (isQ ? qOff + h * HD : kOff + (h - qHeads) * HD);
    const float *w = isQ ? qw : kw;

    float x[PER];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        x[i] = __half2float(v[lane + 32 * i]);
        ss = fmaf(x[i], x[i], ss);
    }
    const float r = rsqrtf(warp_sum(ss) / (float)HD + eps);
    #pragma unroll
    for (int i = 0; i < PER; ++i) x[i] *= r * w[lane + 32 * i];

    if (doRope) {
        const float p0 = __shfl_xor_sync(0xffffffffu, x[0], 16);
        const float p1 = __shfl_xor_sync(0xffffffffu, x[1], 16);
        const float p2 = __shfl_xor_sync(0xffffffffu, x[2], 16);
        const float p3 = __shfl_xor_sync(0xffffffffu, x[3], 16);
        const float p4 = __shfl_xor_sync(0xffffffffu, x[4], 16);
        const float2 *cs = cosSin + (size_t)row * HALF;
        const float2 cs0 = cs[lane];
        const float2 cs1 = cs[lane + 32];
        const float2 cs2 = cs[lane < 16 ? (lane + 64) : (lane - 16)];
        const float2 cs3 = cs[lane + 16];
        const float2 cs4 = cs[lane + 48];
        if (lane < 16) {
            x[0] = fmaf(x[0], cs0.x, -p2 * cs0.y);
            x[1] = fmaf(x[1], cs1.x, -p3 * cs1.y);
            x[2] = fmaf(x[2], cs2.x, -p4 * cs2.y);
            x[3] = fmaf(x[3], cs3.x,  p0 * cs3.y);
            x[4] = fmaf(x[4], cs4.x,  p1 * cs4.y);
        } else {
            x[0] = fmaf(x[0], cs0.x, -p3 * cs0.y);
            x[1] = fmaf(x[1], cs1.x, -p4 * cs1.y);
            x[2] = fmaf(x[2], cs2.x,  p0 * cs2.y);
            x[3] = fmaf(x[3], cs3.x,  p1 * cs3.y);
            x[4] = fmaf(x[4], cs4.x,  p2 * cs4.y);
        }
    }
    #pragma unroll
    for (int i = 0; i < PER; ++i) v[lane + 32 * i] = __float2half(x[i]);
}

extern "C" __global__ void qk_norm_rope(
    half *buf, const float *qw, const float *kw, const float2 *cosSin,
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
            const float2 cs = cosSin[(size_t)row * half_d + f];
            const float partner = (d < half_d) ? -t[d + half_d] : t[d - half_d];
            val = fmaf(val, cs.x, partner * cs.y);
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

    const float scale = rsqrtf((float)HD) * 1.4426950408889634f; // fold log2(e) for single-op exp2f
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
        // Cooperative load of K and V [BK, HD] via cp.async 128-bit loads
        #pragma unroll
        for (int idx = tid; idx < BK * VECS; idx += 128) {
            const int r = idx / VECS;
            const int c = (idx % VECS) * 8;
            const int j = k0 + r;
            half *kd = Ks + r * SSTR + c;
            half *vd = Vs + r * SSTR + c;
            if (j < T) {
                cp_async_16(kd, qkv + (size_t)j * ST + D + h * HD + c);
                cp_async_16(vd, qkv + (size_t)j * ST + 2 * D + h * HD + c);
            } else {
                *(uint4 *)kd = make_uint4(0, 0, 0, 0);
                *(uint4 *)vd = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        if (q_base < T) {
            // S[16 x 32] = Q * K^T (pre-scaled by rsqrt(HD) * log2(e))
            float s[4][4];
            #pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                s[jt][0] = 0.0f; s[jt][1] = 0.0f; s[jt][2] = 0.0f; s[jt][3] = 0.0f;
                const int kr = jt * 8 + (lane & 7);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    const half *pb = Ks + kr * SSTR + dt * 16 + (((lane >> 3) & 1) * 8);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, pb);
                    mma_m16n8k16_f32_f16(
                        s[jt][0], s[jt][1], s[jt][2], s[jt][3],
                        q_frag[dt][0], q_frag[dt][1], q_frag[dt][2], q_frag[dt][3],
                        b0, b1);
                }
                const int col0 = k0 + jt * 8 + tid_in_grp * 2;
                if (col0 >= T) { s[jt][0] = -1e30f; s[jt][2] = -1e30f; }
                if (col0 + 1 >= T) { s[jt][1] = -1e30f; s[jt][3] = -1e30f; }
            }

            // Online softmax 100% in registers using single-op exp2f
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

            const float mn_lo = fmaxf(m_lo, mx_lo), corr_lo = exp2f(m_lo - mn_lo);
            const float mn_hi = fmaxf(m_hi, mx_hi), corr_hi = exp2f(m_hi - mn_hi);

            float p[4][4];
            float sum_lo = 0.0f, sum_hi = 0.0f;
            #pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                p[jt][0] = exp2f(s[jt][0] - mn_lo);
                p[jt][1] = exp2f(s[jt][1] - mn_lo);
                p[jt][2] = exp2f(s[jt][2] - mn_hi);
                p[jt][3] = exp2f(s[jt][3] - mn_hi);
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
// 7. Depthwise 1D Conv + SiLU (transposed weights [KS][C], tiled TW=4 along time for 4x weight & input reuse)
// =====================================================================================================================

extern "C" __global__ void dwconv_silu(
    const half *__restrict__ g,
    const float *__restrict__ w,
    const float *__restrict__ b,
    half *__restrict__ y,
    const RunState *__restrict__ st,
    int C, int KS)
{
    constexpr int TW = 4;
    const int T = st->encLen;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * TW;
    if (c >= C || t0 >= T) return;

    if (KS == 9) {
        constexpr int PAD = 4;
        const float bc = b[c];
        float wk[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) wk[k] = w[k * C + c];
        float win[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int s = t0 - PAD + i;
            win[i] = (s >= 0 && s < T) ? __half2float(g[(size_t)s * C + c]) : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < TW; ++u) {
            const int t = t0 + u;
            if (t >= T) break;
            const int s_in = t + PAD;
            const float newest = (s_in < T) ? __half2float(g[(size_t)s_in * C + c]) : 0.0f;
            float acc = bc;
            acc = fmaf(wk[0], win[0], acc);
            acc = fmaf(wk[1], win[1], acc);
            acc = fmaf(wk[2], win[2], acc);
            acc = fmaf(wk[3], win[3], acc);
            acc = fmaf(wk[4], win[4], acc);
            acc = fmaf(wk[5], win[5], acc);
            acc = fmaf(wk[6], win[6], acc);
            acc = fmaf(wk[7], win[7], acc);
            acc = fmaf(wk[8], newest, acc);
            y[(size_t)t * C + c] = __float2half(silu_f(acc));
            #pragma unroll
            for (int i = 0; i < 7; ++i) win[i] = win[i + 1];
            win[7] = newest;
        }
        return;
    }

    const int pad = KS >> 1;
    for (int u = 0; u < TW; ++u) {
        const int t = t0 + u;
        if (t >= T) break;
        float acc = b[c];
        for (int k = 0; k < KS; ++k) {
            const int s = t + k - pad;
            if (s >= 0 && s < T) acc = fmaf(w[k * C + c], __half2float(g[(size_t)s * C + c]), acc);
        }
        y[(size_t)t * C + c] = __float2half(silu_f(acc));
    }
}

// =====================================================================================================================
// 8. GPU Mel Spectrogram (512-pt Real FFT in registers + warp shuffle + sparse mel ranges) & Tiled Subsampler
// =====================================================================================================================

__device__ __forceinline__ float2 cmul_f2(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 cadd_f2(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 csub_f2(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 shfl_xor_f2(float2 v, int mask) {
    return make_float2(__shfl_xor_sync(0xffffffffu, v.x, mask), __shfl_xor_sync(0xffffffffu, v.y, mask));
}

// 512-point real FFT (256-pt complex DIF FFT in registers + warp shuffle) + sparse [k_start, k_end) mel filters.
// Grid: (ceil(T / 4), 1, 1), Block: 128 threads (4 warps = 4 frames per block).
extern "C" __global__ void mel_frames(
    const float *__restrict__ audio,
    const float *__restrict__ win,
    const float2 *__restrict__ tw,
    const float *__restrict__ F,
    const int2 *__restrict__ binRange,
    float *__restrict__ mel,
    const RunState *__restrict__ st,
    float preemph, float log_guard)
{
    constexpr int MF = 4, HOP = 160, NB = 257, SPAN = HOP * (MF - 1) + 400;
    const int T = st->T;
    const int f0 = blockIdx.x * MF;
    if (f0 >= T) return;
    const int n_samples = st->nSamples;

    __shared__ float xs[SPAN];
    __shared__ float2 Z[MF][256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s0 = f0 * HOP - 200;

    for (int i = tid; i < SPAN; i += MF * 32) {
        const int t = s0 + i;
        float v = 0.0f;
        if (t == 0) v = audio[0];
        else if (t > 0 && t < n_samples) v = audio[t] - preemph * audio[t - 1];
        xs[i] = v;
    }
    __syncthreads();

    float2 a[8];
    const int xoff = warp * HOP - 56;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int m = r * 32 + lane;
        const int i0 = 2 * m, i1 = i0 + 1;
        a[r] = make_float2(
            (i0 >= 56 && i0 < 456) ? (xs[xoff + i0] * win[i0 - 56]) : 0.0f,
            (i1 >= 56 && i1 < 456) ? (xs[xoff + i1] * win[i1 - 56]) : 0.0f);
    }

    // 256-point complex DIF FFT in registers + warp shuffle
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = r * 32 + lane;
        const float2 u = a[r], v = a[r + 4];
        a[r] = cadd_f2(u, v);
        a[r + 4] = cmul_f2(csub_f2(u, v), tw[2 * j]);
    }
    #pragma unroll
    for (int b = 0; b < 8; b += 4) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int j = r * 32 + lane;
            const float2 u = a[b + r], v = a[b + r + 2];
            a[b + r] = cadd_f2(u, v);
            a[b + r + 2] = cmul_f2(csub_f2(u, v), tw[4 * j]);
        }
    }
    #pragma unroll
    for (int b = 0; b < 8; b += 2) {
        const float2 u = a[b], v = a[b + 1];
        a[b] = cadd_f2(u, v);
        a[b + 1] = cmul_f2(csub_f2(u, v), tw[8 * lane]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float2 x = a[r];
        { const float2 o = shfl_xor_f2(x, 16); x = ((lane & 16) == 0) ? cadd_f2(x, o) : cmul_f2(csub_f2(o, x), tw[16 * (lane & 15)]); }
        { const float2 o = shfl_xor_f2(x, 8);  x = ((lane & 8) == 0)  ? cadd_f2(x, o) : cmul_f2(csub_f2(o, x), tw[32 * (lane & 7)]); }
        { const float2 o = shfl_xor_f2(x, 4);  x = ((lane & 4) == 0)  ? cadd_f2(x, o) : cmul_f2(csub_f2(o, x), tw[64 * (lane & 3)]); }
        { const float2 o = shfl_xor_f2(x, 2);  x = ((lane & 2) == 0)  ? cadd_f2(x, o) : cmul_f2(csub_f2(o, x), tw[128 * (lane & 1)]); }
        { const float2 o = shfl_xor_f2(x, 1);  x = ((lane & 1) == 0)  ? cadd_f2(x, o) : csub_f2(o, x); }
        Z[warp][__brev((uint32_t)(r * 32 + lane)) >> 24] = x;
    }
    __syncwarp();

    // Unpack 512-pt real FFT power spectrum [0..256]
    float plo[4], phi[4];
    float p128 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k = r * 32 + lane;
        if (k == 0) {
            const float2 z0 = Z[warp][0];
            const float p0 = z0.x + z0.y, p256 = z0.x - z0.y;
            plo[r] = p0 * p0;
            phi[r] = p256 * p256;
            const float2 z128 = Z[warp][128];
            p128 = z128.x * z128.x + z128.y * z128.y;
        } else {
            const float2 za = Z[warp][k], zb = Z[warp][256 - k];
            const float2 E = make_float2(0.5f * (za.x + zb.x), 0.5f * (za.y - zb.y));
            const float2 O = make_float2(0.5f * (za.y + zb.y), 0.5f * (zb.x - za.x));
            const float2 WO = cmul_f2(tw[k], O);
            const float2 Xk = cadd_f2(E, WO), Xmk = csub_f2(E, WO);
            plo[r] = Xk.x * Xk.x + Xk.y * Xk.y;
            phi[r] = Xmk.x * Xmk.x + Xmk.y * Xmk.y;
        }
    }
    __syncwarp();
    float *pw = (float *)Z[warp];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k = r * 32 + lane;
        pw[k] = plo[r];
        pw[256 - k] = phi[r];
    }
    if (lane == 0) pw[128] = p128;
    __syncwarp();

    const int f = f0 + warp;
    if (f >= T) return;

    // Sparse mel filterbank + log
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int b = lane + 32 * r;
        const int2 rng = binRange[b];
        float m = 0.0f;
        for (int k = rng.x; k < rng.y; ++k) m = fmaf(pw[k], F[b * NB + k], m);
        mel[(size_t)f * 128 + b] = logf(m + log_guard);
    }
}

// Coalesced per-bin mean & inv-std: 4 blocks of 256 threads (8 warps x 32 bins)
extern "C" __global__ void mel_stats(
    const float *__restrict__ mel,
    float2 *__restrict__ stats,
    const RunState *__restrict__ st,
    float eps)
{
    const int T = st->T;
    __shared__ float part[8][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int b = blockIdx.x * 32 + lane;

    float s = 0.0f;
    for (int t = warp; t < T; t += 8) s += mel[(size_t)t * 128 + b];
    part[warp][lane] = s;
    __syncthreads();
    if (warp == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) total += part[g][lane];
        part[0][lane] = total / (float)T;
    }
    __syncthreads();
    const float mean = part[0][lane];

    float v = 0.0f;
    for (int t = warp; t < T; t += 8) {
        float d = mel[(size_t)t * 128 + b] - mean;
        v = fmaf(d, d, v);
    }
    part[warp][lane] = v;
    __syncthreads();
    if (warp == 0) {
        float var = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) var += part[g][lane];
        stats[b] = make_float2(mean, 1.0f / (sqrtf(var / (float)(T - 1)) + eps));
    }
}

// First conv: 1 -> 256 channels + SiLU, transposed weights [9][256], shared 3x9 normalized patch, 4 freq outputs/thread.
// Grid: (1, 16, max_T1), Block: 256 threads.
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
    const int c = threadIdx.x;
    const int f0 = blockIdx.y * 4;
    const int t = blockIdx.z;
    const int fo = bins >> 1;
    if (t >= T1 || f0 >= fo) return;

    __shared__ float patch[3][9];
    if (c < 27) {
        const int dt = c / 9, df = c % 9;
        const int ti = 2 * t + dt - 1, fi = 2 * f0 + df - 1;
        float val = 0.0f;
        if (ti >= 0 && ti < T && fi >= 0 && fi < bins) {
            float2 s = stats[fi];
            val = (mel[(size_t)ti * bins + fi] - s.x) * s.y;
        }
        patch[dt][df] = val;
    }
    __syncthreads();
    if (c >= sub_ch) return;

    const float bc = b[c];
    float wk[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) wk[k] = w[k * sub_ch + c];

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int f = f0 + u;
        if (f >= fo) break;
        float acc = bc;
        #pragma unroll
        for (int dt = 0; dt < 3; ++dt) {
            #pragma unroll
            for (int df = 0; df < 3; ++df) {
                acc = fmaf(wk[dt * 3 + df], patch[dt][2 * u + df], acc);
            }
        }
        y[((size_t)t * fo + f) * sub_ch + c] = __float2half(silu_f(acc));
    }
}

// Depthwise 3x3 stride-2 conv, transposed weights [9][256], 4 freq outputs/thread.
// Grid: (1, (Fi/2)/4, max_To), Block: 256 threads.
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
    const int c = threadIdx.x;
    const int f0 = blockIdx.y * 4;
    const int t = blockIdx.z;
    const int Fo = Fi >> 1;
    if (c >= sub_ch || t >= To || f0 >= Fo) return;

    const float bc = b[c];
    float wk[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) wk[k] = w[k * sub_ch + c];
    float acc[4] = {bc, bc, bc, bc};

    #pragma unroll
    for (int dt = 0; dt < 3; ++dt) {
        const int ti = 2 * t + dt - 1;
        if (ti < 0 || ti >= Ti) continue;
        float row[9];
        #pragma unroll
        for (int df = 0; df < 9; ++df) {
            const int fi = 2 * f0 + df - 1;
            row[df] = (fi >= 0 && fi < Fi) ? __half2float(x[((size_t)ti * Fi + fi) * sub_ch + c]) : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc[u] = fmaf(wk[dt * 3 + 0], row[2 * u + 0], acc[u]);
            acc[u] = fmaf(wk[dt * 3 + 1], row[2 * u + 1], acc[u]);
            acc[u] = fmaf(wk[dt * 3 + 2], row[2 * u + 2], acc[u]);
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (f0 + u < Fo) y[((size_t)t * Fo + (f0 + u)) * sub_ch + c] = __float2half(acc[u]);
    }
}

// =====================================================================================================================
// 9. Decoder per-token kernels (zero-smem RoPE, head-first crossKV, exp2f + parallel softmax merge, fused argmax)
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

// Zero-shared-memory 128-wide head RMSNorm + RoPE: x[0] <-> x[2] and x[1] <-> x[3] live in the same lane!
__device__ __forceinline__ void norm_rope128(
    const half *v, const float *w, const float2 *cosSin,
    int pos, float eps, int lane, float *x)
{
    constexpr int HD = 128, PER = 4, HALF = 64;
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        x[i] = __half2float(v[lane + 32 * i]);
        ss = fmaf(x[i], x[i], ss);
    }
    const float r = rsqrtf(warp_sum(ss) / (float)HD + eps);
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        x[i] *= r * w[lane + 32 * i];
    }
    const float2 *cs = cosSin + (size_t)pos * HALF;
    const float2 cs0 = cs[lane];
    const float2 cs1 = cs[lane + 32];
    const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    x[0] = fmaf(x0, cs0.x, -x2 * cs0.y);
    x[1] = fmaf(x1, cs1.x, -x3 * cs1.y);
    x[2] = fmaf(x2, cs0.x,  x0 * cs0.y);
    x[3] = fmaf(x3, cs1.x,  x1 * cs1.y);
}

extern "C" __global__ void dec_prep(
    half *qkv, const float *qw, const float *kw, const float2 *cosSin,
    half *cacheK, half *cacheV, const RunState *st, float eps, int M, int heads, int kv_heads)
{
    if (st->done) return;
    constexpr int HD = 128, PER = 4;
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int pos = st->pos - (M - 1) + row;
    const int q_dim = heads * HD;
    const int kv_dim = kv_heads * HD;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const bool isQ = h < heads;
    half *base = qkv + (size_t)row * qkv_stride;
    half *v = base + (isQ ? h * HD : q_dim + (h - heads) * HD);
    float x[PER];
    norm_rope128(v, isQ ? qw : kw, cosSin, pos, eps, lane, x);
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

constexpr float ATTN_SCALE_LOG2 = 0.08838834764831844f * 1.4426950408889634f; // rsqrt(128) * log2(e)

template <int NSG>
__device__ __forceinline__ float attend_dec(
    const float *q, const half *K, const half *V, int stride, int nkeys,
    int tid, int lane, int warp, float *red,
    const half *k_last = nullptr, const half *v_last = nullptr)
{
    const float4 qv = *(const float4 *)(q + lane * 4);
    float m = -1e30f, l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j0 = warp * 4; j0 < nkeys; j0 += NSG * 4) {
        float s[4];
        float4 vv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = min(j0 + u, nkeys - 1);
            const half *k_src = (k_last && j == nkeys - 1) ? k_last : (K + (size_t)j * stride);
            const half *v_src = (v_last && j == nkeys - 1) ? v_last : (V + (size_t)j * stride);
            const uint2 kr = *(const uint2 *)(k_src + lane * 4);
            const uint2 vr = *(const uint2 *)(v_src + lane * 4);
            half2 kh0, kh1, vh0, vh1;
            *(uint32_t *)&kh0 = kr.x; *(uint32_t *)&kh1 = kr.y;
            *(uint32_t *)&vh0 = vr.x; *(uint32_t *)&vh1 = vr.y;
            float2 k0 = __half22float2(kh0), k1 = __half22float2(kh1);
            float2 v0 = __half22float2(vh0), v1 = __half22float2(vh1);
            s[u] = fmaf(k0.x, qv.x, fmaf(k0.y, qv.y, fmaf(k1.x, qv.z, k1.y * qv.w)));
            vv[u] = make_float4(v0.x, v0.y, v1.x, v1.y);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float ws = warp_sum(s[u]);
            s[u] = (j0 + u < nkeys) ? ws : -1e30f;
        }
        const float mn = fmaxf(m, fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])));
        const float corr = exp2f(m - mn);
        l *= corr;
        o.x *= corr; o.y *= corr; o.z *= corr; o.w *= corr;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float pk = exp2f(s[u] - mn);
            l += pk;
            o.x = fmaf(pk, vv[u].x, o.x);
            o.y = fmaf(pk, vv[u].y, o.y);
            o.z = fmaf(pk, vv[u].z, o.z);
            o.w = fmaf(pk, vv[u].w, o.w);
        }
        m = mn;
    }

    float *rm = red + NSG * 128;
    float *rl = rm + NSG;
    *(float4 *)(red + warp * 128 + lane * 4) = o;
    if (lane == 0) { rm[warp] = m; rl[warp] = l; }
    __syncthreads();
    if (warp == 0) {
        const float my_m = (lane < NSG) ? rm[lane] : -1e30f;
        const float my_l = (lane < NSG) ? rl[lane] : 0.0f;
        const float M = warp_max(my_m);
        const float w = (lane < NSG) ? exp2f(my_m - M) : 0.0f;
        const float L = warp_sum(w * my_l);
        if (lane < NSG) rm[lane] = w / L;
    }
    __syncthreads();
    if (tid >= 128) return 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < NSG; ++g) {
        acc = fmaf(rm[g], red[g * 128 + tid], acc);
    }
    return acc;
}

extern "C" __global__ void dec_self_attn(
    const half *qkv, const half *cacheK, const half *cacheV, half *out,
    const RunState *st, int M, int heads, int kv_heads)
{
    if (st->done) return;
    constexpr int HD = 128, NSG = 4;
    __shared__ float q[HD];
    __shared__ float red[NSG * (HD + 2)];
    const int h = blockIdx.x, row = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pos = st->pos - (M - 1) + row;
    const int q_dim = heads * HD;
    const int qkv_stride = q_dim + 2 * kv_heads * HD;
    if (tid < HD) q[tid] = __half2float(qkv[(size_t)row * qkv_stride + h * HD + tid]) * ATTN_SCALE_LOG2;
    __syncthreads();
    const int kvh = h / (heads / kv_heads);
    const float o = attend_dec<NSG>(q, cacheK + (size_t)kvh * st->maxLen * HD, cacheV + (size_t)kvh * st->maxLen * HD, HD, pos + 1, tid, lane, warp, red);
    if (tid < HD) out[(size_t)row * q_dim + h * HD + tid] = __float2half(o);
}

extern "C" __global__ void dec_self_attn_one(
    const half *qkv, const float *qw, const float *kw, const float2 *cosSin,
    half *cacheK, half *cacheV, const RunState *st, float eps, half *out, int heads, int kv_heads)
{
    if (st->done) return;
    constexpr int HD = 128, PER = 4, NSG = 8;
    __shared__ float q[HD];
    __shared__ half k_cur[HD], v_cur[HD];
    __shared__ float red[NSG * (HD + 2)];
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
        norm_rope128(qkv + h * HD, qw, cosSin, pos, eps, lane, x);
        #pragma unroll
        for (int i = 0; i < PER; ++i) q[lane + 32 * i] = x[i] * ATTN_SCALE_LOG2;
    } else if (warp == 1) {
        norm_rope128(qkv + q_dim + kvh * HD, kw, cosSin, pos, eps, lane, x);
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
    const float o = attend_dec<NSG>(q, ck, cv, HD, pos + 1, tid, lane, warp, red, k_cur, v_cur);
    if (tid < HD) out[h * HD + tid] = __float2half(o);
}

// Fused per-head RMSNorm of cross-attention K + transpose into head-first contiguous [L][2*H][maxT3][128].
// src: half [T3][L * 2 * H * 128] (output of merged cross.kv.w GEMM). Grid (bucket_T3, L) x (32 * H) threads.
extern "C" __global__ void cross_kv_norm_transpose(
    const half *__restrict__ src,
    const float *__restrict__ kn,
    half *__restrict__ dst,
    const RunState *__restrict__ st,
    int maxT3, int L, int H, float eps)
{
    constexpr int HD = 128;
    const int t = blockIdx.x;
    if (t >= st->encLen) return;
    const int l = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (l >= L || warp >= H) return;

    const size_t srcBase = ((size_t)t * L + l) * (size_t)(2 * H * HD);
    const uint2 kRaw = *(const uint2 *)(src + srcBase + warp * HD + lane * 4);
    const uint2 vRaw = *(const uint2 *)(src + srcBase + (H + warp) * HD + lane * 4);
    half2 kh0, kh1;
    *(uint32_t *)&kh0 = kRaw.x;
    *(uint32_t *)&kh1 = kRaw.y;
    float2 kf0 = __half22float2(kh0);
    float2 kf1 = __half22float2(kh1);
    float ss = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
    const float r = rsqrtf(warp_sum(ss) / (float)HD + eps);
    const float4 w = *(const float4 *)(kn + (size_t)l * HD + lane * 4);
    half2 ko0 = __floats2half2_rn(kf0.x * r * w.x, kf0.y * r * w.y);
    half2 ko1 = __floats2half2_rn(kf1.x * r * w.z, kf1.y * r * w.w);
    uint2 kOut;
    kOut.x = *(const uint32_t *)&ko0;
    kOut.y = *(const uint32_t *)&ko1;

    const size_t dstLayer = (size_t)l * 2 * H * maxT3 * HD;
    *(uint2 *)(dst + dstLayer + (size_t)warp * maxT3 * HD + (size_t)t * HD + lane * 4) = kOut;
    *(uint2 *)(dst + dstLayer + (size_t)(H + warp) * maxT3 * HD + (size_t)t * HD + lane * 4) = vRaw;
}

// Cross-attention over head-first contiguous kv: half [2 * H][maxT3][128], stride = 128!
extern "C" __global__ void dec_cross_attn(
    const half *qin, const float *qw, const half *kv, half *out,
    const RunState *st, float eps, int heads, int cross_kv_heads, int maxT3)
{
    if (st->done) return;
    constexpr int HD = 128, NSG = 8;
    __shared__ float4 q4[32];
    __shared__ float red[NSG * (HD + 2)];
    const int h = blockIdx.x, row = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int q_dim = heads * HD;
    if (warp == 0) {
        const uint2 qRaw = *(const uint2 *)(qin + (size_t)row * q_dim + h * HD + lane * 4);
        half2 qh0, qh1;
        *(uint32_t *)&qh0 = qRaw.x;
        *(uint32_t *)&qh1 = qRaw.y;
        float2 qf0 = __half22float2(qh0);
        float2 qf1 = __half22float2(qh1);
        float ss = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
        const float r = rsqrtf(warp_sum(ss) / (float)HD + eps) * ATTN_SCALE_LOG2;
        const float4 w = *(const float4 *)(qw + lane * 4);
        q4[lane] = make_float4(qf0.x * r * w.x, qf0.y * r * w.y, qf1.x * r * w.z, qf1.y * r * w.w);
    }
    __syncthreads();
    const int ckvh = h / (heads / cross_kv_heads);
    const int S = st->encLen;
    const half *kBase = kv + (size_t)ckvh * maxT3 * HD;
    const half *vBase = kv + (size_t)(cross_kv_heads + ckvh) * maxT3 * HD;
    const float o = attend_dec<NSG>((const float *)q4, kBase, vBase, HD, S, tid, lane, warp, red);
    if (tid < HD) out[(size_t)row * q_dim + h * HD + tid] = __float2half(o);
}

// Reduces partial ArgmaxPairs from lm_head (256 threads + vectorized float4 embedding copy)
extern "C" __global__ void dec_next(
    const ArgmaxPair *__restrict__ pairs,
    int *__restrict__ tokens,
    RunState *__restrict__ st,
    volatile int *__restrict__ host_done,
    int num_pairs, int DD,
    const half *__restrict__ E,
    float *__restrict__ x)
{
    if (st->done) return;
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ int next_tok, finished;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos = st->pos;

    float best = -3.402823466e+38f;
    int idx = 0x7FFFFFFF;
    for (int i = tid; i < num_pairs; i += 256) {
        const ArgmaxPair ap = pairs[i];
        if (ap.val > best || (ap.val == best && ap.idx < idx)) { best = ap.val; idx = ap.idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, off);
        const int oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
    __syncthreads();
    if (warp == 0) {
        best = (lane < 8) ? bv[lane] : -3.402823466e+38f;
        idx = (lane < 8) ? bi[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const int oi = __shfl_down_sync(0xffffffffu, idx, off);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (lane == 0) {
            tokens[pos + 1] = idx;
            next_tok = idx;
            finished = (idx == st->eos || pos + 2 >= st->maxLen) ? 1 : 0;
        }
    }
    __syncthreads();
    if (finished) {
        if (tid == 0) {
            st->done = 1;
            if (host_done) *host_done = 1;
        }
        return;
    }
    const int dd4 = DD >> 2;
    const uint2 *e4 = (const uint2 *)(E + (size_t)next_tok * DD);
    float4 *x4 = (float4 *)x;
    for (int d = tid; d < dd4; d += 256) {
        uint2 raw = e4[d];
        half2 h0, h1;
        *(uint32_t *)&h0 = raw.x;
        *(uint32_t *)&h1 = raw.y;
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        x4[d] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    if (tid == 0) st->pos = pos + 1;
}
