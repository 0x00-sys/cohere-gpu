// Optional CUDA 12.4+ conditional graph kernel (loaded only when cuGraphConditionalHandleCreate is available).
// Compiled into a separate tiny PTX so cohere_sm80.ptx / cohere_sm75.ptx stay compatible with older CUDA drivers.

#include <cuda_fp16.h>
typedef unsigned int uint32_t;

extern "C" __device__ void cudaGraphSetConditional(unsigned long long handle, unsigned int value);

struct RunState {
    int pos;
    int done;
    int promptLen;
    int maxLen;
    int eos;
    int encLen;
    int nSamples;
    int T;
    int T1;
    int T2;
    int pad0;
    int pad1;
};

struct ArgmaxPair {
    float val;
    int idx;
};

// Reduces partial ArgmaxPairs from lm_head, writes tokens[pos + 1], copies next embedding with float4,
// and clears the CUDA Graph WHILE conditional handle immediately upon EOS or maxLen (zero idle steps).
extern "C" __global__ void dec_next_cond(
    const ArgmaxPair *__restrict__ pairs,
    int *__restrict__ tokens,
    RunState *__restrict__ st,
    unsigned long long cond_handle,
    int num_pairs,
    int DD,
    const half *__restrict__ E,
    float *__restrict__ x)
{
    if (st->done) {
        if (threadIdx.x == 0) cudaGraphSetConditional(cond_handle, 0);
        return;
    }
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
        if (ap.val > best || (ap.val == best && ap.idx < idx)) {
            best = ap.val;
            idx = ap.idx;
        }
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
            cudaGraphSetConditional(cond_handle, 0);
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
