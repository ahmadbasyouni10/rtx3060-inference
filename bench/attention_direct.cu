// Attention the direct way, as it was in piece 6. The baseline for Flash Attention, and not used by the engine any more.
// Queries are [token][head][128]. The KV cache is [head][position][128] in float32.

#include "common.h"

#define HEAD 128  // numbers per attention head

// Sum or maximum over a whole block. `scratch` is one shared float per warp.
__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = sum_over(v, 32);
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    v = 0;
    for (int i = 0; i < blockDim.x / 32; ++i) v += scratch[i];
    __syncthreads();  // so the caller may use scratch again
    return v;
}
__device__ __forceinline__ float block_max(float v, float* scratch) {
    v = max_over(v, 32);
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    for (int i = 0; i < blockDim.x / 32; ++i) v = fmaxf(v, scratch[i]);
    __syncthreads();
    return v;
}

// softmax(q K^T / sqrt(128)) V for one query, the direct way: all scores first, then the weighted sum of the values.
// One block of 128 threads per head and token. A token sees itself and the `start + token` positions before it.
struct AttentionShared {
    float scratch[4];
    float q[HEAD];
    float share[1];  // [position], as long as the text
};
extern "C" __global__ void attention_direct(const float* q, const float* keys, const float* values, float* out,
                                            int heads, int kv_heads, int head_stride, int start) {
    AttentionShared& s = *(AttentionShared*)shared_memory;
    const int token = blockIdx.x / heads, head = blockIdx.x % heads, visible = start + token + 1, me = threadIdx.x;
    const size_t cache = (size_t)(head / (heads / kv_heads)) * head_stride * HEAD;  // several query heads share one cache head
    keys += cache, values += cache;
    s.q[me] = q[(size_t)blockIdx.x * HEAD + me];
    __syncthreads();

    float best = -3.4e38f;
    for (int p = me; p < visible; p += HEAD) {  // each thread scores every 128th position
        float dot = 0;
        for (int i = 0; i < HEAD; i += 4) {
            const float4 k = *(const float4*)(keys + (size_t)p * HEAD + i);
            dot += s.q[i] * k.x + s.q[i + 1] * k.y + s.q[i + 2] * k.z + s.q[i + 3] * k.w;
        }
        s.share[p] = dot * 0.08838834764831845f;  // 1 / sqrt(128)
        best = fmaxf(best, s.share[p]);
    }
    best = block_max(best, s.scratch);

    float total = 0;
    for (int p = me; p < visible; p += HEAD) total += s.share[p] = expf(s.share[p] - best);
    total = block_sum(total, s.scratch);

    float sum = 0;  // now each thread produces one of the 128 output numbers
    for (int p = 0; p < visible; ++p) sum += s.share[p] * values[(size_t)p * HEAD + me];
    out[(size_t)blockIdx.x * HEAD + me] = sum / total;
}
