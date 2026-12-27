// Everything in the model except the big matrix multiplies: embedding, norms, position, attention, and the MLP's gate.
//
// All of these are written the straightforward way, as a correct starting point.
//
// x is [token][hidden]. Queries are [token][head][128]. The KV cache is [head][position][128].

#include "common.h"

#define HEAD 128  // numbers per attention head

// BF16 is the top half of a 32-bit float.
__device__ __forceinline__ float from_bf16(unsigned short v) { return __int_as_float((int)v << 16); }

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

// One block per token: copy the token's row out of the embedding table.
extern "C" __global__ void embed(const unsigned short* table, const int* tokens, float* x, int hidden) {
    const int token = tokens[blockIdx.x];
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) x[(size_t)blockIdx.x * hidden + i] = from_bf16(table[(size_t)token * hidden + i]);
}

// One block per token: rescale the row to a root mean square of 1, then by the learned scale.
extern "C" __global__ void rms_norm(const float* x, const float* scale, float* out, int hidden, float eps) {
    x += (size_t)blockIdx.x * hidden, out += (size_t)blockIdx.x * hidden;
    float squares = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) squares += x[i] * x[i];
    const float inv = 1.0f / sqrtf(block_sum(squares, (float*)shared_memory) / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) out[i] = x[i] * inv * scale[i];
}

// Queries and keys: normalise each head's 128 numbers, then rotate them by the token's position (RoPE).
// Number i and number i + 64 are one point in the plane, and `turns` holds the cosine and sine of its angle.
// One warp per head and token. The result goes to out[head * head_stride + token * token_stride].
extern "C" __global__ void norm_rotate(const float* x, const float* scale, const float2* turns, float* out,
                                       int count, int heads, int head_stride, int token_stride, float eps) {
    const int item = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, token = item / heads, head = item % heads;
    if (token >= count) return;
    const int i = threadIdx.x % 32 * 2;  // each thread has two points: i and i + 1
    x += (size_t)item * HEAD;
    out += ((size_t)head * head_stride + (size_t)token * token_stride) * HEAD;
    float a[2] = {x[i], x[i + 1]}, b[2] = {x[i + 64], x[i + 65]};
    const float inv = 1.0f / sqrtf(sum_over(a[0] * a[0] + a[1] * a[1] + b[0] * b[0] + b[1] * b[1], 32) / HEAD + eps);
    for (int j = 0; j < 2; ++j) {
        const float2 turn = turns[token * (HEAD / 2) + i + j];
        a[j] *= inv * scale[i + j], b[j] *= inv * scale[i + j + 64];
        out[i + j] = a[j] * turn.x - b[j] * turn.y;
        out[i + j + 64] = a[j] * turn.y + b[j] * turn.x;
    }
}

// Values go into the cache unchanged. One warp per head and token.
extern "C" __global__ void store_values(const float* x, float* cache, int count, int heads, int head_stride) {
    const int item = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, token = item / heads, head = item % heads;
    if (token >= count) return;
    const int i = threadIdx.x % 32;
    ((float4*)(cache + ((size_t)head * head_stride + token) * HEAD))[i] = ((const float4*)(x + (size_t)item * HEAD))[i];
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

// The MLP's activation: gate = silu(gate) * up.
extern "C" __global__ void apply_gate(float* gate, const float* up, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) gate[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

extern "C" __global__ void add(float* x, const float* y, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) x[i] += y[i];
}

// One score per vocabulary entry: the embedding table, in BF16, times the last token's vector. One warp per row.
extern "C" __global__ void score(const unsigned short* table, const float* x, float* out, int rows, int hidden) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    table += (size_t)row * hidden;
    float sum = 0;
    for (int i = threadIdx.x % 32 * 4; i < hidden; i += 128) {
        const ushort4 w = *(const ushort4*)(table + i);
        const float4 v = *(const float4*)(x + i);
        sum += from_bf16(w.x) * v.x + from_bf16(w.y) * v.y + from_bf16(w.z) * v.z + from_bf16(w.w) * v.w;
    }
    sum = sum_over(sum, 32);
    if (threadIdx.x % 32 == 0) out[row] = sum;
}
