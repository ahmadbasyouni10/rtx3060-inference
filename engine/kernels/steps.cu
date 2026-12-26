// The small steps between the big multiplies: embedding, norms, the MLP's gate, and the scores at the end.
// All of these are written the straightforward way. x is [token][hidden].

#include "common.h"

// BF16 is the top half of a 32-bit float.
__device__ __forceinline__ float from_bf16(unsigned short v) { return __int_as_float((int)v << 16); }

// Sum over a whole block. `scratch` is one shared float per warp.
__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = sum_over(v, 32);
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    v = 0;
    for (int i = 0; i < blockDim.x / 32; ++i) v += scratch[i];
    __syncthreads();  // so the caller may use scratch again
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
