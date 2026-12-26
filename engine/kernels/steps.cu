// The small steps between the big multiplies: embedding, norms and the MLP's gate.
// All of these are written the straightforward way. x is [token][hidden].

#include "common.h"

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
// One block per token: unpack the token's row of the 4-bit embedding matrix. See four_bit.py for the format and to_strips()
// there for where each weight sits.
extern "C" __global__ void embed(const WeightStrip* table, const int* tokens, float* x, int hidden) {
    const int token = tokens[blockIdx.x], row = token % ROWS_STRIP;
    table += (size_t)(token / ROWS_STRIP) * (hidden / K_SB);
    x += (size_t)blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const WeightStrip& w = table[i / K_SB];
        const int at = i % K_SB, sub = at / 32, place = at % 32;
        const uint4& words = w.half[at / 128].q[at % 128 / 64][row / 16][row % 8 * 4 + place % 16 / 4];
        const unsigned char pair = ((const unsigned char*)&words)[(place / 16 * 2 + row % 16 / 8) * 4 + place % 4];
        x[i] = w.rest.d[row] * w.rest.ls[row][sub] * (sub % 2 ? pair >> 4 : pair & 15) - w.rest.dmin[row] * w.rest.lm[row][sub];
    }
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
