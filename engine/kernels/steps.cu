// The small steps between the big multiplies: embedding, norms and the MLP's gate.
// All of these are written the straightforward way. x is [token][hidden]. The last two are for many answers at once (many.py).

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
// Number i of a token's row in the 4-bit embedding matrix. See four_bit.py for the format and to_strips() there for where
// each weight sits.
__device__ __forceinline__ float embedded(const WeightStrip* table, int token, int i, int hidden) {
    const int row = token % ROWS_STRIP, at = i % K_SB, sub = at / 32, place = at % 32;
    const WeightStrip& w = table[(size_t)(token / ROWS_STRIP) * (hidden / K_SB) + i / K_SB];
    const uint4& words = w.half[at / 128].q[at % 128 / 64][row / 16][row % 8 * 4 + place % 16 / 4];
    const unsigned char pair = ((const unsigned char*)&words)[(place / 16 * 2 + row % 16 / 8) * 4 + place % 4];
    const RowScales s(w.rest.row[row]);
    const int scale = (sub < 4 ? s.ls.x : s.ls.y) >> sub % 4 * 8 & 63, minimum = (sub < 4 ? s.lm.x : s.lm.y) >> sub % 4 * 8 & 63;
    return s.d * scale * (sub % 2 ? pair >> 4 : pair & 15) - s.dmin * minimum;
}

// One block per token.
extern "C" __global__ void embed(const WeightStrip* table, const int* tokens, float* x, int hidden) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        x[(size_t)blockIdx.x * hidden + i] = embedded(table, tokens[blockIdx.x], i, hidden);
}

// For a single token. Leaves the same things behind as mat_vec_add in mat_vec.cu.
extern "C" __global__ void embed_one(const WeightStrip* table, const int* token, float* x, const float* scale, float* scaled, float* squares,
                                     int hidden) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = embedded(table, *token, i, hidden), sum = sum_over(v * v, 32);
        x[i] = v, scaled[i] = v * scale[i];
        if (i % 32 == 0) squares[i / 32] = sum;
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

// `add` and the next `rms_norm` in one go: x += y, then out = norm(x) * scale. One block per token.
extern "C" __global__ void add_norm(float* x, const float* y, const float* scale, float* out, int hidden, float eps) {
    const size_t row = (size_t)blockIdx.x * hidden;
    x += row, y += row, out += row;
    float squares = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = x[i] + y[i];
        x[i] = v, squares += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(squares, (float*)shared_memory) / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) out[i] = x[i] * inv * scale[i];
}

// The MLP's activation: gate = silu(gate) * up.
extern "C" __global__ void apply_gate(float* gate, const float* up, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) gate[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

// The same for a prompt whose tokens have their `gate` and `up` next to each other: gate_up is [token][gate, up][wide].
extern "C" __global__ void gate_prompt(const float* gate_up, float* out, int count, int wide) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, token = i / wide;
    if (token >= count) return;
    const float* gate = gate_up + (size_t)i + (size_t)token * wide;
    out[i] = gate[0] / (1.0f + expf(-gate[0])) * gate[wide];
}

extern "C" __global__ void add(float* x, const float* y, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) x[i] += y[i];
}

// Streams are all at the same position, and store_queries wants a row of 64 angles for each.
extern "C" __global__ void repeat_turn(const float2* turns, float2* out) {
    if (threadIdx.x < 64) out[blockIdx.x * 64 + threadIdx.x] = turns[threadIdx.x];
}

__device__ __forceinline__ u32 scramble(u32 x) {  // the finaliser of MurmurHash3
    x = (x ^ x >> 16) * 0x85EBCA6Bu;
    x = (x ^ x >> 13) * 0xC2B2AE35u;
    return x ^ x >> 16;
}

// Draw one token per stream from softmax(scores / temperature), or take the best one at temperature 0.
// Adding Gumbel noise, -log(-log(u)) with u uniform, to every score and taking the largest is an exact draw. Nothing has to
// be sorted or summed. One block per stream. `stride` is 0 for the first token, when all streams share one row of scores.
struct Best { float score; int token; };
__device__ __forceinline__ void keep_better(Best& a, Best b) { if (b.score > a.score || (b.score == a.score && b.token < a.token)) a = b; }

extern "C" __global__ void choose(const float* scores, int* tokens, int* history, int vocabulary, int stride, float temperature, int seed) {
    Best* shared = (Best*)shared_memory;
    const int stream = blockIdx.x;
    const u32 noise = scramble((u32)seed * 0x9E3779B9u + stream);
    scores += (size_t)stream * stride;
    Best best = {-3.4e38f, 0};
    for (int i = threadIdx.x; i < vocabulary; i += blockDim.x) {
        float v = scores[i];
        if (temperature > 0) {
            const float u = ((float)(scramble(noise ^ scramble(i + 1)) >> 9) + 0.5f) * 1.1920928955078125e-7f;  // 2^-23
            v = v / temperature - logf(-logf(u));
        }
        keep_better(best, {v, i});
    }
    for (int step = 16; step; step /= 2) {
        const int other = (threadIdx.x % 32) ^ step;
        const float score = shuffle(best.score, other);
        keep_better(best, {score, shuffle(best.token, other)});
    }
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x) return;
    for (int w = 1; w < blockDim.x / 32; ++w) keep_better(best, shared[w]);
    tokens[stream] = history[stream] = best.token;
}
