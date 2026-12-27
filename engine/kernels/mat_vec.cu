// Writing one token: y = W * x, with 4-bit weights and one column of activations.
//
// Every weight is read from VRAM once and used once, so memory bandwidth is the limit and the arithmetic only has to keep
// up. Activations stay in float32: there is no rounding step, and the tensor cores are not needed.
//
// One block handles one strip of 32 rows. Its 8 warps split the strip lengthwise: warp i takes every 8th super-block of
// 256 weights, starting at i. Each warp ends with a partial sum for all 32 rows, and the block adds the 8 of them up.

#include "common.h"

#define WARPS 8

__device__ __forceinline__ float byte_to_float(u32 v, int i) { return (float)((v >> (8 * i)) & 0xFF); }

// Four 4-bit weights, one per byte, times four activations.
__device__ __forceinline__ float dot4(u32 q, float4 x) {
    return byte_to_float(q, 0) * x.x + byte_to_float(q, 1) * x.y + byte_to_float(q, 2) * x.z + byte_to_float(q, 3) * x.w;
}

// What one warp adds to its strip: partial[warp][row] for 32 rows. `warp` is 0 to 7.
__device__ __forceinline__ void multiply_part(const WeightStrip* weights, const float* x, float* partial, int K, int warp) {
    const int lane = threadIdx.x % 32;
    // The strip layout gives each thread 4 rows, and 8 of every 32 weights in them: positions `first` to `first + 3`, and
    // the same 16 further on. The 4 threads with the same lane / 4 share the rows and cover all 32 positions.
    const int first = lane % 4 * 4;
    const int rows[4] = {lane / 4, lane / 4 + 8, lane / 4 + 16, lane / 4 + 24};
    float sum[4] = {};

    for (int sb = warp; sb < K / K_SB; sb += WARPS) {
        const WeightStrip& w = weights[sb];
        uint4 q[4][2];  // [64 weights][rows 0-15 or 16-31]
        float d[4], dmin[4];
        uint2 ls[4], lm[4];
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) q[g][tile] = w.half[g / 2].q[g % 2][tile][lane];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            d[r] = w.rest.d[rows[r]], dmin[r] = w.rest.dmin[rows[r]];
            ls[r] = *(const uint2*)w.rest.ls[rows[r]], lm[r] = *(const uint2*)w.rest.lm[rows[r]];
        }

        float scaled[4] = {}, minimums[4] = {};
#pragma unroll
        for (int b = 0; b < 8; ++b) {  // 32 weights share a scale
            const float* here = x + sb * K_SB + b * 32 + first;
            const float4 x0 = *(const float4*)here, x1 = *(const float4*)(here + 16);
            const float x_sum = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 both = q[b / 2][r / 2];
                const u32 q0 = (r % 2 ? both.y : both.x) >> (b % 2 * 4) & 0x0F0F0F0Fu;
                const u32 q1 = (r % 2 ? both.w : both.z) >> (b % 2 * 4) & 0x0F0F0F0Fu;
                scaled[r] += byte_to_float(b < 4 ? ls[r].x : ls[r].y, b % 4) * (dot4(q0, x0) + dot4(q1, x1));
                minimums[r] += byte_to_float(b < 4 ? lm[r].x : lm[r].y, b % 4) * x_sum;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) sum[r] += d[r] * scaled[r] - dmin[r] * minimums[r];
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float all = sum_over(sum[r], 4);
        if (lane % 4 == 0) partial[warp * 32 + rows[r]] = all;
    }
}

// The 8 parts of one row, added up.
__device__ __forceinline__ float total(const float* partial, int row) {
    float sum = 0;
    for (int i = 0; i < WARPS; ++i) sum += partial[i * 32 + row];
    return sum;
}

extern "C" __global__ void mat_vec(const WeightStrip* weights, const float* x, float* y, int K) {
    float* partial = (float*)shared_memory;  // [warp][row]
    multiply_part(weights + (size_t)blockIdx.x * (K / K_SB), x, partial, K, threadIdx.x / 32);
    __syncthreads();
    if (threadIdx.x < 32) y[blockIdx.x * ROWS_STRIP + threadIdx.x] = total(partial, threadIdx.x);
}

// ------------------------------------------------------------------------------------------------ with the steps around it
//
// Between two multiplies, a layer does x += y and out = x / rms(x) * scale. As a kernel of its own that is short, but the
// card's memory is almost idle while it runs. So the multiply before it does nearly all of it: it updates its 32 numbers of
// x and leaves x * scale, and their sum of squares, behind. Only 1 / rms(x) is missing, because that needs all of x. The next
// multiply works it out from the hidden / 32 sums. It is one factor for the whole vector, so it can wait until the end:
// W * (x * scale / rms) = W * (x * scale) / rms.

__device__ __forceinline__ float inverse_rms(const float* squares, int hidden, float eps) {
    float sum = 0;
    for (int i = threadIdx.x % 32; i < hidden / ROWS_STRIP; i += 32) sum += squares[i];
    return 1.0f / sqrtf(sum_over(sum, 32) / hidden + eps);
}

// x += W * in, then scaled = x * scale. `scale` belongs to the norm that comes next.
extern "C" __global__ void mat_vec_add(const WeightStrip* weights, const float* in, float* x, const float* scale, float* scaled, float* squares,
                                       int K) {
    float* partial = (float*)shared_memory;
    multiply_part(weights + (size_t)blockIdx.x * (K / K_SB), in, partial, K, threadIdx.x / 32);
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int row = blockIdx.x * ROWS_STRIP + threadIdx.x;
    const float now = x[row] + total(partial, threadIdx.x), sum = sum_over(now * now, 32);
    x[row] = now, scaled[row] = now * scale[row];
    if (threadIdx.x == 0) squares[blockIdx.x] = sum;
}

// y = W * scaled / rms(x)
extern "C" __global__ void norm_mat_vec(const WeightStrip* weights, const float* scaled, const float* squares, float* y, int K, float eps) {
    float* partial = (float*)shared_memory;
    multiply_part(weights + (size_t)blockIdx.x * (K / K_SB), scaled, partial, K, threadIdx.x / 32);
    __syncthreads();
    if (threadIdx.x < 32) y[blockIdx.x * ROWS_STRIP + threadIdx.x] = total(partial, threadIdx.x) * inverse_rms(squares, K, eps);
}

// Both halves of the MLP: y = silu(gate * v) * (up * v), with v = scaled / rms(x). The two matrices follow each other in
// memory, `rows` rows each. Warps 0-7 of a block compute a strip of `gate`, warps 8-15 the same strip of `up`.
extern "C" __global__ void norm_mat_vec_gated(const WeightStrip* weights, const float* scaled, const float* squares, float* y, int rows, int K,
                                              float eps) {
    float* partial = (float*)shared_memory;  // [gate or up][warp][row]
    const int warp = threadIdx.x / 32, part = warp / WARPS;
    const int strip = blockIdx.x + part * (rows / ROWS_STRIP);
    multiply_part(weights + (size_t)strip * (K / K_SB), scaled, partial + part * WARPS * 32, K, warp % WARPS);
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const float inv = inverse_rms(squares, K, eps);
    const float gate = total(partial, threadIdx.x) * inv, up = total(partial + WARPS * 32, threadIdx.x) * inv;
    y[blockIdx.x * ROWS_STRIP + threadIdx.x] = gate / (1.0f + expf(-gate)) * up;
}
