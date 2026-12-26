// 4-bit prefill kernels for the RTX 3060 (GA106, compute capability 8.6).
//
// Computes D = W * X, where W is a ggml Q4_K matrix and X holds one column of activations per prompt token.
// Two versions share one skeleton and differ in how the integer dot products are scaled:
//
//   mul_mat_i2f    as floats after every 32 weights, the same arithmetic as llama.cpp's Q4_K path.
//   mul_mat_super  as integers, going to float once per 128 weights. Coarser activation rounding.
//
// docs/5-prefill-kernel.md introduces the data layout and the reason for each kernel.

#include "common.h"

// ------------------------------------------------------------------------------------------------ data layout

#define COLS_STRIP 8    // columns per activation strip = width of one tensor core tile

// Everything is stored in the order in which the threads of a warp consume it, and split into halves of 128 weights,
// because the kernel fetches 128 at a time.

// 8 columns x 256 activations, one scale per 32 values (kernel i2f).
struct ActFine {
    struct Half {
        uint4 q[2][32];       // [group of 64][lane]: signed 8-bit activations
        float2 ds[4][8];      // [sub-block][column]: scale, scale * sum of the 32 integers
    } half[2];
    struct Rest {};           // nothing shared by the two halves
};

// 8 columns x 256 activations, one scale per 256 values (kernel super).
struct ActSuper {
    struct Half { uint4 q[2][32]; } half[2];
    struct Rest {
        u32 sums[32];         // [lane]: a 16x8 tile with the sums of 32 integers, split into low and high parts
        float d[8];           // [column]
    } rest;
};

static_assert(sizeof(ActFine) == 2560 && sizeof(ActSuper) == 2208, "the host relies on these");

// ------------------------------------------------------------------------------------------------ activations

// One block rounds one strip: 8 warps for 8 columns, and each thread takes 8 neighbouring values of the 256.
// x is [column][k], out is [column strip][super-block].

// 4 consecutive k values form one 32-bit word, this returns where the word lives in q.
template <typename Act>
__device__ __forceinline__ u32* act_word(Act& act, int col, int k) {
    const int step = (k % 64) / 16, lane = col * 4 + (k % 16) / 4;
    return (u32*)&act.half[k / 128].q[k % 128 / 64][lane] + step;
}

__device__ __forceinline__ u32 quantize4(float4 x, float inv, int& sum) {
    const int v[4] = {(int)rintf(x.x * inv), (int)rintf(x.y * inv), (int)rintf(x.z * inv), (int)rintf(x.w * inv)};
    sum += v[0] + v[1] + v[2] + v[3];
    return (v[0] & 0xFF) | (v[1] & 0xFF) << 8 | (v[2] & 0xFF) << 16 | (u32)v[3] << 24;
}

__device__ __forceinline__ float largest(float4 x) {
    return fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
}

template <typename Act>
__device__ __forceinline__ void write_out(const Act* shared, Act* global) {
    __syncthreads();
    if (threadIdx.x < sizeof(Act) / sizeof(uint4)) ((uint4*)global)[threadIdx.x] = ((const uint4*)shared)[threadIdx.x];
}

struct Values {
    float4 first, second;
    int sb, col, strip, k;
    __device__ __forceinline__ Values(const float* x, int K) {
        const int nsb = K / K_SB;
        sb = blockIdx.x % nsb, strip = blockIdx.x / nsb, col = threadIdx.x / 32, k = (threadIdx.x % 32) * 8;
        const float4* mine = (const float4*)(x + (size_t)(strip * COLS_STRIP + col) * K + sb * K_SB + k);
        first = mine[0], second = mine[1];
    }
};

extern "C" __global__ void quantize_fine(const float* x, ActFine* out, int K) {
    ActFine& s = *(ActFine*)shared_memory;
    const Values v(x, K);
    const float d = max_over(fmaxf(largest(v.first), largest(v.second)), 4) / 127.0f, inv = d > 0 ? 1.0f / d : 0.0f;
    int sum = 0;
    *act_word(s, v.col, v.k) = quantize4(v.first, inv, sum);
    *act_word(s, v.col, v.k + 4) = quantize4(v.second, inv, sum);
    sum = sum_over(sum, 4);
    if (threadIdx.x % 4 == 0) s.half[v.k / 128].ds[v.k % 128 / 32][v.col] = make_float2(d, d * sum);
    write_out(&s, out + (size_t)v.strip * (K / K_SB) + v.sb);
}

extern "C" __global__ void quantize_super(const float* x, ActSuper* out, int K) {
    ActSuper& s = *(ActSuper*)shared_memory;
    const Values v(x, K);
    const float d = max_over(fmaxf(largest(v.first), largest(v.second)), 32) / 127.0f, inv = d > 0 ? 1.0f / d : 0.0f;
    int sum = 0;
    *act_word(s, v.col, v.k) = quantize4(v.first, inv, sum);
    *act_word(s, v.col, v.k + 4) = quantize4(v.second, inv, sum);
    sum = sum_over(sum, 4);
    if (threadIdx.x % 4 == 0) {
        const int lo = ((sum + 64) & 127) - 64, hi = (sum - lo) / 128;  // sum = 128*hi + lo, both fit into 8 bits
        signed char* sums = (signed char*)&s.rest.sums[4 * v.col];
        sums[v.k / 32] = lo;
        sums[v.k / 32 + 8] = hi;
    }
    if (threadIdx.x % 32 == 0) s.rest.d[v.col] = d;
    write_out(&s, out + (size_t)v.strip * (K / K_SB) + v.sb);
}

// ------------------------------------------------------------------------------------------------ matrix multiply

// The part of the result that one CUDA block computes. Each warp owns 16 rows x `tiles` x 8 columns.
template <int row_strips_, int col_warps_, int tiles_>
struct Shape {
    static const int row_strips = row_strips_, col_warps = col_warps_, tiles = tiles_;
    static const int act_strips = col_warps * tiles, threads = row_strips * 2 * col_warps * 32;
};
// 128 rows x 128 columns with 16 warps. 16 warps x 32 threads x 128 registers is exactly the register memory of one SM, so
// one block fills an SM.
typedef Shape<4, 2, 8> Wide;
#define MAX_REGISTERS 128

// 12582912 = 1.5 * 2^23. A float of this size has a step of exactly 1, so for |n| < 2^22 the bit pattern
// 0x4B400000 + n IS the float 12582912 + n. Starting the tensor core's sum here makes it count in float.
#define MAGIC_BITS  0x4B400000
#define MAGIC_FLOAT 12582912.0f

__device__ __forceinline__ float undo_magic(int bits) { return __int_as_float(bits) - MAGIC_FLOAT; }
__device__ __forceinline__ int byte_of(uint2 v, int i) { return ((i < 4 ? v.x : v.y) >> (8 * (i % 4))) & 0xFF; }
__device__ __forceinline__ u32 low(u32 v)  { return v & 0x0F0F0F0Fu; }
__device__ __forceinline__ u32 high(u32 v) { return (v >> 4) & 0x0F0F0F0Fu; }

// Integer dot products of 16 rows x 8 columns over one sub-block of 32 weights: two tensor core instructions.
__device__ __forceinline__ void dot32(int (&c)[4], const uint4& a, const uint4& b, bool second) {
    c[0] = c[1] = c[2] = c[3] = 0;
    if (!second) {
        mma(c, low(a.x), low(a.y), b.x);
        mma(c, low(a.z), low(a.w), b.y);
    } else {
        mma(c, high(a.x), high(a.y), b.z);
        mma(c, high(a.z), high(a.w), b.w);
    }
}

// The scales a thread needs. It holds two rows of C: lane/4 and lane/4 + 8 of its 16-row tile.
struct WarpScales {
    uint2 ls[2], lm[2];
    float d[2], dmin[2];
    __device__ __forceinline__ WarpScales(const Scales& s, int tile, int lane) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const RowScales row(s.row[16 * tile + 8 * h + lane / 4]);
            ls[h] = row.ls, lm[h] = row.lm, d[h] = row.d, dmin[h] = row.dmin;
        }
    }
};

// 16 rows x 64 columns x 128 weights, scaled after every 32 weights as floats. half is 0 or 1.
template <int half, int TILES>
__device__ __forceinline__ void multiply(float (&sum)[TILES][4], const uint4 (&w)[2], const WarpScales& s,
                                         const ActFine::Half* act, const ActFine::Rest*, int lane) {
    float da[2][4], ma[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            da[h][b] = s.d[h] * byte_of(s.ls[h], 4 * half + b);
            ma[h][b] = s.dmin[h] * byte_of(s.lm[h], 4 * half + b);
        }
#pragma unroll
    for (int t = 0; t < TILES; ++t)
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint4 x = act[t].q[g][lane];
#pragma unroll
            for (int upper = 0; upper < 2; ++upper) {
                const int b = 2 * g + upper;
                const float2 ds[2] = {act[t].ds[b][2 * (lane % 4)], act[t].ds[b][2 * (lane % 4) + 1]};
                int c[4];
                dot32(c, w[g], x, upper);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum[t][l] += (float)c[l] * (da[l / 2][b] * ds[l % 2].x);
                    sum[t][l] -= ma[l / 2][b] * ds[l % 2].y;
                }
            }
        }
}

// The same piece, scaled as integers. The minimums of all 256 weights are handled together with the second half.
template <int half, int TILES>
__device__ __forceinline__ void multiply(float (&sum)[TILES][4], const uint4 (&w)[2], const WarpScales& s,
                                         const ActSuper::Half* act, const ActSuper::Rest* rest, int lane) {
    const bool left = lane % 4 < 2;  // columns 0-7 of A see the low parts of the sums, columns 8-15 the high parts
    const u32 m0 = lane % 2 ? s.lm[0].y : s.lm[0].x, m1 = lane % 2 ? s.lm[1].y : s.lm[1].x;
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
        int acc[4] = {};
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint4 x = act[t].q[g][lane];
#pragma unroll
            for (int upper = 0; upper < 2; ++upper) {
                int c[4];
                dot32(c, w[g], x, upper);
#pragma unroll
                for (int l = 0; l < 4; ++l) acc[l] += c[l] * byte_of(s.ls[l / 2], 4 * half + 2 * g + upper);
            }
        }
        const float d[2] = {rest[t].d[2 * (lane % 4)], rest[t].d[2 * (lane % 4) + 1]};
        float mins[4] = {};
        if constexpr (half == 1) {  // a tiny matrix multiply of its own: 8 values per row instead of 256
            const u32 sums = rest[t].sums[lane];
            int lo[4] = {MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS}, hi[4] = {};
            mma(lo, left ? m0 : 0, left ? m1 : 0, sums);
            mma(hi, left ? 0 : m0, left ? 0 : m1, sums);
#pragma unroll
            for (int l = 0; l < 4; ++l) mins[l] = s.dmin[l / 2] * undo_magic(hi[l] * 128 + lo[l]);
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) sum[t][l] += d[l % 2] * (s.d[l / 2] * (float)acc[l] - mins[l]);
    }
}

// Shared memory. Weights and activations arrive 128 at a time into three slots: one in use and two on their way.
// Scales and sums belong to 256 weights and have two slots.
template <typename Act, typename S>
struct Shared {
    struct { typename Act::Half act[S::act_strips]; WeightStrip::Half weights[S::row_strips]; } half[3];
    struct { typename Act::Rest act[S::act_strips]; Scales weights[S::row_strips]; } rest[2];
};

// One thread's share of a copy: `count` items that lie `stride` strips apart in VRAM, 16 bytes per thread at a time.
// Where a thread reads and writes only moves by whole steps, so the positions are worked out once.
template <typename Item, typename Strip, int threads>
struct Copy {
    static const int words = sizeof(Item) / sizeof(uint4);
    int item, word;
    const Strip* strip;
    __device__ __forceinline__ Copy() {}
    __device__ __forceinline__ Copy(const Strip* strips, int stride, int count, int turn) {
        const int i = threadIdx.x + turn * threads;
        item = i < count * words ? i / words : -1;
        word = i % words;
        strip = strips + (size_t)item * stride;
    }
    // `part` is where the item sits inside its strip.
    __device__ __forceinline__ void run(Item* shared, int sb, int part) const {
        if (item >= 0) copy_async((uint4*)&shared[item] + word, (const uint4*)((const char*)&strip[sb] + part) + word);
    }
};

template <typename Act, typename S>
struct Fetcher {
    typedef typename Act::Half Half;
    typedef typename Act::Rest Rest;
    // How often each thread has to copy 16 bytes until everything has been requested.
    static const int act_turns = (S::act_strips * sizeof(Half) / sizeof(uint4) + S::threads - 1) / S::threads;
    static const int weight_turns = (S::row_strips * sizeof(WeightStrip::Half) / sizeof(uint4) + S::threads - 1) / S::threads;
    static const bool has_rest = sizeof(Rest) >= sizeof(uint4);
    int nsb;
    Copy<Half, Act, S::threads> act_half[act_turns];
    Copy<Rest, Act, S::threads> act_rest;
    Copy<WeightStrip::Half, WeightStrip, S::threads> weight_half[weight_turns];
    Copy<Scales, WeightStrip, S::threads> weight_rest;

    __device__ __forceinline__ Fetcher(const WeightStrip* weights, const Act* act, int nsb) : nsb(nsb) {
#pragma unroll
        for (int i = 0; i < act_turns; ++i) act_half[i] = Copy<Half, Act, S::threads>(act, nsb, S::act_strips, i);
        if constexpr (has_rest) act_rest = Copy<Rest, Act, S::threads>(act, nsb, S::act_strips, 0);
#pragma unroll
        for (int i = 0; i < weight_turns; ++i) weight_half[i] = Copy<WeightStrip::Half, WeightStrip, S::threads>(weights, nsb, S::row_strips, i);
        weight_rest = Copy<Scales, WeightStrip, S::threads>(weights, nsb, S::row_strips, 0);
    }

    // Request 128 weights, half 0 or 1 of a super-block. slot is where they go.
    template <int half>
    __device__ __forceinline__ void run(Shared<Act, S>& shared, int slot, int sb) const {
        if (sb < nsb) {
            auto& to = shared.half[slot];
#pragma unroll
            for (int i = 0; i < act_turns; ++i) act_half[i].run(to.act, sb, half * sizeof(Half));
#pragma unroll
            for (int i = 0; i < weight_turns; ++i) weight_half[i].run(to.weights, sb, half * sizeof(WeightStrip::Half));
            if constexpr (half == 0) {
                if constexpr (has_rest) act_rest.run(shared.rest[sb % 2].act, sb, 2 * sizeof(Half));
                weight_rest.run(shared.rest[sb % 2].weights, sb, 2 * sizeof(WeightStrip::Half));
            }
        }
        copy_commit();
    }
};

// Whether blocks that share weights are handed out one after another. Timed both ways: columns first is 1 to 4% faster.
#ifndef COLUMNS_FIRST
#define COLUMNS_FIRST 1
#endif

template <int half, int TILES, typename Now, typename Rest>
__device__ __forceinline__ void step(float (&sum)[TILES][4], const Now& now, const Rest& rest, const WarpScales& scales,
                                     int row_warp, int first_tile, int lane) {
    const WeightStrip::Half& strip = now.weights[row_warp / 2];
    const uint4 w[2] = {strip.q[0][row_warp % 2][lane], strip.q[1][row_warp % 2][lane]};
    multiply<half>(sum, w, scales, now.act + first_tile, rest.act + first_tile, lane);
}

// weights is [row strip][super-block], act is [column strip][super-block], dst is [column][row].
// M and N must be multiples of the block's rows and columns. The host pads.
template <typename S, typename Act>
__device__ __forceinline__ void mul_mat(const WeightStrip* weights, const Act* act, float* dst, int M, int N, int K) {
    Shared<Act, S>& shared = *(Shared<Act, S>*)shared_memory;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nsb = K / K_SB;
    const int row_warp = warp / S::col_warps, tile = row_warp % 2, first_tile = warp % S::col_warps * S::tiles;
    const int row_blocks = M / (ROWS_STRIP * S::row_strips), col_blocks = N / (COLS_STRIP * S::act_strips);
    const int row_strip = (COLUMNS_FIRST ? blockIdx.x / col_blocks : blockIdx.x % row_blocks) * S::row_strips;
    const int col_strip = (COLUMNS_FIRST ? blockIdx.x % col_blocks : blockIdx.x / row_blocks) * S::act_strips;
    weights += (size_t)row_strip * nsb;
    act += (size_t)col_strip * nsb;

    float sum[S::tiles][4] = {};
    const Fetcher<Act, S> fetch(weights, act, nsb);
    fetch.template run<0>(shared, 0, 0);
    fetch.template run<1>(shared, 1, 0);

    // A step is 128 weights. The barrier at its start does two jobs: everybody's copies for this step have landed, and
    // everybody is done with the slot of the previous step, so the step after next can go there.
    int slot = 0;
    for (int sb = 0; sb < nsb; ++sb) {
        copy_wait<1>();
        __syncthreads();
        fetch.template run<0>(shared, slot == 0 ? 2 : slot - 1, sb + 1);
        const auto& rest = shared.rest[sb % 2];
        const WarpScales scales(rest.weights[row_warp / 2], tile, lane);
        step<0>(sum, shared.half[slot], rest, scales, row_warp, first_tile, lane);
        slot = slot == 2 ? 0 : slot + 1;

        copy_wait<1>();
        __syncthreads();
        fetch.template run<1>(shared, slot == 0 ? 2 : slot - 1, sb + 1);
        step<1>(sum, shared.half[slot], rest, scales, row_warp, first_tile, lane);
        slot = slot == 2 ? 0 : slot + 1;
    }

#pragma unroll
    for (int t = 0; t < S::tiles; ++t)
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int row = row_strip * ROWS_STRIP + row_warp * 16 + 8 * (l / 2) + lane / 4;
            const int col = (col_strip + first_tile + t) * COLS_STRIP + 2 * (lane % 4) + l % 2;
            dst[(size_t)col * M + row] = sum[t][l];
        }
}

extern "C" __global__ __maxnreg__(MAX_REGISTERS) void mul_mat_i2f(const WeightStrip* w, const ActFine* x, float* dst, int M, int N, int K) {
    mul_mat<Wide>(w, x, dst, M, N, K);
}
extern "C" __global__ __maxnreg__(MAX_REGISTERS) void mul_mat_super(const WeightStrip* w, const ActSuper* x, float* dst, int M, int N, int K) {
    mul_mat<Wide>(w, x, dst, M, N, K);
}

// Smaller blocks of 32 columns, for the few vectors of one step of many answers. Several of them share an SM.
extern "C" __global__ __maxnreg__(MAX_REGISTERS) void mul_mat_narrow(const WeightStrip* w, const ActSuper* x, float* dst, int M, int N, int K) {
    if (blockDim.x == 256) mul_mat<Shape<4, 1, 4>>(w, x, dst, M, N, K);
    if (blockDim.x == 128) mul_mat<Shape<2, 1, 4>>(w, x, dst, M, N, K);
    if (blockDim.x == 64) mul_mat<Shape<1, 1, 4>>(w, x, dst, M, N, K);
}

// engine/prefill.py launches the kernels with these numbers.
static_assert(sizeof(Shared<ActFine, Wide>) == 90144 && sizeof(Shared<ActSuper, Wide>) == 82944, "update engine/prefill.py");
static_assert(sizeof(Shared<ActSuper, Shape<4, 1, 4>>) == 42240 && sizeof(Shared<ActSuper, Shape<2, 1, 4>>) == 27904 &&
              sizeof(Shared<ActSuper, Shape<1, 1, 4>>) == 20736, "update engine/prefill.py");
