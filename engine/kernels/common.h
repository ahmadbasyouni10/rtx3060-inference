// What the kernels share: a few GPU instructions, and how 4-bit weights are laid out in memory.
#pragma once

#ifndef EMULATE  // tests/emulator supplies CPU versions of this section
typedef unsigned int u32;

// Tensor core: C[16x8] += A[16x16] * B[16x8], signed 8-bit in, 32-bit out. All 32 threads of a warp take part.
// Thread `lane` holds (see "mma" in the PTX manual):
//   a0: A[lane/4    ][4*(lane%4) .. +3]     c[0], c[1]: C[lane/4    ][2*(lane%4) + 0, 1]
//   a1: A[lane/4 + 8][4*(lane%4) .. +3]     c[2], c[3]: C[lane/4 + 8][2*(lane%4) + 0, 1]
//   b:  B[4*(lane%4) .. +3][lane/4]
__device__ __forceinline__ void mma(int (&c)[4], u32 a0, u32 a1, u32 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
// The same in floating point: C[16x8] += A[16x16] * B[16x8], FP16 in, FP32 out. c is spread as above. Each word of a and b
// holds two numbers, `i` is 0 or 1:
//   a.x: A[lane/4    ][2*(lane%4) + i]     a.z: A[lane/4    ][2*(lane%4) + 8 + i]     b0: B[2*(lane%4) + i    ][lane/4]
//   a.y: A[lane/4 + 8][2*(lane%4) + i]     a.w: A[lane/4 + 8][2*(lane%4) + 8 + i]     b1: B[2*(lane%4) + 8 + i][lane/4]
__device__ __forceinline__ void mma(float (&c)[4], const uint4& a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float from_half(unsigned short v) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}
__device__ __forceinline__ unsigned short to_half(float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}
// Copies 16 bytes from VRAM to shared memory without waiting for the data to arrive.
__device__ __forceinline__ void copy_async(uint4* shared, const uint4* global) {
    u32 s = (u32)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(global) : "memory");
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// Wait until at most `newest` of this thread's committed groups are still on their way.
template <int newest>
__device__ __forceinline__ void copy_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(newest) : "memory"); }
__device__ __forceinline__ float shuffle(float v, int lane) { return __shfl_sync(0xFFFFFFFFu, v, lane); }
__device__ __forceinline__ int shuffle(int v, int lane) { return __shfl_sync(0xFFFFFFFFu, v, lane); }
extern __shared__ uint4 shared_memory[];  // sized by the host when it launches a kernel
#endif

// Sum or maximum over groups of `lanes` neighbouring threads of a warp (a power of two). Every thread gets the result.
template <typename T>
__device__ __forceinline__ T sum_over(T v, int lanes) {
    for (int step = lanes / 2; step; step /= 2) v += shuffle(v, (threadIdx.x % 32) ^ step);
    return v;
}
__device__ __forceinline__ float max_over(float v, int lanes) {
    for (int step = lanes / 2; step; step /= 2) v = fmaxf(v, shuffle(v, (threadIdx.x % 32) ^ step));
    return v;
}

// Two FP16 numbers in one word, the form in which the tensor cores take them.
__device__ __forceinline__ u32 two_halves(float first, float second) { return to_half(first) | (u32)to_half(second) << 16; }

#define K_SB 256        // weights per ggml super-block
#define ROWS_STRIP 32   // rows per weight strip, two tensor core tiles

// Weights are stored in the order in which the threads of a warp consume them. four_bit.py's to_strips() writes this.
// Each row has 8 scales ls, 8 minimums lm, d and dmin: weight = d*ls*q - dmin*lm. They fit into 16 bytes, one load:
//   x, y, z: 24 bits each with ls[0-3], ls[4-7] and lm[0-3], 6 bits per number. Their top bytes together hold lm[4-7]
//   w:       d and dmin in FP16
struct Scales { uint4 row[32]; };
// 32 rows x 256 weights.
struct WeightStrip {
    struct Half { uint4 q[2][2][32]; } half[2];  // [group of 64][tile][lane]: 4-bit weights, two per byte
    Scales rest;
};

static_assert(sizeof(WeightStrip) == 4608, "four_bit.py relies on this");

// Four 6-bit numbers from the low 24 bits, one per byte.
__device__ __forceinline__ u32 spread(u32 v) {
    return (v & 0x3Fu) | (v << 2 & 0x3F00u) | (v << 4 & 0x3F0000u) | (v << 6 & 0x3F000000u);
}
// The scales of one row, ready to use. ls and lm have one number per byte.
struct RowScales {
    uint2 ls, lm;
    float d, dmin;
    __device__ __forceinline__ RowScales() {}
    __device__ __forceinline__ RowScales(const uint4& v) {
        ls.x = spread(v.x), ls.y = spread(v.y), lm.x = spread(v.z);
        lm.y = spread(v.x >> 24 | v.y >> 24 << 8 | v.z >> 24 << 16);
        d = from_half(v.w & 0xFFFF), dmin = from_half(v.w >> 16);
    }
};

// Many answers (engine/many.py): what changes from step to step. Kernels in a graph can't get new arguments, so they read it here.
struct Now {
    int prompt, length;  // tokens in the shared prompt, and tokens each stream has read after it
    int seed;
    float temperature;
};
