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

#define K_SB 256        // weights per ggml super-block
#define ROWS_STRIP 32   // rows per weight strip, two tensor core tiles

// Weights are stored in the order in which the threads of a warp consume them. four_bit.py's to_strips() writes this.
struct Scales {
    unsigned char ls[32][8];  // [row][sub-block]: 6-bit scale
    unsigned char lm[32][8];  // [row][sub-block]: 6-bit minimum
    float d[32], dmin[32];    // [row]: weight = d*ls*q - dmin*lm
};
// 32 rows x 256 weights.
struct WeightStrip {
    struct Half { uint4 q[2][2][32]; } half[2];  // [group of 64][tile][lane]: 4-bit weights, two per byte
    Scales rest;
};

static_assert(sizeof(WeightStrip) == 4864, "four_bit.py relies on this");
