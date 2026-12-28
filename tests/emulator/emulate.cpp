// Runs the real kernel source on a CPU, one block at a time, so its arithmetic can be checked without a GPU.
// Every CUDA thread is a coroutine. __syncthreads and mma make a thread wait for its block or its warp.
// This checks data layout and results. It says nothing about speed.
#include <ucontext.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#define EMULATE
#define __device__
#define __global__
#define __shared__
#define __constant__ const
#define __maxnreg__(n)
#define __forceinline__ inline
typedef uint32_t u32;
struct uint2 { u32 x, y; };
struct alignas(16) uint4 { u32 x, y, z, w; };
struct float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static float2 make_float2(float x, float y) { return {x, y}; }
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static int min(int a, int b) { return a < b ? a : b; }
struct Dim { int x; };
static Dim threadIdx, blockIdx, blockDim;
static float __int_as_float(int v) { float f; memcpy(&f, &v, 4); return f; }

struct Thread { ucontext_t context; std::vector<char> stack; bool done; int waiting; };
static std::vector<Thread> threads;
static ucontext_t scheduler;
static int current;
enum { READY, BLOCK, WARP };
static u32 offered[1024], swapped[1024];  // for shuffle: what each thread offers, and what its warp offered last time
struct Operands { void* c; u32 a0, a1, b; uint4 a; u32 b1; bool real; };
static Operands operands[1024];
alignas(16) static char arena[128 * 1024];
static uint4* shared_memory = (uint4*)arena;
static int shared_size;
static bool overflow;

static void wait(int what) {
    const int me = current;
    threads[me].waiting = what;
    swapcontext(&threads[me].context, &scheduler);
}
static void __syncthreads() { wait(BLOCK); }
static void mma(int (&c)[4], u32 a0, u32 a1, u32 b) {
    operands[current] = {c, a0, a1, b};
    wait(WARP);
}
static void mma(float (&c)[4], const uint4& a, u32 b0, u32 b1) {
    operands[current] = {c, 0, 0, b0, a, b1, true};
    wait(WARP);
}
static float from_half(unsigned short v) { _Float16 h; memcpy(&h, &v, 2); return h; }
static unsigned short to_half(float v) { const _Float16 h = (_Float16)v; unsigned short bits; memcpy(&bits, &h, 2); return bits; }
// `swapped` changes only when the whole warp waits again, so every thread can still read its partner's value.
template <typename T>
static T shuffle(T v, int lane) {
    const int me = current;
    memcpy(&offered[me], &v, 4);
    operands[me].c = nullptr;
    wait(WARP);
    memcpy(&v, &swapped[me - me % 32 + lane], 4);
    return v;
}
// Copies land as late as the rules allow: when their thread waits for them. Reading too early gives a wrong answer.
static std::vector<std::vector<std::pair<uint4*, const uint4*>>> copies[1024];
static void copy_async(uint4* shared, const uint4* global) {
    if ((char*)shared < arena || (char*)(shared + 1) > arena + sizeof arena) { puts("shared memory overflow"); exit(1); }
    memset(shared, 0xAB, 16);
    copies[current].back().push_back({shared, global});
}
static void copy_commit() { copies[current].emplace_back(); }
template <int newest>
static void copy_wait() {
    auto& groups = copies[current];  // the last group is the one still being filled
    while (groups.size() > newest + 1) {
        for (auto& c : groups.front()) *c.first = *c.second;
        groups.erase(groups.begin());
    }
}

static void tensor_core_fp16(int warp) {
    float A[16][16], B[16][8];
    for (int lane = 0; lane < 32; ++lane) {
        const Operands& o = operands[warp * 32 + lane];
        const u32 a[4] = {o.a.x, o.a.y, o.a.z, o.a.w}, b[2] = {o.b, o.b1};
        for (int i = 0; i < 2; ++i) {
            const int at = 2 * (lane % 4) + i;
            for (int w = 0; w < 4; ++w) A[lane / 4 + w % 2 * 8][at + w / 2 * 8] = from_half(a[w] >> (16 * i));
            for (int w = 0; w < 2; ++w) B[at + w * 8][lane / 4] = from_half(b[w] >> (16 * i));
        }
    }
    for (int lane = 0; lane < 32; ++lane)
        for (int l = 0; l < 4; ++l) {
            float dot = 0;
            for (int k = 0; k < 16; ++k) dot += A[lane / 4 + 8 * (l / 2)][k] * B[k][2 * (lane % 4) + l % 2];
            ((float*)operands[warp * 32 + lane].c)[l] += dot;
        }
}

// The integer layout follows the PTX manual and matches tile<16,8> and tile<8,8> in llama.cpp's mma.cuh.
static void tensor_core(int warp) {
    if (!operands[warp * 32].c) {  // a shuffle: publish what the warp offered
        for (int i = 0; i < 32; ++i) swapped[warp * 32 + i] = offered[warp * 32 + i];
        return;
    }
    if (operands[warp * 32].real) return tensor_core_fp16(warp);
    int8_t A[16][16], B[16][8];
    for (int lane = 0; lane < 32; ++lane) {
        const Operands& o = operands[warp * 32 + lane];
        for (int i = 0; i < 4; ++i) {
            A[lane / 4][4 * (lane % 4) + i] = (int8_t)(o.a0 >> (8 * i));
            A[lane / 4 + 8][4 * (lane % 4) + i] = (int8_t)(o.a1 >> (8 * i));
            B[4 * (lane % 4) + i][lane / 4] = (int8_t)(o.b >> (8 * i));
        }
    }
    for (int lane = 0; lane < 32; ++lane)
        for (int l = 0; l < 4; ++l) {
            const int row = lane / 4 + 8 * (l / 2), col = 2 * (lane % 4) + l % 2;
            int dot = 0;
            for (int k = 0; k < 16; ++k) dot += A[row][k] * B[k][col];
            ((int*)operands[warp * 32 + lane].c)[l] += dot;
        }
}

#include "../../engine/kernels/prefill.cu"
#include "../../engine/kernels/mat_vec.cu"
#include "../../engine/kernels/steps.cu"
#undef WARPS
#include "../../engine/kernels/attention.cu"

static std::function<void()> body;
static void entry() { body(); threads[current].done = true; swapcontext(&threads[current].context, &scheduler); }

static void run(int blocks, int size, std::function<void()> kernel) {
    body = kernel;
    blockDim.x = size;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
        memset(arena, 0xAB, sizeof arena);
        threads.resize(size);
        for (int i = 0; i < size; ++i) copies[i].assign(1, {});
        for (Thread& t : threads) {
            t.stack.resize(128 * 1024); t.done = false; t.waiting = READY;
            getcontext(&t.context);
            t.context.uc_stack.ss_sp = t.stack.data(); t.context.uc_stack.ss_size = t.stack.size(); t.context.uc_link = nullptr;
            makecontext(&t.context, entry, 0);
        }
        for (int live = size; live;) {
            for (current = 0; current < size; ++current)
                if (!threads[current].done && threads[current].waiting == READY) {
                    threadIdx.x = current;
                    swapcontext(&scheduler, &threads[current].context);
                    live -= threads[current].done;
                }
            bool any = false;
            for (int w = 0; w < size / 32; ++w) {
                int n = 0;
                for (int i = 0; i < 32; ++i) n += !threads[w * 32 + i].done && threads[w * 32 + i].waiting == WARP;
                if (n == 32) { tensor_core(w); any = true; for (int i = 0; i < 32; ++i) threads[w * 32 + i].waiting = READY; }
            }
            int n = 0;
            for (Thread& t : threads) n += !t.done && t.waiting == BLOCK;
            if (n == size) { any = true; for (Thread& t : threads) t.waiting = READY; }
            if (live && !any) { puts("deadlock"); exit(1); }
        }
        for (size_t i = shared_size; i < sizeof arena; ++i) overflow |= arena[i] != (char)0xAB;
    }
}

// Calls a kernel with the same packed arguments that cuLaunchKernel takes.
template <typename... A, size_t... I>
static std::function<void()> prepare(void (*kernel)(A...), void** args, std::index_sequence<I...>) {
    return [=] { kernel(*(std::remove_const_t<A>*)args[I]...); };
}
template <typename... A>
static std::function<void()> prepare(void (*kernel)(A...), void** args) { return prepare(kernel, args, std::index_sequence_for<A...>()); }

// Returns 0, or 1 for an unknown kernel, or 2 if a kernel touched more shared memory than it was given.
extern "C" int emulate(const char* name, int blocks, int threads, int shared, void** args) {
    shared_size = shared;
    overflow = false;
    const std::string n = name;
#define KERNEL(k) if (n == #k) { run(blocks, threads, prepare(k, args)); return overflow ? 2 : 0; }
    KERNEL(quantize_fine) KERNEL(quantize_super) KERNEL(mul_mat_i2f) KERNEL(mul_mat_super) KERNEL(mul_mat_narrow)
    KERNEL(mat_vec) KERNEL(add_norm) KERNEL(gate_prompt) KERNEL(store_prompt) KERNEL(attention_prompt) KERNEL(embed_one) KERNEL(mat_vec_add) KERNEL(norm_mat_vec) KERNEL(norm_mat_vec_gated) KERNEL(attention_step) KERNEL(embed) KERNEL(rms_norm)
    KERNEL(add)
    KERNEL(store_queries) KERNEL(store_keys) KERNEL(store_values)
    KERNEL(attention_many) KERNEL(attention_one) KERNEL(attention_own) KERNEL(attention_shared) KERNEL(attention_merge)
    KERNEL(store_streams) KERNEL(next_token) KERNEL(choose)
    return 1;
}
