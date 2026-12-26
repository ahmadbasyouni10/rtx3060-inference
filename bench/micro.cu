// How many of each instruction can this GPU really finish per second?
// Every thread runs 8 independent chains, so the hardware always has something ready to issue.
typedef unsigned int u32;
#define CHAINS 8
#define UNROLL 32

template <typename Op, typename T>
__device__ __forceinline__ void run(Op op, T* out, int iterations, T seed) {
    T v[CHAINS];
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) v[c] = seed + (T)(threadIdx.x + c);
    for (int i = 0; i < iterations; ++i)
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
#pragma unroll
            for (int c = 0; c < CHAINS; ++c) v[c] = op(v[c]);
    T all = v[0];
#pragma unroll
    for (int c = 1; c < CHAINS; ++c) all += v[c];
    out[blockIdx.x * blockDim.x + threadIdx.x] = all;
}

struct Convert { __device__ __forceinline__ int operator()(int x) const { return __float_as_int((float)x); } };
struct FloatAdd { float k; __device__ __forceinline__ float operator()(float x) const { return x + k; } };
struct IntMulAdd { int k; __device__ __forceinline__ int operator()(int x) const { return x * k + k; } };

extern "C" __global__ void convert(int* out, int iterations, int k) { run(Convert(), out, iterations, k); }
extern "C" __global__ void float_add(float* out, int iterations, int k) { run(FloatAdd{(float)k}, out, iterations, 1.0f); }
extern "C" __global__ void int_mul_add(int* out, int iterations, int k) { run(IntMulAdd{k}, out, iterations, 1); }

extern "C" __global__ void tensor(int* out, int iterations, int k) {
    int c[CHAINS][4] = {};
    const u32 a = threadIdx.x * k, b = threadIdx.x + k;
    for (int i = 0; i < iterations; ++i)
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
#pragma unroll
            for (int n = 0; n < CHAINS; ++n)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+r"(c[n][0]), "+r"(c[n][1]), "+r"(c[n][2]), "+r"(c[n][3]) : "r"(a), "r"(b), "r"(b));
    int all = 0;
#pragma unroll
    for (int n = 0; n < CHAINS; ++n) all += c[n][0] + c[n][1] + c[n][2] + c[n][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = all;
}
