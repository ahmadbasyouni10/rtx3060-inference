// YOUR KERNEL. Writing one token is almost entirely this: y = W * x, with W in Q4_K format.
// Run `python -m bench.mat_vec --mine` to check the answer and see the speed.
//
// Start with the simplest thing that is correct: one thread computes one row. Then make it fast.
// The finished version is engine/kernels/mat_vec.cu. Try this one first.
// The card can read about 314 GB/s (measured), and this kernel can't beat that number.

// 256 weights in 144 bytes.
struct Block {
    unsigned short d, dmin;    // 16-bit floats, see half_to_float
    unsigned char scales[12];  // see get_scales
    unsigned char qs[128];     // 4-bit weights. In each group of 32 bytes the low halves are weights 0-31, the high halves 32-63
};

__device__ __forceinline__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Scale and minimum of sub-block b (0-7), which covers weights 32*b to 32*b + 31.
__device__ __forceinline__ void get_scales(const Block& block, int b, int& scale, int& minimum) {
    const unsigned char* s = block.scales;
    if (b < 4) {
        scale = s[b] & 63;
        minimum = s[b + 4] & 63;
    } else {
        scale = (s[b + 4] & 15) | (s[b - 4] >> 6 << 4);
        minimum = (s[b + 4] >> 4) | (s[b] >> 6 << 4);
    }
}

// w is [row][super-block], x has K floats, y gets M floats.
// One weight is worth:  half_to_float(d) * scale * q  -  half_to_float(dmin) * minimum
extern "C" __global__ void mat_vec(const Block* w, const float* x, float* y, int M, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float sum = 0;

    // TODO: loop over the K/256 super-blocks of this row, their 8 sub-blocks, and the 32 weights in each.

    y[row] = sum;
}
