"""Piece 7: one token times one 4-bit matrix. Starts the kernel in kernels/mat_vec.cu."""


def mat_vec(gpu, weights, x, out, rows, columns):
    """out[row] = weights x x[column], both float32. One block of 256 threads per 32 rows."""
    gpu.launch("mat_vec.cu", "mat_vec", rows // 32, 256, 1024, weights, x, out, columns)
