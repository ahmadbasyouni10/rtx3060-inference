"""Pieces 7 and 15: one token times one 4-bit matrix. Starts the kernels in kernels/mat_vec.cu."""

WARPS = 4  # per block and strip of 32 rows, the same as in mat_vec.cu


def blocks(rows, strips=1):
    """Blocks, threads and bytes of shared memory for a matrix with `rows` rows, when a block handles `strips` strips."""
    return rows // 32, strips * WARPS * 32, strips * WARPS * 128


def mat_vec(gpu, weights, x, out, rows, columns):
    """out[row] = weights x x[column], both float32."""
    gpu.launch("mat_vec.cu", "mat_vec", *blocks(rows), weights, x, out, columns)
