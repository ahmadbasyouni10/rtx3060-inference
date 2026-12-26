"""Pieces 7 and 17: one token times one 4-bit matrix. Starts the kernels in kernels/mat_vec.cu."""

AT_ONCE = 84  # blocks of 8 warps that the card can run at the same time: 3 on each of its 28 SMs


def warps(rows, columns):
    """How many warps share a strip of 32 rows: 4 or 8. The kernel also knows 16. bench/tune_mat_vec.py compares them."""
    if columns <= 1024:
        return 4  # one super-block of 256 weights each. More warps would have nothing to do
    # Slightly too many blocks leave a second round mostly empty. Then smaller blocks are better, because all fit at once.
    return 4 if AT_ONCE < rows // 32 < 2.5 * AT_ONCE else 8


def size(rows, columns, strips=1, each=None):
    """Blocks, threads and bytes of shared memory for a matrix whose blocks handle `strips` strips with `each` warps."""
    all_warps = strips * (each or warps(rows, columns))
    return rows // 32, all_warps * 32, all_warps * 128


def mat_vec(gpu, weights, x, out, rows, columns):
    """out[row] = weights x x[column], both float32."""
    gpu.launch("mat_vec.cu", "mat_vec", *size(rows, columns), weights, x, out, columns)
