"""Piece 5: many tokens times one 4-bit matrix. Starts the kernels in kernels/prefill.cu."""

THREADS = 512  # per block, BLOCK_THREADS in prefill.cu


class Version:
    def __init__(self, rounding, multiply, rounded, shared):
        self.rounding, self.multiply = rounding, multiply
        self.rounded = rounded  # bytes of 8 tokens x 256 rounded activations: sizeof(ActFine) or sizeof(ActSuper)
        self.shared = shared    # shared memory of the multiply: sizeof(Shared<ActFine>) or sizeof(Shared<ActSuper>)


I2F = Version("quantize_fine", "mul_mat_i2f", 2560, 92192)
SUPER = Version("quantize_super", "mul_mat_super", 2208, 84992)


def padded(tokens):
    """The multiply works on 128 tokens at a time."""
    return -(-tokens // 128) * 128


def round_activations(gpu, x, out, tokens, columns, version=SUPER):
    """x is [token][column] in float32. Matrices that share an input share this step."""
    gpu.launch("prefill.cu", version.rounding, padded(tokens) // 8 * columns // 256, 256, version.rounded, x, out, columns)


def multiply(gpu, weights, rounded, out, tokens, rows, columns, version=SUPER):
    """out[token][row]. Room is needed for padded(tokens) tokens."""
    blocks = rows // 128 * padded(tokens) // 128
    gpu.launch("prefill.cu", version.multiply, blocks, THREADS, version.shared, weights, rounded, out, rows, padded(tokens), columns)
