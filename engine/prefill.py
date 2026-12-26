"""Piece 5: many tokens times one 4-bit matrix. Starts the kernels in kernels/prefill.cu."""

THREADS = 512  # per block, BLOCK_THREADS in prefill.cu


class Version:
    def __init__(self, rounding, multiply, rounded, shared):
        self.rounding, self.multiply = rounding, multiply
        self.rounded = rounded  # bytes of 8 tokens x 256 rounded activations: sizeof(ActFine) or sizeof(ActSuper)
        self.shared = shared    # shared memory of the multiply: sizeof(Shared<ActFine>) or sizeof(Shared<ActSuper>)


class Shape:
    def __init__(self, rows, columns, shared):
        self.rows, self.columns = rows, columns  # the part of the result that one block computes
        self.shared = shared                     # sizeof(Shared<ActSuper, ...>)
        self.threads = rows * columns // 16 if columns == 32 else THREADS
        self.together = min(65536 // (self.threads * 128), 101376 // shared)  # blocks that fit in one SM

    def cost(self, tokens, rows):
        """Work of the busiest SM, if every block runs at the same speed. The card has 28 SMs."""
        blocks = (rows // self.rows) * -(-tokens // self.columns)
        return -(-blocks // (28 * self.together)) * self.together * self.rows * self.columns


# 32 x 32 was timed too and is never faster, its warps are too few for the tensor cores.
SHAPES = [Shape(128, 128, 82944), Shape(128, 32, 42240), Shape(64, 32, 27904)]


I2F = Version("quantize_fine", "mul_mat_i2f", 2560, 90144)
SUPER = Version("quantize_super", "mul_mat_super", 2208, 82944)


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


def multiply_few(gpu, weights, rounded, out, tokens, rows, columns, shape=None):
    """The same for few tokens, in the shape that should fill the card best. mul_mat_super always works on 128 tokens."""
    shape = shape or min(SHAPES, key=lambda s: s.cost(tokens, rows))
    wide = -(-tokens // shape.columns) * shape.columns
    kernel = SUPER.multiply if shape.columns == 128 else "mul_mat_narrow"
    gpu.launch("prefill.cu", kernel, rows // shape.rows * wide // shape.columns, shape.threads, shape.shared,
               weights, rounded, out, rows, wide, columns)
