"""Piece 8: Flash Attention. Starts the kernels in kernels/attention.cu."""

STRIP = 16            # positions or queries that are stored together
CACHE_STRIP = 8192    # bytes of 16 positions of one head, keys and values: sizeof(CacheStrip)
QUERY_STRIP = 4096    # bytes of 16 queries of one head: sizeof(QueryStrip)


def ceil(a, b):
    return -(-a // b)


class Attention:
    """The shape of a model's attention, and room for the past of a text of `context` tokens."""

    def __init__(self, gpu, heads, kv_heads, context):
        if heads // kv_heads not in (1, 2, 4):
            raise ValueError("1, 2 or 4 query heads can share a key/value head")
        self.gpu, self.heads, self.kv_heads, self.share = gpu, heads, kv_heads, heads // kv_heads
        self.strips = ceil(context, STRIP)
        self.cache_bytes = kv_heads * self.strips * CACHE_STRIP

    def query_bytes(self, count):
        return self.heads * ceil(count, STRIP) * QUERY_STRIP

    def launch(self, name, blocks, *args, threads=256, shared=0):
        self.gpu.launch("attention.cu", name, blocks, threads, shared, *args)

    def store(self, q, k, v, q_scale, k_scale, turns, queries, cache, count, start, eps):
        """Put `count` new tokens into the cache and get their queries ready. `turns` begins at position `start`."""
        heads, kv = self.heads, self.kv_heads
        self.launch("store_queries", ceil(count * heads, 8), q, q_scale, turns, queries, count, heads, self.share, eps)
        self.launch("store_keys", ceil(count * kv, 8), k, k_scale, turns, cache, count, kv, self.strips, start, eps)
        self.launch("store_values", ceil(count * kv, 8), v, cache, count, kv, self.strips, start)

    def run(self, queries, cache, out, count, start):
        """out is [token][head][128]."""
        if count == 1:
            self.launch("attention_one", self.kv_heads, queries, cache, out, self.share, self.strips, start, threads=512, shared=35328)
        else:
            blocks = self.kv_heads * ceil(ceil(count, STRIP) * self.share, 16)
            self.launch("attention_many", blocks, queries, cache, out, count, self.kv_heads, self.share, self.strips, start,
                        threads=512, shared=90112)
