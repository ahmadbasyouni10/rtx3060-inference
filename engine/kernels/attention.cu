// Flash Attention for the RTX 3060: softmax(Q K^T / sqrt(128)) V without ever storing the scores in VRAM.
//
//   attention_many   many queries at once (reading a prompt), on the tensor cores in FP16
//   attention_one    one query per head (writing a token), limited by memory like mat_vec
//
// and two more for many answers to one prompt ("streams", engine/many.py), built from the same parts:
//
//   attention_own      each stream over its own tokens, like attention_one
//   attention_shared   all streams over the prompt they share, like attention_many
//
// All walk over the past in steps of 16 positions and keep a running softmax. For each query:
//
//   m   the largest score so far
//   l   the sum of exp(score - m) so far
//   o   the sum of exp(score - m) * value so far
//
// When a step brings a larger maximum, l and o are rescaled by exp(old m - new m). At the end the answer is o / l.
// Several query heads share one key/value head. They always run in the same block, so the cache is read once for all.

#include "common.h"

#define HEAD 128        // numbers per attention head
#define STRIP 16        // positions, or queries, per strip
#define NOTHING -3e38f  // below any real score
#define SCALE 0.08838834764831845f  // 1 / sqrt(128)

// ------------------------------------------------------------------------------------------------ data layout

// As with the weights, everything is stored in the order in which the 32 threads of a warp feed it to the tensor core.
// The two numbers in each 32-bit word are FP16.
struct CacheStrip {
    uint4 k[8][32];  // [16 of the 128 dimensions][lane]. As operand B: 16 dimensions x 8 keys, twice
    uint4 v[8][32];  // [16 dimensions][lane]. As operand B: 16 positions x 8 dimensions, twice
};
struct QueryStrip {
    uint4 q[8][32];  // [16 dimensions][lane]. As operand A: 16 queries x 16 dimensions
};
static_assert(sizeof(CacheStrip) == 8192 && sizeof(QueryStrip) == 4096, "engine/attention.py relies on these");

typedef unsigned short half;

__device__ __forceinline__ half* key_place(CacheStrip& s, int position, int d) {
    const int key = position % STRIP;
    return (half*)&s.k[d / 16][key % 8 * 4 + d % 8 / 2] + 2 * (key / 8 * 2 + d % 16 / 8) + d % 2;
}
__device__ __forceinline__ half* value_place(CacheStrip& s, int position, int d) {
    const int key = position % STRIP;
    return (half*)&s.v[d / 16][d % 8 * 4 + key % 8 / 2] + 2 * (d % 16 / 8 * 2 + key / 8) + key % 2;
}
__device__ __forceinline__ half* query_place(QueryStrip& s, int token, int d) {
    const int row = token % STRIP;
    return (half*)&s.q[d / 16][row % 8 * 4 + d % 8 / 2] + 2 * (d % 16 / 8 * 2 + row / 8) + d % 2;
}

// ------------------------------------------------------------------------------------------------ filling it

// x is [token][head][128] in float32. One warp handles one head of one token.
struct Item {
    int token, head;
    const float* x;
    __device__ __forceinline__ Item(int token, int head, const float* x) : token(token), head(head), x(x) {}
    __device__ __forceinline__ Item(const float* all, int heads) {
        const int item = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        token = item / heads, head = item % heads, x = all + (size_t)item * HEAD;
    }
};

// Normalise the 128 numbers, then rotate them by the token's position (RoPE). Number i and number i + 64 are one point in
// the plane, and `turns` holds the cosine and sine of its angle. Each thread has two points: i and i + 1.
struct Rotated {
    int i;
    float a[2], b[2];  // numbers i, i + 1 and i + 64, i + 65
    __device__ __forceinline__ Rotated(const Item& item, const float* scale, const float2* turns, float eps) {
        const float* x = item.x;
        i = threadIdx.x % 32 * 2;
        const float squares = x[i] * x[i] + x[i + 1] * x[i + 1] + x[i + 64] * x[i + 64] + x[i + 65] * x[i + 65];
        const float inv = 1.0f / sqrtf(sum_over(squares, 32) / HEAD + eps);
        for (int j = 0; j < 2; ++j) {
            const float2 turn = turns[item.token * (HEAD / 2) + i + j];
            const float p = x[i + j] * inv * scale[i + j], r = x[i + j + 64] * inv * scale[i + j + 64];
            a[j] = p * turn.x - r * turn.y, b[j] = p * turn.y + r * turn.x;
        }
    }
};

// The first token goes to position `start`, and `strips` is the size of one head's cache. `turns` begins at `start`.
extern "C" __global__ void store_keys(const float* x, const float* scale, const float2* turns, CacheStrip* cache,
                                      int count, int heads, int strips, int start, float eps) {
    const Item item(x, heads);
    if (item.token >= count) return;
    const Rotated r(item, scale, turns, eps);
    const int position = start + item.token;
    CacheStrip& to = cache[(size_t)item.head * strips + position / STRIP];
    for (int j = 0; j < 2; ++j) {
        *key_place(to, position, r.i + j) = to_half(r.a[j]);
        *key_place(to, position, r.i + j + 64) = to_half(r.b[j]);
    }
}

extern "C" __global__ void store_values(const float* x, CacheStrip* cache, int count, int heads, int strips, int start) {
    const Item item(x, heads);
    if (item.token >= count) return;
    const int position = start + item.token;
    CacheStrip& to = cache[(size_t)item.head * strips + position / STRIP];
    for (int d = threadIdx.x % 32; d < HEAD; d += 32) *value_place(to, position, d) = to_half(item.x[d]);
}

// Query strips are [cache head][16 tokens][query head that shares it].
extern "C" __global__ void store_queries(const float* x, const float* scale, const float2* turns, QueryStrip* out,
                                         int count, int heads, int share, float eps) {
    const Item item(x, heads);
    if (item.token >= count) return;
    const Rotated r(item, scale, turns, eps);
    const int groups = (count + STRIP - 1) / STRIP;
    QueryStrip& to = out[(item.head / share * groups + item.token / STRIP) * share + item.head % share];
    for (int j = 0; j < 2; ++j) {
        *query_place(to, item.token, r.i + j) = to_half(r.a[j]);
        *query_place(to, item.token, r.i + j + 64) = to_half(r.b[j]);
    }
}

// All three for a single token and the cache head of this block. x holds the token's queries, then its keys, then its values,
// [head][128] each. One warp per query head, one for the key and one for the value.
__device__ __forceinline__ void store_one(const float* x, const float* q_scale, const float* k_scale, const float2* turns, QueryStrip* queries,
                                          CacheStrip* cache, int position, int kv_heads, int share, int strips, float eps) {
    const int warp = threadIdx.x / 32, kv_head = blockIdx.x, heads = kv_heads * share;
    if (warp >= share + 2) return;
    const int item = warp < share ? kv_head * share + warp : heads + (warp - share) * kv_heads + kv_head;
    x += (size_t)item * HEAD;
    CacheStrip& to = cache[(size_t)kv_head * strips + position / STRIP];
    if (warp == share + 1) {
        for (int d = threadIdx.x % 32; d < HEAD; d += 32) *value_place(to, position, d) = to_half(x[d]);
        return;
    }
    const Rotated r(Item{0, item, x}, warp < share ? q_scale : k_scale, turns + position * (HEAD / 2), eps);
    for (int j = 0; j < 4; ++j) {
        const int d = r.i + j % 2 + j / 2 * 64;
        const half v = to_half(j < 2 ? r.a[j] : r.b[j - 2]);
        if (warp < share) *query_place(queries[item], 0, d) = v;
        else *key_place(to, position, d) = v;
    }
}

// One warp stores one row of 128: a query, a key or a value of one token. `cache` is the strip of cache head 0.
__device__ __forceinline__ void store_row(const Item& item, const float* q_scale, const float* k_scale, const float2* turns, QueryStrip* queries,
                                          CacheStrip* cache, int position, int count, int kv_heads, int share, int strips, float eps) {
    const int heads = kv_heads * share, kind = item.head < heads ? 0 : 1 + (item.head - heads) / kv_heads;
    const int head = kind ? (item.head - heads) % kv_heads : item.head;
    CacheStrip& to = cache[kind ? (size_t)head * strips : 0];
    if (kind == 2) {
        for (int d = threadIdx.x % 32; d < HEAD; d += 32) *value_place(to, position, d) = to_half(item.x[d]);
        return;
    }
    const int groups = (count + STRIP - 1) / STRIP;
    QueryStrip& query = queries[kind ? 0 : (head / share * groups + item.token / STRIP) * share + head % share];
    const Rotated r(Item{0, head, item.x}, kind ? k_scale : q_scale, turns, eps);
    for (int j = 0; j < 4; ++j) {
        const int d = r.i + j % 2 + j / 2 * 64;
        *(kind ? key_place(to, position, d) : query_place(query, item.token, d)) = to_half(j < 2 ? r.a[j] : r.b[j - 2]);
    }
}

// All three for a prompt. x is [token][all queries, then keys, then values][128], one warp per row of 128. `start` points to
// the position of the first token.
extern "C" __global__ void store_prompt(const float* x, const float* q_scale, const float* k_scale, const float2* turns, QueryStrip* queries,
                                        CacheStrip* cache, const int* start, int count, int kv_heads, int share, int strips, float eps) {
    const Item item(x, kv_heads * share + 2 * kv_heads);
    if (item.token >= count) return;
    const int position = *start + item.token;
    store_row(item, q_scale, k_scale, turns + position * (HEAD / 2), queries, cache + position / STRIP, position, count, kv_heads, share, strips, eps);
}

// The same for one token of every stream. They are all at the same position, and each stream has a cache of its own:
// [stream][cache head][strip].
extern "C" __global__ void store_streams(const float* x, const float* q_scale, const float* k_scale, const float2* turns, QueryStrip* queries,
                                         CacheStrip* own, const Now* now, int streams, int kv_heads, int share, int strips, float eps) {
    const Item item(x, kv_heads * share + 2 * kv_heads);
    if (item.token >= streams) return;
    own += (size_t)item.token * kv_heads * strips + now->length / STRIP;
    turns += (now->prompt + now->length) * (HEAD / 2);
    store_row(item, q_scale, k_scale, turns, queries, own, now->length, streams, kv_heads, share, strips, eps);
}

// ------------------------------------------------------------------------------------------------ many queries

// 16 warps x 32 threads x 128 registers is all the register memory of one SM, for both kernels.
// One block: 16 query strips of one cache head, one per warp. All 16 look at the same 16 positions at the same time.
// attention_shared may use smaller blocks.
#define WARPS 16
#define SLOTS 3  // one step in use, two on their way
template <int warps>
struct ManyShared {
    CacheStrip past[SLOTS];
    QueryStrip queries[warps];
};
static_assert(sizeof(ManyShared<WARPS>) == 90112, "update engine/attention.py");

template <int warps>
__device__ __forceinline__ void fetch(ManyShared<warps>& s, const CacheStrip* cache, int step, int steps) {
    if (step < steps)
#pragma unroll
        for (int i = 0; i < WARPS / warps; ++i) {
            const int word = threadIdx.x + i * warps * 32;
            copy_async((uint4*)&s.past[step % SLOTS] + word, (const uint4*)&cache[step] + word);
        }
    copy_commit();
}

struct RunningSoftmax {
    float m[2], l[2];      // for the thread's two rows of the tile, lane / 4 and lane / 4 + 8
    float o[HEAD / 8][4];  // [8 dimensions][the thread's part of a 16 x 8 tile]
};

// 16 queries x 16 positions. `newest` is the last position that the first query may see. When the queries are the tokens
// of one text, the next query sees one more. Queries of different streams all see the same.
template <bool one_text>
__device__ __forceinline__ void attend(RunningSoftmax& r, const QueryStrip& q, const CacheStrip& past, int first, int newest, int lane) {
    float s[2][4] = {};  // [positions 0-7 or 8-15][part of a 16 x 8 tile]
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint4 a = q.q[g][lane], b = past.k[g][lane];
        mma(s[0], a, b.x, b.y);
        mma(s[1], a, b.z, b.w);
    }
    float best[2] = {NOTHING, NOTHING};
#pragma unroll
    for (int half_ = 0; half_ < 2; ++half_)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int position = first + 8 * half_ + lane % 4 * 2 + i % 2, row = lane / 4 + i / 2 * 8;
            s[half_][i] = position <= newest + (one_text ? row : 0) ? s[half_][i] * SCALE : NOTHING;  // no looking into the future
            best[i / 2] = fmaxf(best[i / 2], s[half_][i]);
        }

    float shrink[2], sum[2] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float m = fmaxf(r.m[i], max_over(best[i], 4));  // the 4 threads with the same lane / 4 share a row
        shrink[i] = expf(r.m[i] - m);
        r.m[i] = m;
    }
#pragma unroll
    for (int half_ = 0; half_ < 2; ++half_)
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i / 2] += s[half_][i] = expf(s[half_][i] - r.m[i / 2]);
#pragma unroll
    for (int i = 0; i < 2; ++i) r.l[i] = r.l[i] * shrink[i] + sum_over(sum[i], 4);
    if (shrink[0] != 1.0f || shrink[1] != 1.0f)  // rare after the first steps
#pragma unroll
        for (int j = 0; j < HEAD / 8; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) r.o[j][i] *= shrink[i / 2];

    // The shares are already spread over the warp the way operand A needs them.
    const uint4 a = {two_halves(s[0][0], s[0][1]), two_halves(s[0][2], s[0][3]), two_halves(s[1][0], s[1][1]), two_halves(s[1][2], s[1][3])};
#pragma unroll
    for (int j = 0; j < HEAD / 8; j += 2) {
        const uint4 b = past.v[j / 2][lane];
        mma(r.o[j], a, b.x, b.y);
        mma(r.o[j + 1], a, b.z, b.w);
    }
}

// out is [token][head][128] in float32. For one text, `start` is the position of the first query. For streams it is the
// length of the shared prompt, and the running softmax continues from what attention_own left in `out` and `state`.
//
// `parts` cuts that prompt into pieces that different blocks read at the same time. Each piece has a softmax of its own, and
// attention_merge puts them together. Pieces: [part][token][head], in part_state and part_out.
template <int WARPS_, bool one_text>
__device__ __forceinline__ void many_queries(const QueryStrip* queries, const CacheStrip* cache, float* out, const float2* state,
                                             int count, int kv_heads, int share, int strips, int start, int parts = 1,
                                             float2* part_state = nullptr, float* part_out = nullptr) {
    ManyShared<WARPS_>& shared = *(ManyShared<WARPS_>*)shared_memory;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int groups = (count + STRIP - 1) / STRIP, per_head = groups * share, blocks = (per_head + WARPS_ - 1) / WARPS_;
    const int kv_head = blockIdx.x / blocks / parts, part = blockIdx.x / blocks % parts, first_strip = blockIdx.x % blocks * WARPS_, mine = first_strip + warp;
    const bool busy = mine < per_head;
    const int token = mine / share * STRIP, head = kv_head * share + mine % share;
    queries += (size_t)kv_head * per_head + first_strip;
    cache += (size_t)kv_head * strips;

    for (int i = threadIdx.x; i < sizeof(shared.queries) / sizeof(uint4); i += blockDim.x)
        if (first_strip + i / 256 < per_head) copy_async((uint4*)shared.queries + i, (const uint4*)queries + i);
    copy_commit();

    const int last_token = min(count, (min(first_strip + WARPS_, per_head) - 1) / share * STRIP + STRIP) - 1;
    const int all = (one_text ? start + last_token : start - 1) / STRIP + 1;
    const int begin = all * part / parts, steps = all * (part + 1) / parts;
    fetch(shared, cache, begin, steps);
    fetch(shared, cache, begin + 1, steps);

    // Where the thread's part of the result lives: o[j][i] is number 8 * j + lane % 4 * 2 + i % 2 of row lane / 4 + i / 2 * 8.
    const auto place = [&](int j, int i) { return ((size_t)(token + lane / 4 + i / 2 * 8) * kv_heads * share + head) * HEAD + 8 * j + lane % 4 * 2 + i % 2; };

    RunningSoftmax r = {{NOTHING, NOTHING}};
    if (!one_text && busy && part == 0)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = token + lane / 4 + i / 2 * 8;
            if (row >= count) continue;
            const float2 before = state[(size_t)row * kv_heads * share + head];
            r.m[i / 2] = before.x, r.l[i / 2] = before.y;
#pragma unroll
            for (int j = 0; j < HEAD / 8; ++j) r.o[j][i] = out[place(j, i)];
        }
    for (int step = begin; step < steps; ++step) {
        copy_wait<1>();
        __syncthreads();  // this step has landed for everybody, and nobody still reads the slot of the previous one
        fetch(shared, cache, step + 2, steps);
        if (busy && (!one_text || step * STRIP < start + token + STRIP))
            attend<one_text>(r, shared.queries[warp], shared.past[step % SLOTS], step * STRIP, one_text ? start + token : start - 1, lane);
    }

    if (!busy) return;
    const size_t before = (size_t)part * count * kv_heads * share;  // rows of the parts before this one
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = token + lane / 4 + i / 2 * 8;
        if (row >= count) continue;
        if (parts > 1 && lane % 4 == 0 && i % 2 == 0) part_state[before + (size_t)row * kv_heads * share + head] = make_float2(r.m[i / 2], r.l[i / 2]);
#pragma unroll
        for (int j = 0; j < HEAD / 8; ++j)
            if (parts > 1) part_out[before * HEAD + place(j, i)] = r.o[j][i];
            else out[place(j, i)] = r.o[j][i] / r.l[i / 2];
    }
}

extern "C" __global__ __maxnreg__(128) void attention_many(const QueryStrip* queries, const CacheStrip* cache, float* out,
                                                          int count, int kv_heads, int share, int strips, int start) {
    many_queries<WARPS, true>(queries, cache, out, nullptr, count, kv_heads, share, strips, start);
}

// The same, with the position of the first token from memory.
extern "C" __global__ __maxnreg__(128) void attention_prompt(const QueryStrip* queries, const CacheStrip* cache, const int* start, float* out,
                                                            int count, int kv_heads, int share, int strips) {
    many_queries<WARPS, true>(queries, cache, out, nullptr, count, kv_heads, share, strips, *start);
}

// Every step multiplies the same 16 positions by all queries of the block, so the prompt is read once per block and not
// once per stream. `count` is the number of streams. Blocks of the same cache head are launched next to each other.
extern "C" __global__ __maxnreg__(128) void attention_shared(const QueryStrip* queries, const CacheStrip* prompt, float* out, const float2* state,
                                                            int count, int kv_heads, int share, int strips, const Now* now, int parts,
                                                            float2* part_state, float* part_out) {
    if (blockDim.x == 128) many_queries<4, false>(queries, prompt, out, state, count, kv_heads, share, strips, now->prompt, parts, part_state, part_out);
    if (blockDim.x == 256) many_queries<8, false>(queries, prompt, out, state, count, kv_heads, share, strips, now->prompt, parts, part_state, part_out);
    if (blockDim.x == 512) many_queries<16, false>(queries, prompt, out, state, count, kv_heads, share, strips, now->prompt, parts, part_state, part_out);
}

// The softmax over the whole prompt from the softmaxes over its parts. One warp per token and head, `rows` in total.
extern "C" __global__ void attention_merge(const float2* state, const float* part, float* out, int rows, int parts) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, first = threadIdx.x % 32;
    if (row >= rows) return;
    float m = NOTHING, l = 0, o[HEAD / 32] = {};
    for (int p = 0; p < parts; ++p) m = fmaxf(m, state[(size_t)p * rows + row].x);
    for (int p = 0; p < parts; ++p) {
        const size_t at = (size_t)p * rows + row;
        const float weight = expf(state[at].x - m);
        l += state[at].y * weight;
        for (int i = 0; i < HEAD / 32; ++i) o[i] += part[at * HEAD + first + i * 32] * weight;
    }
    for (int i = 0; i < HEAD / 32; ++i) out[(size_t)row * HEAD + first + i * 32] = o[i] / l;
}

// ------------------------------------------------------------------------------------------------ one query

// One block per cache head. With 16 warps, warp i takes every 16th strip of 16 positions, starting at i, and keeps its own
// running softmax for each query head. At the end the partial results are combined by the same rescaling rule.
template <int warps>
struct OneShared {
    float4 q[4][8][4];           // [query head][16 dimensions][lane % 4]
    float m[4][warps], l[4][warps];
    float o[4][warps][HEAD];
};
static_assert(sizeof(OneShared<WARPS>) == 35328 && sizeof(OneShared<4>) == 10368, "update engine/attention.py");

// A run of positions in the cache: `visible` of them, starting at a strip.
struct Past {
    const CacheStrip* strips;
    int visible;
    __device__ __forceinline__ int steps() const { return (visible + STRIP - 1) / STRIP; }
};

__device__ __forceinline__ float2 halves(u32 v) { return make_float2(from_half(v & 0xFFFF), from_half(v >> 16)); }

// The query is one row of its strip, and out is [query head][128]. The past is `first` and then `second`, which may be empty.
// With `state` the division is left to attention_shared: state gets m and l, out gets o.
template <int share, int warps>
__device__ __forceinline__ void one_query(const QueryStrip* queries, int row, Past first, Past second, float* out, float2* state) {
    OneShared<warps>& shared = *(OneShared<warps>*)shared_memory;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, column = lane % 4;
    if (threadIdx.x < share * 32) {  // row 0 is in lanes 0 to 3, words x and z
        const int h = threadIdx.x / 32, g = lane / 4;
        const uint4 q = queries[h].q[g][row % 8 * 4 + column];
        const float2 low = halves(row < 8 ? q.x : q.y), high = halves(row < 8 ? q.z : q.w);
        shared.q[h][g][column] = make_float4(low.x, low.y, high.x, high.y);
    }
    __syncthreads();

    float m[share], l[share] = {}, o[share][HEAD / 8] = {};
#pragma unroll
    for (int h = 0; h < share; ++h) m[h] = NOTHING;

    const int first_steps = first.steps(), steps = first_steps + second.steps();
    for (int step = warp; step < steps; step += warps) {
        const Past& run = step < first_steps ? first : second;
        const int at = step < first_steps ? step : step - first_steps;
        const CacheStrip& past = run.strips[at];
        uint4 k[8], v[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) k[g] = past.k[g][lane], v[g] = past.v[g][lane];

        float s[share][2] = {};  // this thread helps to score positions lane / 4 and lane / 4 + 8
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float2 a0 = halves(k[g].x), a1 = halves(k[g].y), b0 = halves(k[g].z), b1 = halves(k[g].w);
#pragma unroll
            for (int h = 0; h < share; ++h) {
                const float4 q = shared.q[h][g][column];
                s[h][0] += q.x * a0.x + q.y * a0.y + q.z * a1.x + q.w * a1.y;
                s[h][1] += q.x * b0.x + q.y * b0.y + q.z * b1.x + q.w * b1.y;
            }
        }
        float share_of[share][4];  // for positions 2 * column, 2 * column + 1, and both + 8
#pragma unroll
        for (int h = 0; h < share; ++h) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float all = sum_over(s[h][i], 4);
                s[h][i] = at * STRIP + 8 * i + lane / 4 < run.visible ? all * SCALE : NOTHING;
            }
            const float best = fmaxf(m[h], max_over(fmaxf(s[h][0], s[h][1]), 32)), shrink = expf(m[h] - best);
            m[h] = best;
#pragma unroll
            for (int i = 0; i < 2; ++i) s[h][i] = expf(s[h][i] - best);
            l[h] = l[h] * shrink + s[h][0] + s[h][1];
#pragma unroll
            for (int i = 0; i < 4; ++i) share_of[h][i] = shuffle(s[h][i / 2], (2 * column + i % 2) * 4);
#pragma unroll
            for (int j = 0; j < HEAD / 8; ++j) o[h][j] *= shrink;
        }
#pragma unroll
        for (int j = 0; j < HEAD / 8; ++j) {
            const float2 a = halves(j % 2 ? v[j / 2].z : v[j / 2].x), b = halves(j % 2 ? v[j / 2].w : v[j / 2].y);
#pragma unroll
            for (int h = 0; h < share; ++h)
                o[h][j] += share_of[h][0] * a.x + share_of[h][1] * a.y + share_of[h][2] * b.x + share_of[h][3] * b.y;
        }
    }

#pragma unroll
    for (int h = 0; h < share; ++h) {
        const float sum = sum_over(l[h], 32) / 4;  // every position was counted by 4 threads
        if (lane == 0) shared.m[h][warp] = m[h], shared.l[h][warp] = sum;
#pragma unroll
        for (int j = 0; j < HEAD / 8; ++j) {
            const float all = sum_over(o[h][j], 4);
            if (column == 0) shared.o[h][warp][8 * j + lane / 4] = all;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < share * HEAD; i += blockDim.x) {
        const int h = i / HEAD, d = i % HEAD;
        float best = NOTHING, sum = 0, total = 0;
        for (int w = 0; w < warps; ++w) best = fmaxf(best, shared.m[h][w]);
        for (int w = 0; w < warps; ++w) {
            const float shrink = expf(shared.m[h][w] - best);
            sum += shrink * shared.l[h][w], total += shrink * shared.o[h][w][d];
        }
        out[i] = state ? total : total / sum;
        if (state && d == 0) state[h] = make_float2(best, sum);
    }
}

__device__ __forceinline__ void one_token(const QueryStrip* queries, const CacheStrip* cache, float* out, int share, int strips, int start) {
    queries += (size_t)blockIdx.x * share, out += (size_t)blockIdx.x * share * HEAD;
    const Past past = {cache + (size_t)blockIdx.x * strips, start + 1}, none = {nullptr, 0};
    if (share == 1) one_query<1, WARPS>(queries, 0, past, none, out, nullptr);
    if (share == 2) one_query<2, WARPS>(queries, 0, past, none, out, nullptr);
    if (share == 4) one_query<4, WARPS>(queries, 0, past, none, out, nullptr);
}

extern "C" __global__ __maxnreg__(128) void attention_one(const QueryStrip* queries, const CacheStrip* cache, float* out, int share, int strips, int start) {
    one_token(queries, cache, out, share, strips, start);
}

// Puts the token into the cache first. After the barrier every thread of the block sees what the others have written.
// `now` is the token's number and its position. The position comes from memory so that the arguments never change.
extern "C" __global__ __maxnreg__(128) void attention_step(const float* x, const float* q_scale, const float* k_scale, const float2* turns,
                                                          QueryStrip* queries, CacheStrip* cache, const int* now, float* out, int kv_heads,
                                                          int share, int strips, float eps) {
    const int position = now[1];
    store_one(x, q_scale, k_scale, turns, queries, cache, position, kv_heads, share, strips, eps);
    __syncthreads();
    one_token(queries, cache, out, share, strips, position);
}

// One block of 4 warps per stream and cache head. `own` is [stream][cache head][own_strips]. With finish = 0, this covers the
// stream's own tokens and attention_shared does the prompt. With finish = 1, every stream also reads the prompt itself: the
// baseline that attention_shared has to beat.
extern "C" __global__ __maxnreg__(128) void attention_own(const QueryStrip* queries, const CacheStrip* prompt, const CacheStrip* own, float* out,
                                                         float2* state, int streams, int kv_heads, int share, int strips, int own_strips,
                                                         const Now* now, int finish) {
    const int prompt_length = now->prompt, own_length = now->length + 1;  // the newest token is already in the cache
    const int stream = blockIdx.x / kv_heads, head = blockIdx.x % kv_heads, groups = (streams + STRIP - 1) / STRIP;
    queries += (size_t)(head * groups + stream / STRIP) * share;
    out += (size_t)blockIdx.x * share * HEAD;
    state = finish ? nullptr : state + (size_t)blockIdx.x * share;
    const Past first = {prompt + (size_t)head * strips, finish ? prompt_length : 0};
    const Past second = {own + (size_t)blockIdx.x * own_strips, own_length};
    if (share == 1) one_query<1, 4>(queries, stream % STRIP, first, second, out, state);
    if (share == 2) one_query<2, 4>(queries, stream % STRIP, first, second, out, state);
    if (share == 4) one_query<4, 4>(queries, stream % STRIP, first, second, out, state);
}
