# Piece 8: Flash Attention for the 3060

**Code:** `engine/kernels/attention.cu`, started from `engine/attention.py`. **Run:** `python -m bench.attention` (needs the RTX 3060)

```
Attention(Q, K, V) = softmax(Q Kᵀ / √128) V
```

Flash Attention (Dao et al., 2022) computes exactly this formula. What changes is the order of the work, so that the large table of scores `Q Kᵀ` never goes to VRAM.

## Why it matters

Take Qwen3 8B, a 512-token piece of a prompt and 8,192 tokens of context. There are 512 x 8,192 x 32 heads = 134 million scores per layer, 268 MB in FP16. Writing them out and reading them back takes at least 1.7 ms per layer at 314 GB/s, and there are 36 layers.

Piece 6 avoided storing them by handling one query at a time, but then every query reads the whole KV cache of its head again.

## The idea

Work through the past in steps of 16 positions and keep a **running softmax**. The problem is that softmax divides by a sum over all positions, and a step sees only 16. So each query keeps three things:

```
m   the largest score so far
l   the sum of exp(score - m)
o   the sum of exp(score - m) * V
```

If a step brings a larger maximum, `l` and `o` are multiplied by `exp(old m - new m)`. After the last step the answer is `o / l`. Subtracting `m` also keeps `exp` from overflowing.

## Fitting it to this card

**Heads that share a cache run together.** Qwen3 8B has 4 query heads per key/value head. If they ran separately, the cache would be read 4 times as often, and the traffic would be worse than storing the scores. Here a block has 16 warps, each with 16 queries of one head, and all 16 use the same 16 positions at the same moment.

**The sizes match.** 16 positions of K and V in FP16 are 8,192 bytes. A block has 512 threads and each copies 16 bytes, so one background copy per thread brings in exactly one step. Queries and three steps of cache take 90,112 bytes of shared memory, and the card allows 101,376.

**Data is stored in the order the tensor cores want it.** `key_place` and `value_place` decide where each number goes when it enters the cache. After that, no thread has to rearrange anything. The shares that come out of the first multiply are already spread over the warp the way the second multiply needs them.

**FP16** halves the cache compared with piece 6: 115 KB per token for the 0.6B model instead of 229.

## How the code works

- `attention_many` reads prompts. Its loop is the same as in piece 5: wait, barrier, fetch two steps ahead, compute.
- `attend` is one step: 16 tensor core instructions for the scores, the softmax update, and 16 for the values.
- `attention_one` writes tokens. There is one query per head, so there is no table to avoid and memory is the limit. The 16 warps split the past between them, and the same rescaling rule merges their 16 partial answers.

## Commands I ran

```
$ python -m unittest tests.test_attention tests.test_gpu_model
Ran 6 tests
OK
```

These ran on the emulator. `test_attention` compares both kernels with plain attention in numpy, within 0.2%, for texts that end inside a step, for blocks that are partly empty, and for 1, 2 and 4 heads per cache.

Two bugs came up on the way. The emulator could overwrite a value that another thread had not read yet, so I fixed the emulator. And `attention_one` first compiled to 168 registers per thread. With 512 threads that is more than an SM has, so it is now capped at 128.

## On the 3060

```
$ python -m bench.attention
```

Time for one layer, with nothing else heavy on the GPU. "Direct" is the simple version from piece 6:

| | Direct | Flash |
| --- | --- | --- |
| Qwen3 0.6B, reading 512 tokens of 2,048 | 45.6 ms | 0.60 ms |
| Qwen3 0.6B, reading 512 tokens of 8,192 | 106 ms | 2.5 ms |
| Qwen3 8B, reading 512 tokens of 2,048 | 87.6 ms | 0.91 ms |
| Qwen3 8B, reading 512 tokens of 8,192 | 168 ms | 3.8 ms |
| Qwen3 8B, writing 1 token after 2,048 | 0.18 ms | 0.05 ms |
| Qwen3 8B, writing 1 token after 8,192 | 0.66 ms | 0.15 ms |

The two versions give the same answers within about 0.1%.

In the whole 0.6B model (`python measure.py --parts`):

| Prompt | Reading, before and after | Writing, before and after |
| --- | --- | --- |
| 512 tokens | 5,289 to 19,407 tokens/s | 183 to 188 tokens/s |
| 2,048 tokens | 778 to 15,864 tokens/s | 125 to 191 tokens/s |

The gain is this large because piece 6 was written to be simple, not fast. llama.cpp has its own Flash Attention, so the comparison that counts is the whole model against llama.cpp. Piece 9 has it.

One number in that run stands out: reading a 128-token prompt dropped to 2,215 tokens/s, from 9,040. I have not found out why.
