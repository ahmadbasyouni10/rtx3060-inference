# Piece 10: many answers from one prompt

**Code:** `engine/many.py`, the last kernels in `engine/kernels/attention.cu` and `steps.cu`. **Run:** `python -m bench.many --parts --blocks` (needs the RTX 3060)

A **stream** is one answer being written. The first timing is [below](#first-results). The comparison with llama.cpp has not run yet.

## Where a 10x can come from

Card: 314 GB/s measured memory bandwidth, 57,000 G multiply-adds/s measured tensor core peak (8-bit), 12 GB. Model: Qwen3 0.6B. Its layers have 440 million weights and its output matrix 156 million, 0.35 GB together at 4.75 bits each.

| Idea | 10x of what | Verdict |
| --- | --- | --- |
| Tune the big multiply further | our multiply | No. It runs at about 40% of peak, so 2.5x at most |
| Faster writing for one user | tokens/s of one stream | No. Reading 0.35 GB per token caps it near 900 tokens/s, for any engine |
| Guess tokens ahead (speculative decoding) | tokens/s of one stream | Only on text that repeats itself, such as code edits. llama.cpp already has 12 variants |
| Reuse an already read prompt (prefix cache) | time to first token of a repeated prompt | Yes, far over 10x, but llama.cpp does it by default. Worth having, not worth posting |
| Many streams per pass over the weights (batching) | total tokens/s against one stream | Yes, but llama.cpp and vLLM do it too. Also our engine already pays for 128 tokens per step, so comparing with our own single stream would flatter us |
| **Many streams that also share one read of the prompt** | total tokens/s against streams that each read the prompt | **Candidate.** The rest of this page |

## The problem batching leaves behind

With 128 streams, the weights are read once per step instead of 128 times. The KV cache is not. One token's keys and values are 28 layers x 8 heads x 128 numbers x 2 (K and V) x 2 bytes = 115 KB. With a 2,048-token prompt, every stream reads 235 MB per step, and 128 streams read 30 GB. At 314 GB/s that is **96 ms per step**, against about 3.5 ms for all the weight multiplies.

If the 128 streams continue the same prompt, those are 128 reads of the same 235 MB.

## How the code works

Piece 8 keeps a running softmax: the maximum `m`, the sum `l` and the weighted values `o`. It can stop and continue, so attention is split in two:

1. `attention_own`: each stream goes over its own tokens and leaves its `m`, `l` and `o` behind. The keys are different for every stream, so memory is the limit, as in `attention_one`.
2. `attention_shared`: all streams continue over the prompt together, as in `attention_many`.

- **Matrix times vector becomes matrix times matrix.** For one stream, `K q` uses each key once. A block of 4 warps holds 32 streams x 2 query heads, so `K Qᵀ` uses each key 64 times. The limit moves from memory to the tensor cores, and 128 streams read the prompt 4 times per step instead of 128. Larger blocks read it fewer times but leave more of the card idle: with 2,048 tokens and 128 streams, 4, 8 and 16 warps gave 7,250, 7,010 and 5,720 tokens per second.
- **The same code as piece 8.** `one_query` and `many_queries` are templates now, and the old kernels are two of their versions. The only change inside a step is the mask: tokens of one text may each see one position more than the one before, but streams all see the whole prompt.
- **`choose` samples on the GPU.** Adding Gumbel noise, `-log(-log(u))` with `u` random between 0 and 1, to the scores and taking the largest is an exact draw from the softmax. Tokens never visit the CPU, so it can queue kernels ahead.

Before the first run I expected, for a 2,048-token prompt and 128 streams, roughly 8 to 15 ms per step against about 105 ms, so 7 to 13x. It turned out to be 3.7x.

## What it is 10x of, and what it is not

- **It is not a new idea.** Hydragen (Juravsky et al., 2024) reports up to 32x over vLLM on large A100 machines, PAT (2025) up to 21.5x over FlashAttention on attention alone. FlashInfer has a kernel for it. This is a version for one 3060.
- **llama.cpp can share the prompt too.** With `--kv-unified` it stores the prompt once. By default, build b12973 then gives every stream its own list of cache cells, so each stream still reads the prompt for itself. With the environment variable `LLAMA_KV_ROWS_DISABLE` set, it multiplies all streams by the whole cache at once. That shares the read, but every stream also scores the other streams' tokens and masks them out. A fair comparison uses whichever is faster.
- **It does nothing for one user with one answer.** It is for 128 samples of one question, many questions about one document, or many users behind one system prompt.
- All streams are the same length here, and finished ones keep running.
- Written tokens go through the prompt kernel, which rounds activations to 8 bits. With one stream the engine does not round them.

## Commands I ran

```
$ python -m unittest tests.test_many
Ran 7 tests
OK
```

These ran on the emulator. They compare attention with numpy within 0.2% for 1, 2 and 4 heads per cache, all three block sizes and blocks that are partly empty. They also run a tiny random model, where each stream has to match the engine reading the same text alone. The tests of the other pieces still pass.

I also compiled the kernels for the 3060. `attention_own` has to move some registers to memory at the limit of 128, about as many as `attention_one` before this piece.

## First results

RTX 3060, WSL 2, Qwen3 0.6B, 128 tokens per stream, blocks of 8 warps, total tokens per second:

| Prompt | Streams | Read together | Read by each stream | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 32 | 3,098 | 2,939 | 1.1 |
| 512 | 128 | 8,728 | 6,541 | 1.3 |
| 512 | 256 | 10,374 | 7,324 | 1.4 |
| 2,048 | 32 | 2,520 | 1,915 | 1.3 |
| 2,048 | 128 | 6,941 | 1,884 | 3.7 |
| 2,048 | 256 | 8,029 | 1,717 | 4.7 |
| 4,096 | 32 | 2,018 | 1,251 | 1.6 |
| 4,096 | 128 | 5,426 | 871 | 6.2 |
| 4,096 | 256 | 6,133 | 808 | 7.6 |

**No 10x here.** My estimate for 128 streams and 2,048 tokens was wrong on both sides:

- **The baseline is faster:** 68 ms per step, not 105. From 2,048 to 4,096 tokens of prompt it grows by 79 ms for 30 GB of extra reading, or 380 GB/s. VRAM gives 314, so some of the reads must come from the L2 cache: neighbouring streams want the same prompt at about the same time.
- **The new way is slower:** 18.4 ms per step, not 8 to 15. Reading the prompt accounts for about 5 ms of it. The rest does not depend on the prompt. Timed one kernel at a time, the big multiplies take the most (10.5 ms), then the streams' own tokens (4.8 ms) and rounding (3 ms). Those times include a wait after every kernel, so they add up to more than a step.

**Are the answers right?** Reading the prompt together or separately is the same formula, but the scores differ by up to 1.8 and near-ties can fall either way. The cause is the 8-bit rounding of activations, which turns tiny differences into small ones. I checked that with the real weights in numpy, by storing the cache in FP16 or in FP32:

| Activations | Largest difference between scores |
| --- | ---: |
| rounded to 8 bits, as on the card | 1.90 |
| not rounded | 0.02 |

Against the CPU engine, 123 of 127 tokens were the same. The engine with a single stream gets 124.

**Not done yet:** a fair comparison with llama.cpp, on the same file from piece 9. The first run used only its default way of reading a shared prompt, so I don't quote it here. The second line below has to run with and without `LLAMA_KV_ROWS_DISABLE=1`:

```
python -m bench.many --speed --parts --blocks --model qwen3-0.6b-q4k.gguf
llama-batched-bench -m qwen3-0.6b-q4k.gguf -ngl 99 -fa on -b 2048 -ub 512 -c 40960 -kvu -pps -npp 512,2048,4096 -ntg 128 -npl 1,32,128,256
```

Compare with llama.cpp's `S_TG t/s`. It does not sample there, but it copies all scores to the CPU at each step, which its usual setup does too.
