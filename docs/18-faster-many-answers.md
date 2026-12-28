# Piece 18: a faster step for many answers

**Code:** `engine/many.py`, `multiply_few` in `engine/prefill.py`, `mul_mat_narrow` in `engine/kernels/prefill.cu`, `store_streams` and `attention_merge` in `engine/kernels/attention.cu`. **Run:** `python -m bench.many --shapes --split --parts` (needs the RTX 3060)

**Result:** for many answers to one prompt, 1.5 to 3.1 times the total writing speed of llama.cpp's fastest setting, now also with 32 answers. [Numbers and conditions](#results).

## The problem

[Piece 10](10-many-answers.md) writes many answers to one prompt at once. One step gives every answer (a "stream") one more token. With 128 or 256 streams it beats llama.cpp's fastest setting, but **with 32 streams it reaches only 0.55 to 0.71 of llama.cpp's speed**. A step costs 10.3 ms with 32 streams and a 512-token prompt, and 14.6 ms with 128 streams: a quarter of the work takes 70% of the time.

- **32 streams pay for 128.** `mul_mat_super` was built for prompts. One block computes 128 rows x 128 tokens, so 32 streams are padded to 128, and three quarters of the result is thrown away.
- **Most of the card is idle in small matrices.** The matrix that writes back into the model's vector gives 8 blocks of that size. The card has 28 SMs, so 20 of them wait.
- **Attention over the prompt has the same problem.** With 32 streams it gives 8 blocks, one per key/value head, and each of them reads all 4,096 positions one after another.
- **594 kernels per step, started one by one.** With 128 streams the CPU needed 4.8 of 17.5 ms just to queue them.

## What changed

**Smaller blocks for the multiply.** `mul_mat_narrow` is the same code with 32 columns per block, and 128 or 64 rows:

| Rows x columns | Threads | Shared memory | Blocks that fit in one SM |
| --- | ---: | ---: | ---: |
| 128 x 128 (`mul_mat_super`) | 512 | 82,944 | 1 |
| 128 x 32 | 256 | 42,240 | 2 |
| 64 x 32 | 128 | 27,904 | 3 |

The price: four narrow blocks fetch the same weights four times where one wide block fetches them once. They run next to each other, so many of those reads can come from the L2 cache.

**The shape is chosen by a small calculation.** The card works in rounds of 28 SMs. `Shape.cost` counts the rounds and multiplies by the work one SM does in a round, and the engine takes the shape with the lowest cost. It assumes that every shape computes equally fast per SM. `--shapes` times them all, and `many.shape` forces one.

Microseconds per multiply on the 3060, Qwen3 0.6B, the first of two runs. Bold is what the engine picks:

| Matrix | Streams | 128 x 128 | 128 x 32 | 64 x 32 | 32 x 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q, K, V | 32 | 48 | 15 | **13** | 16 |
| | 128 | 48 | **33** | 34 | 40 |
| O | 32 | 43 | 15 | **11** | 13 |
| | 128 | 43 | 23 | **21** | 26 |
| Gate, up | 32 | 49 | **20** | 20 | 20 |
| | 128 | 50 | 43 | **44** | 55 |
| Down | 32 | 61 | 23 | **15** | 16 |
| | 128 | 59 | 34 | **31** | 36 |
| Output | 32 | 938 | 327 | **333** | 333 |
| | 128 | 887 | **882** | 965 | 1,251 |

By the calculation 32 x 32 should often have won. It never clearly did, so I removed it. For the other three the choice is within 10% of the best in both runs, also with 64 and 256 streams. The one exception is gate and up with 64 streams in the first run: 28 against 24.

**The prompt is cut into parts.** Attention walks over the prompt and keeps three numbers per query: the largest score m, the sum l and the weighted values o. Two halves of a prompt can do that independently, in different blocks at the same time. `attention_merge` then puts the parts together: the common maximum is `m = max(m_p)`, each part counts with the weight `exp(m_p - m)`, and the answer is `sum(o_p * weight) / sum(l_p * weight)`. That is the exact softmax over the whole prompt, not an approximation. With 32 streams, 7 parts give 56 blocks, and two of them fit in each SM.

Every part is also one more result to store and merge, so more is not always better. `best_parts` weighs the two with a small formula whose two constants I fitted to two `--split` runs. Microseconds per layer in the second run, bold is what the engine now picks:

| Prompt | Streams | 1 part | 2 | 3 | 4 | 7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 32 | 45 | 28 | **23** | 27 | 27 |
| 512 | 128 | **62** | 60 | 62 | 66 | 87 |
| 512 | 256 | **96** | 97 | 109 | 119 | 162 |
| 2,048 | 32 | 131 | 72 | 53 | 59 | **49** |
| 2,048 | 128 | 191 | 163 | **148** | 147 | 159 |
| 2,048 | 256 | 301 | 262 | **261** | 276 | 311 |
| 4,096 | 32 | 247 | 129 | 92 | 103 | **75** |
| 4,096 | 128 | 364 | 301 | **261** | 258 | 257 |
| 4,096 | 256 | 577 | 480 | **459** | 486 | 499 |

4 parts are never clearly the best, so the engine does not consider them. The first run gave nearly the same numbers.

**One graph per step.** As in pieces 12 and 16, all kernels of a step are recorded once, and one call starts them. The arguments of a recorded kernel can't change, so what does change sits in GPU memory in a struct called `Now`: the prompt's length, the number of tokens written so far, the seed and the temperature. The last kernels of the graph raise the count and choose the next tokens, so the CPU does nothing between steps.

**Fewer kernels.** Q, K and V are one multiply, and so are gate and up, as in piece 16. `store_streams` stores all three at once. A layer is 15 kernels instead of 21, and a step 426 instead of 594. The CPU was busy for 4.8 ms per step before, and is now for 0.01 ms.

By that calculation the multiplies of one step have this much work left, as a share of piece 10's:

| Streams | Multiply work left |
| ---: | ---: |
| 32 | 27% |
| 128 | 59% |
| 256 | 80% |

## How the code works

- **`Step`** extends `ReadPrompt` of piece 16. It replaces two things: how to multiply, and what attention is. The rest of the layer is shared.
- **`Shape`** in `prefill.cu` is a template argument of `mul_mat`: weight strips per block, warps next to each other, and tiles per warp. The wide kernels compile from the same code as before.
- **`store_row`** stores one row of 128 numbers. `store_prompt` and `store_streams` both use it and differ in where the row goes.
- `GpuModel` lost its one-kernel-per-step methods, because nothing uses them any more.

## Commands I ran

```
$ python -m unittest tests.test_many tests.test_gpu_model tests.test_one_token tests.test_prefill tests.test_attention
OK
```

These ran on the emulator, which checks results and not speed. `test_small_blocks` checks that every shape gives the same result as `mul_mat_super` to the last bit. The attention tests compare 1, 3 and 7 parts with numpy, and `test_prompt_in_parts` runs the whole model. `test_block_shapes` runs the whole model in every shape.

I also compiled the kernels for the 3060 without a card. `mul_mat_narrow` uses 128 registers, which the table above counts on.

On the 3060, with `REAL_GPU=1`, `tests.test_many` and `tests.test_prefill` pass too.

## Results

Qwen3 0.6B in Q4_K, one prompt shared by all streams, 128 tokens written per stream. Total written tokens per second, two runs each. Ratios use the average of this engine's two runs:

| Prompt | Streams | Piece 10 | Now | llama.cpp | Against llama.cpp's better run | Each stream reads the prompt itself | Gain from sharing |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 32 | 3,105 | **7,324, 7,309** | 4,398, 4,396 | 1.7x | 6,050, 6,029 | 1.2x |
| 512 | 128 | 8,766 | **11,463, 11,439** | 4,941, 4,926 | 2.3x | 7,794, 7,788 | 1.5x |
| 512 | 256 | 10,443 | **12,185, 12,158** | 3,901, 3,884 | 3.1x | 7,992, 8,058 | 1.5x |
| 2,048 | 32 | 2,540 | **6,362, 6,358** | 4,063, 4,059 | 1.6x | 2,876, 2,864 | 2.2x |
| 2,048 | 128 | 6,994 | **9,287, 9,278** | 4,610, 4,594 | 2.0x | 2,028, 2,077 | 4.5x |
| 2,048 | 256 | 8,083 | **9,894, 9,891** | 3,683, 3,665 | 2.7x | 1,767, 1,825 | 5.5x |
| 4,096 | 32 | 2,042 | **5,540, 5,575** | 3,683, 3,675 | 1.5x | 1,597, 1,589 | 3.5x |
| 4,096 | 128 | 5,478 | **7,519, 7,497** | 4,237, 4,227 | 1.8x | 885, 899 | 8.4x |
| 4,096 | 256 | 6,193 | **7,899, 8,103** | 3,405, 3,410 | 2.3x | 825, 825 | 9.7x |

The conditions:

- Discord, VS Code and Chrome did not use the card during this engine's two runs. In the second run Windows Explorer showed up in one sample, at 9%. The two runs agree within 3%. Three more runs with Chrome on the card were about 2 to 3% slower in nearly every row.
- **The two engines were not timed in turns.** llama.cpp is build b12973 with `LLAMA_KV_ROWS_DISABLE=1`, its fastest setting here, from an earlier session on a quiet card. Ten later llama.cpp runs with Chrome on the card were 2 to 8% slower, so I use the earlier ones.
- **This engine ran in WSL, llama.cpp on Windows.** I have not measured how much the two systems differ.
- This engine samples at temperature 0.7 on the GPU. llama.cpp's benchmark does not sample, and copies all scores to the CPU at each step.
- This is writing speed for one small model and one shared prompt. Reading the prompt is not included, and it says nothing about a single answer.

**Is it a 10x?** Not against llama.cpp. The largest factor is the last column: 9.7x with a 4,096-token prompt and 256 streams, against the same engine when every stream reads the prompt for itself. That idea is known: [piece 10](10-many-answers.md) names the papers.

**Are the answers right?** On the same text, the scores after 48 tokens correlate with the CPU engine's by 0.9933 or more, 0.9984 in the median. In 2 of the 48 the best token differs, and there the two candidates are at most 0.10 apart. Piece 10 explains why 8-bit rounding does that.

```
REAL_GPU=1 python -m unittest tests.test_many tests.test_prefill
python -m bench.many --model qwen3-0.6b-q4k.gguf
python -m bench.many --speed --model qwen3-0.6b-q4k.gguf
```

**Still to do:** both engines on Windows, in turns.
