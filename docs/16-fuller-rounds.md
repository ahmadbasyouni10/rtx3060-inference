# Piece 16: read prompts in fuller rounds

**Code:** `engine/prompt.py`, `store_prompt`, `attention_prompt`, `gate_prompt` and `add_norm` in `engine/kernels/`. **Run:** `python measure.py --speed` (needs the RTX 3060)

On the 3060, this makes the engine faster than llama.cpp on all six numbers of the race.

## The problem

Reading 2,048 tokens with Qwen3 0.6B is the one number where llama.cpp is still clearly ahead: about 17,100 tokens per second against 16,100.

**Rounds that are nearly empty.** The prompt kernel cuts its result into blocks of 128 rows x 128 tokens, and one block fills one of the card's 28 SMs. So the card works in rounds of 28 blocks. For 512 tokens, the matrix for K in the 0.6B model gives 32 blocks: one full round, and one with 4 blocks and 24 idle SMs. It takes as long as 56 blocks would.

**Kernel starts.** Reading 512 tokens still starts about 560 kernels one by one. At about 7 µs each, that is up to 4 ms of roughly 32.

## What changed

**Matrices with the same input are multiplied as one.** Piece 11 already placed Q, K and V behind each other in memory, and gate and up too. For 512 tokens:

| Qwen3 0.6B | Blocks | Rounds before | Rounds now |
| --- | --- | --- | --- |
| Q, K, V | 64, 32, 32 | 3 + 2 + 2 | 5 |
| Gate, up | 96, 96 | 4 + 4 | 7 |

By this count the multiplies of the 0.6B model should need 12% less time, and those of the 8B model 4% less. The two matrices that write back into the model's vector, 32 blocks each in the 0.6B, have no partner and keep their nearly empty round.

**Fewer other kernels.** Queries, keys and values are stored by one kernel, `store_prompt`, and `add_norm` does `add` and the next `rms_norm`. A layer is 13 kernels instead of 20.

**A graph for full pieces.** A prompt is read 512 tokens at a time, and every full piece takes the same kernels. They are recorded once as a graph, as in piece 12. The position comes from memory: it sits right behind the token numbers. The last piece of a prompt is usually shorter and has a different number of blocks, so its kernels are still started one by one.

## How the code works

- **`ReadPrompt`** builds the list of kernels for a given number of tokens. It has a `launch` method of its own that keeps the kernels instead of starting them, so the functions of piece 5 work unchanged.
- After the merged multiply, a token's queries, keys and values are next to each other: `[token][queries, keys, values][128]`. `store_prompt` gives each warp one row of 128 numbers and works out what kind it is.
- The same goes for `gate_prompt` with `[token][gate, up][wide]`.
- The separate kernels stay, because the many-answers engine of piece 10 uses them.

## Commands I ran

```
$ python -m unittest tests.test_gpu_model tests.test_one_token tests.test_attention tests.test_mat_vec tests.test_prefill tests.test_many
OK
```

These ran on the emulator. `test_gpu_model` reads prompts of 9, 130 and more than 512 tokens and compares every token with the CPU engine, so both the graph's list and the shorter lists are covered.

## The race on the 3060

| Tokens per second | This engine | llama.cpp | |
| --- | --- | --- | --- |
| Qwen3 8B, read 512 | **2,820** | 2,279 | 24% faster |
| Qwen3 8B, read 2,048 | **2,628** | 2,204 | 19% faster |
| Qwen3 8B, write 128 | **71.1** | 69.6 | 2% faster |
| Qwen3 0.6B, read 512 | **21,594** | 17,922 | 20% faster |
| Qwen3 0.6B, read 2,048 | **17,997** | 17,116 | 5% faster |
| Qwen3 0.6B, write 128 | **510** | 407 | 25% faster |

One RTX 3060 12 GB, the same Q4_K weights in both engines, one user, average of two runs each, taken in turns, with 0% other load on the GPU before and after every run. This engine ran in WSL, llama.cpp b12973 on Windows with its Flash Attention on (`llama-bench -ngl 99 -fa 1 -p 512,2048 -n 128`). I have not measured how much the two systems differ.

- **Reading** got faster than with piece 14: from about 18,700 to 21,594 tokens per second for 512 tokens on the 0.6B model, and from about 16,100 to 17,997 for 2,048.
- **The lead in writing with the 8B is small.** The runs were 71.0 and 71.1 against 69.6 and 69.6, so it repeats, but it is only 2%.
- **Writing with the 0.6B got slower**, from 545 with piece 14 to 510. The change to 4 warps in piece 15 is the suspect. Piece 17 looks into it.

`python measure.py` with the 0.6B model folder: the same next token as the CPU engine on all three questions, correlations of 0.998, 0.997 and 0.999.
