# Piece 9: Qwen3 8B, and a fair race with llama.cpp

**Code:** `engine/gguf.py`, small changes in `engine/gpu_model.py`. **Run:** `python -m engine.gguf in.gguf out.gguf`

The engine can now load llama.cpp's own model files (**GGUF**). That makes two things possible: Qwen3 8B, and a race in which both engines run exactly the same weights.

## Why the file has to be converted

A file labelled Q4_K_M is a mix. Most matrices are Q4_K, but some are stored with 6 bits (Q6_K), including the one that scores the next token. My kernels read only Q4_K. If I converted those quietly inside my engine, it would have fewer bytes to read than llama.cpp and the race would be unfair.

So `engine/gguf.py` rewrites the file itself: every matrix becomes Q4_K and everything else stays the same. Both engines then load that one file.

## How the code works

- `GgufFile` reads the description, the index and the numbers. It offers the same functions as `ModelFile`, so the rest of the engine does not know the difference.
- `restore_six_bit` unpacks Q6_K.
- `convert` writes the new file.
- **All matrices are 4-bit now.** Until piece 8 the embedding matrix was BF16: 311 MB to read for every written token, more than all the 4-bit layers together. The finding came from the thread that is looking for larger speedups. It is 88 MB now, and `mat_vec` does the scoring.
- Larger models have a separate output matrix, and 4 query heads per key/value head instead of 2. Both are handled.

Qwen3 8B takes about 4.6 GB for the weights and 0.6 GB for a KV cache of 4,096 tokens.

## Commands I ran

```
$ python -m engine.gguf Qwen3-0.6B-Q4_K_M.gguf qwen3-0.6b-q4k.gguf
qwen3-0.6b-q4k.gguf: rewrote 29 of 310 tables, 341 MB

$ python generate.py "What is a GPU? One sentence." --model qwen3-0.6b-q4k.gguf
A GPU is a powerful computing device designed to accelerate data processing and rendering tasks.

$ python -m unittest tests.test_gguf tests.test_gpu_model
Ran 6 tests
OK
```

I then loaded the converted file in llama.cpp on the CPU (llama-cpp-python 0.3.38). It accepted the file and wrote the same 16 tokens as my CPU engine for that question. The scores for the first token have a correlation of 0.997. They are not identical because llama.cpp also rounds the activations.

## On the 3060

Qwen3 8B answers sensibly on the card. For the 0.6B model, `measure.py` compares next-token scores between the GPU and the CPU engine on three questions, with correlations of 0.998, 0.995 and 0.998.

On the second question the two engines picked different tokens: `Here` on the GPU and `Sure` on the CPU, which the CPU scores only 0.28 apart. I checked whether the kernel's rounding of activations to 8 bits explains it. With that rounding added to the CPU engine, tiny changes to the input (1 part in 2,000) moved the gap between the two tokens from -0.27 to +0.61, and `Here` won in 2 of 10 runs. The correlations fell to between 0.995 and 0.998. Without the rounding, the same changes moved nothing. The GPU's gap of -0.23 is inside that range, so this is a near-tie that rounding can tip and not a sign of a wrong kernel. llama.cpp also has these two within 0.11 of each other.

## The race

Both engines ran the same converted files on the same 3060, with nothing else heavy on the GPU, llama.cpp (b12973) with its own Flash Attention switched on. Tokens per second, average of two runs:

| | This engine | llama.cpp | Difference |
| --- | --- | --- | --- |
| Qwen3 8B, read 512 | **2,715** | 2,221 | 22% faster |
| Qwen3 8B, read 2,048 | **2,547** | 2,147 | 19% faster |
| Qwen3 8B, write 128 | 58.5 | **67.9** | 14% slower |
| Qwen3 0.6B, read 512 | **18,560** | 17,515 | 6% faster |
| Qwen3 0.6B, read 2,048 | 15,811 | **16,675** | 5% slower |
| Qwen3 0.6B, write 128 | 215 | **398** | 46% slower |

**One difference is left:** my engine ran in WSL and llama.cpp on Windows itself. I have not measured what that changes.

Reading the 8B model is ahead. Writing is behind on both models. The 8B weights that a written token needs are about 4.3 GB, which takes 13.6 ms at 314 GB/s. llama.cpp takes 14.7 ms per token and this engine 17.1. Piece 11 works on that gap.

Flash Attention (piece 8) is what makes long prompts possible: reading 2,048 tokens with the 0.6B model went from 778 to 15,864 tokens per second.

The commands:

```
llama-bench -m qwen3-0.6b-q4k.gguf -ngl 99 -fa 1 -p 512,2048 -n 128
python measure.py --speed --parts --model qwen3-0.6b-q4k.gguf
```

Then the same two commands with the 8B file. `measure.py` prints the same three numbers as `llama-bench`: tokens per second for reading 512 tokens, reading 2,048 tokens and writing 128.
