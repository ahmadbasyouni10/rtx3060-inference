# Piece 14: a tighter weight layout

**Code:** `Scales` and `RowScales` in `engine/kernels/common.h`, `to_strips` in `engine/four_bit.py`. **Run:** `python measure.py --speed --parts` (needs the RTX 3060)

On the 3060, Qwen3 8B now writes about as fast as llama.cpp: 66 to 70 tokens per second, against 68.6. Qwen3 0.6B writes 545, against 407.

## The problem

Writing is limited by how fast the weights arrive, so every byte costs time. The Q4_K format has 144 bytes for 256 weights, 4.5 bits per weight. But since piece 5, my own layout on the GPU used 152 bytes, 4.75 bits per weight:

| Per 256 weights | Q4_K | My layout until now |
| --- | --- | --- |
| Weights, 4 bits each | 128 bytes | 128 bytes |
| 16 scales and minimums, 6 bits each | 12 bytes | 16 bytes, one byte each |
| `d` and `dmin` | 4 bytes, FP16 | 8 bytes, float32 |

I had unpacked these for convenience. For Qwen3 8B that is 4.49 GB to read per token instead of 4.26, so 5.6% more. At about 316 GB/s, the extra 0.24 GB takes 0.75 ms of the 15.6 ms per token. llama.cpp keeps the 144 bytes.

`bench.mat_vec` hid this from me, because it counts the bytes of the Q4_K file and not the bytes the kernel really read. Its 299 GB/s were really 316.

## The change

Everything a row needs besides its weights now fits into 16 bytes, which a thread fetches with one load:

```
x, y, z    4 numbers of 6 bits each, and a spare byte at the top
the three spare bytes together    4 more numbers of 6 bits
w          d and dmin in FP16
```

It holds exactly the same numbers as before, so results don't change. This isn't the byte order of the Q4_K file, but one that takes fewer instructions to undo: `spread` moves four 6-bit numbers into the four bytes of a word, and the rest of the kernel works as it did.

The price is arithmetic: about 9% more instructions in `mat_vec`. By my count, arithmetic takes about half of the time that memory needs, so there is room.

The prompt kernel reads the same layout. It is limited by arithmetic, not memory, but it unpacks each row only once per 256 weights and uses it for 64 tokens. I expect no real change there, and `measure.py --speed` will show it.

One more thing: `norm_mat_vec_gated` is held to 64 registers per thread. It has 512 threads per block, so two blocks fit on an SM instead of one. The compiler manages this without moving anything to memory.

## Commands I ran

```
$ python -m unittest tests.test_four_bit tests.test_prefill tests.test_mat_vec tests.test_one_token tests.test_attention tests.test_gpu_model tests.test_many tests.test_gguf
OK
```

These ran on the emulator, and all of them read weights through the new layout.

## On the 3060

`measure.py --speed` and `llama-bench` in turns, same files, nothing else heavy on the GPU. Tokens per second, mine in WSL and llama.cpp on Windows:

| | This engine, run 1 and 2 | llama.cpp, run 1 and 2 |
| --- | --- | --- |
| Qwen3 8B, write 128 | 68.8, 65.7 | 68.6, 68.6 |
| Qwen3 8B, read 512 | **2,658**, **2,541** | 2,264, 2,244 |
| Qwen3 8B, read 2,048 | **2,495**, **2,381** | 2,178, 2,181 |
| Qwen3 0.6B, write 128 | **546**, **544** | 406, 407 |
| Qwen3 0.6B, read 512 | **18,717**, **18,689** | 17,565, 17,527 |
| Qwen3 0.6B, read 2,048 | 16,104, 16,085 | **17,111**, **17,041** |

A third run of the 8B wrote 69.5. The run with 65.7 was slower at reading too, so something may have disturbed it. Until that is repeated, 8B writing is a tie.

I expected no change in reading prompts, but the big multiply takes about 3% longer (159 ms instead of 155 for 512 tokens). Unpacking the scales is not free after all when arithmetic is the limit.
