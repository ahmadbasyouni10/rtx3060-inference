# Piece 6: the whole model on the GPU

**Code:** `engine/gpu_model.py`, `engine/kernels/steps.cu`. **Run:** `python generate.py "What is a GPU?" --gpu`

Everything Qwen3 needs besides the big multiplies, written as small kernels, plus the Python that starts them in order. The aim here is a complete, correct model. Speed comes in pieces 7 and 8.

## How the code works

`gpu_model.py` runs on the CPU and does no math. A forward pass starts about 560 kernels. Starting one only puts it in a queue, so the CPU waits once, at the end, when it copies the scores back. Compare `forward`, `attention` and `feed_forward` with `reference.py`: they are the same steps.

| Step | Kernel |
| --- | --- |
| Token id to vector | `embed` |
| Normalise a row | `rms_norm` |
| Every multiply by a 4-bit matrix | `quantize_super`, then `mul_mat_super` (piece 5) |
| Normalise Q and K, then rotate them by position (RoPE) | `norm_rotate` |
| Put V in the KV cache | `store_values` |
| `softmax(Q Kᵀ / √128) V` | `attention_direct` |
| `silu(gate) * up` | `apply_gate` |
| `x = x + ...` | `add` |
| Score all 151,936 possible next tokens | `score` |

`attention_direct` is the one to read. One block handles one query of one head:

1. Each of its 128 threads scores every 128th past token.
2. The block finds the maximum and turns scores into shares.
3. Each thread then computes one of the 128 output numbers.

A prompt is read in chunks of 512 tokens. All buffers are allocated once, at startup.

## What is slow on purpose

- **Writing.** The kernel from piece 5 always handles 128 tokens. Writing sends one and pays for 128. Piece 7 fixes that.
- **Attention on long texts.** Every query reads its head's whole KV cache again. Piece 8 fixes that.

## Memory

The KV cache is float32: 28 layers x 2 x 8 heads x 128 numbers x 4 bytes = 229 KB per token, so 940 MB for 4,096 tokens.

(Piece 8 later halves this and replaces `norm_rotate`, `store_values` and `attention_direct`.)

## Commands I ran

```
$ python -m unittest tests.test_gpu_model
Ran 4 tests
OK
```

That builds a tiny random model with Qwen3's structure, runs every kernel and compares each token with `reference.py`. It passed on the emulator. An earlier copy of the same kernels also passed on the 3060. The card rejected the first version: it asked for 100 KB of shared memory and the 3060 allows 99. `gpu.py` now reads the limit from the card, and the emulator enforces it.

With the real Qwen3 0.6B weights I ran the small kernels on the emulator and did the big multiplies in numpy, because emulating those takes too long. For "What is a GPU?" it wrote `A **GPU (Graphics Processing Unit)**`, and its next-token scores had a correlation of 0.998 with the CPU engine.

**Not done yet:** the real model on the 3060. These are the commands for it:

```
python generate.py "What is a GPU?" --gpu
python measure.py --parts
```

`measure.py` compares GPU and CPU answers, measures reading and writing speed, and with `--parts` shows the time per kernel.
