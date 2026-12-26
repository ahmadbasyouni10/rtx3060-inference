# Piece 13: no small kernels between the big ones

**Code:** `mat_vec_add`, `norm_mat_vec`, `norm_mat_vec_gated` in `engine/kernels/mat_vec.cu`, `attention_step` in `attention.cu`, `engine/one_token.py`. **Run:** `python measure.py --speed --parts` (needs the RTX 3060)

On the 3060 this alone took Qwen3 8B from 63.9 to 64.3 written tokens per second, in a single run. That is much less than I had hoped for. Piece 14 found the larger loss.

## The problem

After piece 12, Qwen3 8B needs 15.6 ms per token and llama.cpp 14.6. Reading the weights takes about 14.3 ms of that, going by the fastest matrix in `bench.mat_vec`. The rest goes to the time when no weights are being read.

Look at `add_norm`. It handles 4,096 numbers, almost no work. But a kernel has to load, wait for memory, add up over all threads, and store, and each of those waits is a good part of a microsecond. All that time the memory, which is the real limit, has nothing to do. Every layer had four such kernels besides attention's own math: `store_one` and two `add_norm`, plus the pause at every hand-over.

## The idea

Let the big kernels do the small steps while they are writing their results anyway.

`x += y` is easy: the multiply adds its 32 rows to `x` instead of storing them in `y`.

The norm, `x / rms(x) * scale`, is harder. `rms(x)` depends on all of `x`, and one block only knows 32 numbers. Two facts help:

1. Each block can leave the sum of squares of its 32 numbers behind. The next kernel adds those up: 128 numbers instead of 4,096.
2. `1 / rms(x)` is one factor for the whole vector, and a multiply is linear: `W · (v / rms) = (W · v) / rms`. So the next kernel can start with `x * scale` right away and apply the factor at the very end.

So there is no kernel for the norm any more.

## How the code works

A layer is five kernels, down from eight:

| Kernel | What it does |
| --- | --- |
| `norm_mat_vec` | Q, K and V, divided by the rms |
| `attention_step` | puts the token into the cache, then attention |
| `mat_vec_add` | output of attention, added to `x`, prepared for the next norm |
| `norm_mat_vec_gated` | both halves of the MLP |
| `mat_vec_add` | output of the MLP, added to `x`, prepared for the next norm |

- **`attention_step`** has one block per cache head. Its first warps normalise and rotate the new query, key and value and write them to VRAM. After a barrier, all threads of the block see them, and attention runs as before.
- That makes 182 kernels per token for the 8B model instead of 291, and 142 for the 0.6B instead of 227.

`measure.py --parts` now also times every kernel inside a graph of its own. The older list waits after each kernel, which adds about 20 µs to each and hides what matters here.

## Commands I ran

```
$ python -m unittest tests.test_one_token tests.test_gpu_model tests.test_attention tests.test_mat_vec tests.test_prefill tests.test_many tests.test_gguf
OK
```

These ran on the emulator. `test_one_token` compares the new multiplies with numpy, and checks that `attention_step` leaves exactly the same cache and answer as the separate kernels.

I also compiled them for the 3060. The multiplies move no registers to memory. My first version of `norm_mat_vec` multiplied by the scale inside its inner loop, which more than doubled the instructions. That is why `mat_vec_add` prepares `x * scale` instead.

## On the 3060

`python measure.py --speed` with Qwen3 8B, one run: writing 64.3 tokens per second, against 63.9 with piece 12. The first idea, that the memory idles during small kernels, was right in direction but too large in size: 109 kernels less per token saved about 0.1 ms, close to the 1 µs that `bench.starts` gives for each kernel in a graph.
