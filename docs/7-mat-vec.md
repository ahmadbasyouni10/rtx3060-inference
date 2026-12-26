# Piece 7: the token-writing kernel

**Code:** `engine/kernels/mat_vec.cu`. **Run:** `python -m bench.mat_vec` (needs the RTX 3060)

`y = W·x`: one 4-bit matrix times one token. Decode is almost entirely this operation. In piece 6, writing went through the prompt kernel, which pays for 128 tokens to produce one.

**Try it yourself first.** `exercises/mat_vec.cu` has the inputs unpacked and a TODO where the loop goes. `python -m bench.mat_vec --mine` checks your answer and times it. It fails until the loop is written.

## What limits it

Each weight is read from VRAM and used once. At 314 GB/s and 4.5 bits per weight, about 560 billion weights arrive per second. The card can do about 6,400 billion float operations per second, so the arithmetic has room and memory is the limit. The best possible result is therefore 314 GB/s.

That leads to three choices that differ from piece 5:

- **Activations stay float32.** There is no rounding step, and results are more exact.
- **No tensor cores.** They would sit idle waiting for weights.
- **Many warps loading at once.** A read from VRAM takes hundreds of clock cycles, so bandwidth is only reached with many reads in flight.

## How the code works

It reads the same weight layout as piece 5, so the model is stored once. In that layout a warp's 32 threads read a **strip**: 32 rows x 256 weights.

1. One block takes one strip, which is 32 rows of the output. Its 8 warps split the row lengthwise: warp `i` takes 256-weight groups `i`, `i + 8`, and so on.
2. Each thread owns 4 rows and 8 of every 32 weights in them. It loads 128 bytes of weights, splits them into 4-bit halves and calls `dot4`.
3. Each 32 weights have a scale and an offset. The offset multiplies the sum of the activations, so that sum is computed once and used for all 4 rows.
4. The 4 threads that share a row add their parts with shuffles. The 8 warps then add theirs through shared memory.

`gpu_model.py` picks this kernel when a single token comes in, and the prompt kernel otherwise.

## Commands I ran

```
$ python -m unittest tests.test_mat_vec tests.test_gpu_model
Ran 5 tests
OK
```

These ran on the emulator. They compare the kernel with numpy for rows shorter than, equal to and longer than the 8 warps cover, and then run the whole tiny model.

I also compiled it for the 3060 and counted: about 1,300 instructions per warp for every 4,864 bytes of weights. At full speed that is around 40% of the time memory needs to deliver them, so arithmetic should not be the limit.

**Not done yet:** timing on the 3060. This is the command for it:

```
python -m bench.mat_vec
```
