# Piece 4: shrink the weights to 4 bits

**Code:** `engine/four_bit.py`. **Run:** `python -m engine.four_bit`, or `python generate.py "What is a GPU?" --four-bit`

In decode, every weight is read from VRAM for each token. Fewer bytes per weight means more tokens per second, and larger models fit in 12 GB. This piece converts weights to **Q4_K**, llama.cpp's 4-bit format: 4.5 bits per weight, 3.6 times smaller than BF16.

## The format

256 neighbouring weights of a row become one 144-byte block. Inside it, each group of 32 has its own scale and offset:

```
weight ≈ d * scale * q  -  dmin * low

q          4 bits per weight, 0 to 15
scale, low 6 bits each, per 32 weights
d, dmin    16-bit floats, per 256 weights
```

The scales are quantized too, which is why there are two levels. Per weight that is 4 bits for `q`, 0.375 for the scales and 0.125 for the floats.

## How the code works

- `fit` picks a step and an offset for each group of 32. It tries ten step sizes, rounds, then solves the least-squares line for the rounded values and keeps the best.
- `quantize` rounds those to 6 bits, then chooses `q` last, against the rounded scales that will really be used.
- `restore` does the reverse, for checking.
- `FourBitFile` loads the model with its layer matrices rounded, so the CPU engine can show what 4 bits do to the answers.

## Commands I ran

```
$ python -m engine.four_bit
model.layers.0.mlp.up_proj.weight
  size    6,291,456 bytes -> 1,769,472 bytes
  before  [-0.0425  0.0004 -0.0013  0.013   0.0272 -0.0249]
  after   [-0.0423  0.0033 -0.0032  0.0098  0.0294 -0.0228]
  error   0.54% of the signal

$ python generate.py "What is a GPU? One sentence." --four-bit
A GPU is a parallel processor used to accelerate computations in various applications, such as gaming, scientific simulations, and data processing.

$ python -m unittest tests.test_four_bit
Ran 3 tests
OK
```

## What it costs

Over short English, code and Arabic texts, the 4-bit model picked the same next token as the 16-bit one 89%, 89% and 68% of the time. Small models lose more than large ones. llama.cpp's converter also weighs important weights more heavily than this one does, so there is room to improve.
