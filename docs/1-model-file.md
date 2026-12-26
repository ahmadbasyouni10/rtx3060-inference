# Piece 1: open the model file

**Code:** `engine/model_file.py`. **Run:** `python -m engine.model_file`

Qwen3 0.6B is 596 million learned numbers (**weights**) stored as named matrices. This piece parses the file and hands out any matrix as float32.

## The matrices

A token is a vector of 1,024 numbers (the **hidden size**) as it moves through 28 identical layers. Each layer has two parts: **attention**, where tokens read from earlier tokens, and the **MLP**, which processes each token on its own.

| Matrix | Shape | Job |
| --- | --- | --- |
| `embed_tokens` | 151936 x 1024 | One row per vocabulary entry: token id to vector. Reused at the end to score every possible next token |
| `self_attn.q_proj` | 2048 x 1024 | Queries: 16 heads x 128 |
| `self_attn.k_proj`, `v_proj` | 1024 x 1024 | Keys and values: 8 heads x 128, each shared by two query heads |
| `self_attn.o_proj` | 1024 x 2048 | Merges the 16 heads back to 1,024 |
| `mlp.gate_proj`, `up_proj` | 3072 x 1024 | Widen to 3,072 |
| `mlp.down_proj` | 1024 x 3072 | Back to 1,024 |

Shapes are outputs x inputs. `y = W x` takes the dot product of each row with the input, so 3072 x 1024 maps 1,024 numbers to 3,072. The small `norm` vectors rescale values between steps.

## The file

A `.safetensors` file has three parts:

1. 8 bytes: the length of the index, a little-endian integer.
2. The index, as JSON: name, dtype, shape and byte range of every matrix.
3. The raw data.

The data is **BF16**: the top 16 bits of a float32, so the same range with less precision. Shifting left by 16 converts it back exactly.

The file is memory mapped, so opening it is instant and the disk is read only when a matrix is used.

## Commands I ran

```
$ python -m engine.model_file
...
  model.layers.0.mlp.up_proj.weight                      3072 x 1024
...
596,049,920 weights in total

$ python -m unittest discover tests
Ran 2 tests
OK
```

The tests write a tiny file with known numbers and read it back, so they need no download.
