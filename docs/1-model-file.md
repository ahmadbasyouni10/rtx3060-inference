# Piece 1: open the model file

**Code:** `engine/model_file.py`. **Run:** `python -m engine.model_file`

A model is a set of tables full of numbers. The numbers are called **weights**, and training chose them. Qwen3 0.6B has 596 million.

## Rows and columns

A token travels through the model as a list of 1,024 numbers. A weight table turns one list into another. Take `mlp.up_proj`, which is 3072 x 1024:

- **1024 columns:** one for each number coming in.
- **3072 rows:** one for each number going out.

To get output number 5, go along row 5, multiply each weight by the input number in the same column, and add everything up. Do that for all 3,072 rows and you have the output. That is matrix times vector.

A tiny one, 2 rows x 3 columns:

```
weights        input     output
[1 0 2]         [3]      1*3 + 0*4 + 2*5 = 13
[0 1 1]    x    [4]  =   0*3 + 1*4 + 1*5 =  9
                [5]
```

## The file

1. The first 8 bytes say how long the index is.
2. The index is text. It lists every table's name, shape and position.
3. The rest is the numbers, 2 bytes each.

The 2-byte format is called BF16. It is a normal 4-byte float with the last 2 bytes cut off. `table()` puts two zero bytes back.
