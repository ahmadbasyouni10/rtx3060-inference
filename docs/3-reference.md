# Piece 3: the whole model on the CPU

**Code:** `engine/reference.py`, `generate.py`. **Run:** `python generate.py "What is a GPU?"`

Qwen3 0.6B in 92 lines of numpy. It is slow and exists to be right: every GPU kernel later is checked against it.

## The forward pass

`x` has one row of 1,024 numbers per token. Each of the 28 layers adds two corrections to it:

```
x = x + attention(norm(x))
x = x + mlp(norm(x))
```

**Attention** lets a token read from earlier ones:

```
Q = x Wq     what this token is looking for
K = x Wk     what each token can be found by
V = x Wv     what each token hands over
output = softmax(Q Kᵀ / √128) V
```

`Q Kᵀ` scores every pair of tokens. Softmax turns a row of scores into shares that sum to 1, and the output is that weighted average of V. Dividing by √128 keeps the scores in a range where softmax is not all-or-nothing. Future tokens get a score of minus infinity, so their share is 0.

Details specific to Qwen3:

- **16 query heads, 8 key/value heads.** Each head attends separately with 128 numbers. Two query heads share one K and V, which halves the cache.
- **RoPE.** Q and K are rotated by an angle that depends on position, so their dot product depends on the distance between the two tokens.
- **Q and K are normalised** before the rotation.

**The MLP** works on each token alone: `(silu(x·Wgate) * (x·Wup))·Wdown`. It widens to 3,072 numbers, uses one half to gate the other, and shrinks back.

After layer 28, the last token's vector is multiplied with the embedding matrix. That gives one score (a **logit**) for each of 151,936 vocabulary entries. `generate.py` takes the highest and repeats.

## Prefill, decode and the KV cache

K and V of past tokens never change, so they are kept: that is the **KV cache**. It splits the work into two phases:

- **Prefill** reads the whole prompt at once. `x` has many rows, so every weight matrix is used many times per read. The limit is arithmetic.
- **Decode** writes one token at a time. `x` has one row, so every weight is read from memory and used once. The limit is memory bandwidth.

The two phases need different kernels, which is why pieces 5 and 7 are separate.

## Commands I ran

```
$ python generate.py "What is a GPU? One sentence."
A GPU is a parallel processor used to accelerate computations in graphics and scientific applications.

prefill 20 tokens in 6.30 s, decode 12.4 tokens/s

$ python -m unittest tests.test_reference
Ran 3 tests in 12.093s
OK
```

That was a 4-core cloud machine, and the first read includes loading weights from disk.

The tests compare with Hugging Face Transformers on three chats, one in Arabic. 152 scores per chat agree to within 0.002, and up to 40 tokens of each answer are identical. A third test checks that reading a prompt whole, in chunks or token by token gives the same result, which is what the KV cache must guarantee.
