# Piece 2: text to tokens and back

**Code:** `engine/tokenizer.py`. **Run:** `python -m engine.tokenizer "any text"`

The model works on token ids. A **token** is a chunk of bytes with an entry in a vocabulary of about 151,000. " the" is 279. This piece is **byte-pair encoding** (BPE), written from scratch.

## How the code works

`encode(text)`:

1. **Special tokens first.** Markers such as `<|im_start|>` are cut out and mapped directly, so they are never split.
2. **Cut into words.** A regular expression from the model's own `tokenizer.json` separates words, single digits, punctuation and spaces. No token crosses these cuts.
3. **Merge.** `split_word` starts from single bytes. The model ships a ranked list of 151,387 pairs. The best-ranked pair present is joined, and that repeats until no pair in the word is on the list. The result is cached per word.
4. **Look up** the id of each remaining chunk.

`decode(tokens)` maps ids to bytes and joins the bytes before converting to text. The order matters: one emoji or Arabic letter can be spread over several tokens, and half of it is not valid text.

`chat_prompt` wraps a message in the format Qwen3 was trained on. The empty `<think>` block asks it to answer directly.

## Commands I ran

```
$ python -m engine.tokenizer "Kernels multiply matrices"
     42  'K'
  42329  'ernels'
  30270  ' multiply'
  35195  ' matrices'

$ python -m unittest discover tests
Ran 4 tests
OK
```

The tests compare with tokens recorded from Hugging Face Transformers (`tests/make_expected.py` records them). Separately, I compared 5,080 texts of code, docs, Arabic, Chinese, emoji and random characters with Hugging Face's tokenizer. There were no differences.
