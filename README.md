# rtx3060-inference

A language model engine, built from scratch for one graphics card: the RTX 3060 12 GB. It can open a model file and turn text into tokens.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python download.py                      # Qwen3 0.6B, 1.5 GB, once
python -m engine.model_file             # list what is inside
python -m engine.tokenizer "any text"   # see its tokens
python -m unittest discover tests
```

## Pieces

Each one is a pull request with its own readme.

| | Piece | Status |
| --- | --- | --- |
| 1 | [Open the model file](docs/1-model-file.md) | done |
| 2 | [Text to tokens and back](docs/2-tokenizer.md) | done |
| 3 | The whole model on the CPU, as the answer key | |
| 4 | Shrink the weights to 4 bits | |
| 5 | The prompt-reading kernel: matrix x matrix | |
| 6 | The whole model on the GPU | |
| 7 | The token-writing kernel: matrix x vector | |
| 8 | Flash Attention for the 3060 | |
| 9 | Qwen3 8B, and a fair race with llama.cpp | |
