# rtx3060-inference

A small language model engine, built from scratch for one graphics card: the RTX 3060 12 GB.

It is built in pieces, one pull request each. Piece 1 can open a model file and list the tables of numbers inside.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python download.py              # Qwen3 0.6B, 1.5 GB, once
python -m engine.model_file     # list what is inside
python -m unittest discover tests
```

| | Piece | Status |
| --- | --- | --- |
| 1 | [Open the model file](docs/1-model-file.md) | works |
| 2 | Text to tokens and back | |
| 3 | The whole model on the CPU, as the answer key | |
| 4 | Shrink the weights to 4 bits | |
| 5 | Matrix x vector on the GPU, for writing tokens | |
| 6 | Attention and the small steps on the GPU | |
| 7 | Matrix x matrix on the GPU, for reading prompts | |
| 8 | Qwen3 8B, and a comparison with llama.cpp | |
