# rtx3060-inference

A language model engine, built from scratch for one graphics card: the RTX 3060 12 GB. It runs Qwen3 on the CPU or the GPU.

| Tokens per second | This engine | llama.cpp | |
| --- | --- | --- | --- |
| Qwen3 8B, read 512 | **2,820** | 2,279 | 24% faster |
| Qwen3 8B, read 2,048 | **2,628** | 2,204 | 19% faster |
| Qwen3 8B, write 128 | **71.1** | 69.6 | 2% faster |
| Qwen3 0.6B, read 512 | **21,594** | 17,922 | 20% faster |
| Qwen3 0.6B, read 2,048 | **17,997** | 17,116 | 5% faster |
| Qwen3 0.6B, write 128 | **510** | 407 | 25% faster |

One RTX 3060 12 GB, the same Q4_K weights in both engines, one user, average of two runs each, taken in turns, with 0% other load on the GPU before and after every run. This engine ran in WSL, llama.cpp b12973 on Windows with its Flash Attention on (`llama-bench -ngl 99 -fa 1 -p 512,2048 -n 128`). I have not measured how much the two systems differ.

More in [piece 16](docs/16-fuller-rounds.md). Reading is taking in a prompt, writing is producing new tokens one by one.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python download.py                      # Qwen3 0.6B, 1.5 GB, once
python generate.py "What is a GPU?"
python -m unittest discover tests

pip install -r requirements-gpu.txt     # the rest needs the RTX 3060
python -m bench.prefill                 # check and time the prompt-reading kernel
python generate.py "What is a GPU?" --gpu
python measure.py                       # GPU answers against the CPU, then speed
python -m bench.mat_vec                 # check and time the token-writing kernel
python -m bench.attention               # check and time attention
python -m bench.many                    # 128 answers at once
```

## Repeat the race

Both engines run the same converted file, because a Q4_K_M file mixes 4-bit and 6-bit matrices and this engine reads only 4-bit ones ([why](docs/9-race.md)). For the 0.6B model, in WSL or Linux with an RTX 3060 12 GB:

```bash
curl -L -o models/Qwen3-0.6B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf
python -m engine.gguf models/Qwen3-0.6B-Q4_K_M.gguf models/qwen3-0.6b-q4k.gguf
python measure.py --speed --model models/qwen3-0.6b-q4k.gguf
llama-bench -m models/qwen3-0.6b-q4k.gguf -ngl 99 -fa 1 -p 512,2048 -n 128
```

`llama-bench` came from llama.cpp's [release b12973](https://github.com/ggml-org/llama.cpp/releases/tag/b12973), `llama-b12973-bin-win-cuda-12.4-x64.zip`. The 8B model works the same way, with `Qwen3-8B-Q4_K_M.gguf` from `unsloth/Qwen3-8B-GGUF`. Files behind those links can change, so these are the SHA-256 checksums of the ones I used:

```
ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a  Qwen3-0.6B-Q4_K_M.gguf
120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4  Qwen3-8B-Q4_K_M.gguf
```

Close other programs that use the GPU first. A browser or a chat app is enough to change the numbers by several percent.

## How a question becomes an answer

```
"What is a GPU?"
      |   engine/tokenizer.py     text -> token numbers
      v
[3838, 374, 264, 22670, 30]
      |   engine/gpu_model.py    28 layers of attention and MLP
      v
one score for each of 151,936 possible next tokens
      |   generate.py             take the highest score, add it to the text, repeat
      v
"A GPU is ..."
```

## Pieces

Each one is a pull request with its own readme.

| | Piece | Status |
| --- | --- | --- |
| 1 | [Open the model file](docs/1-model-file.md) | done |
| 2 | [Text to tokens and back](docs/2-tokenizer.md) | done |
| 3 | [The whole model on the CPU, as the answer key](docs/3-reference.md) | done |
| 4 | [Shrink the weights to 4 bits](docs/4-four-bit.md) | done |
| 5 | [The prompt-reading kernel: matrix x matrix](docs/5-prefill-kernel.md) | done |
| 6 | [The whole model on the GPU](docs/6-gpu-model.md) | done |
| 7 | [The token-writing kernel: matrix x vector](docs/7-mat-vec.md) | done |
| 8 | [Flash Attention for the 3060](docs/8-flash-attention.md) | done |
| 9 | [Qwen3 8B, and a fair race with llama.cpp](docs/9-race.md) | done |
| 10 | [Many answers from one prompt](docs/10-many-answers.md) | done |
| 11 | [Start fewer kernels per token](docs/11-fewer-starts.md) | done |
| 12 | [One call per token](docs/12-one-graph.md) | done |
| 13 | [No small kernels between the big ones](docs/13-no-small-kernels.md) | done |
| 14 | [Every byte counts: a tighter weight layout](docs/14-tight-weights.md) | done |
| 15 | [Smaller blocks for the token-writing kernel](docs/15-smaller-blocks.md) | done, no clear gain |
| 16 | [Read prompts in fuller rounds](docs/16-fuller-rounds.md) | done |
| 17 | [The right block size for each matrix](docs/17-block-per-matrix.md) | done |
| 18 | [A faster step for many answers](docs/18-faster-many-answers.md) | done, quiet run to come |
