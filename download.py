"""Download Qwen3 0.6B (1.5 GB) into models/."""

import urllib.request
from pathlib import Path

SOURCE = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/"
FOLDER = Path("models/Qwen3-0.6B")

FOLDER.mkdir(parents=True, exist_ok=True)
for name in ("config.json", "tokenizer.json", "model.safetensors"):
    if not (FOLDER / name).exists():
        print("downloading", name)
        partial = FOLDER / (name + ".partial")
        urllib.request.urlretrieve(SOURCE + name, partial)
        partial.rename(FOLDER / name)
print("ready:", FOLDER)
