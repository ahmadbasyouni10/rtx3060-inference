"""Writes expected.json with Hugging Face Transformers, the implementation we trust. Only needed to add new cases.

pip install torch transformers, then: python tests/make_expected.py
"""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FOLDER = "models/Qwen3-0.6B"
TEXTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "It's 12345.67 dollars,   isn't it?\r\n\n  I'LL pay\t\ttomorrow…  ",
    "مرحبا كيف حالك؟ 你好，世界 👩‍💻🚀 cafe\u0301 ÅΩ",
    "<|im_start|>user\nhi<|im_end|>\n<think>",
    " ",
    "",
]
MESSAGES = ["What is a GPU? One sentence.", "اكتب جملة عن القمر", "Write a Python function that reverses a string."]


def main():
    tokenizer = AutoTokenizer.from_pretrained(FOLDER)
    model = AutoModelForCausalLM.from_pretrained(FOLDER, dtype=torch.float32).eval()
    chats = []
    for message in MESSAGES:
        text = tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt = tokenizer(text, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            scores = model(prompt).logits[0, -1]
            answer = model.generate(prompt, max_new_tokens=40, do_sample=False, temperature=None, top_p=None, top_k=None)
        chats.append({
            "message": message,
            "prompt": prompt[0].tolist(),
            "scores": [round(s, 4) for s in scores[::1000].tolist()],
            "answer": answer[0, prompt.shape[1]:].tolist(),
        })
    texts = [{"text": t, "tokens": tokenizer(t)["input_ids"]} for t in TEXTS]
    Path("tests/expected.json").write_text(json.dumps({"texts": texts, "chats": chats}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
