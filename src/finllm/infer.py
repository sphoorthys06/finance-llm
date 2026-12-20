"""Batched greedy generation, shared by every notebook so stages are measured identically."""
from __future__ import annotations

from .prompt import build_messages


def generate(model, tok, examples, batch_size=4, max_new_tokens=384, max_prompt_tokens=3000):
    import torch

    outputs = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i:i + batch_size]
        prompts = [
            tok.apply_chat_template(build_messages(e), tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
            for e in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_prompt_tokens).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        outputs += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{min(i + batch_size, len(examples))}/{len(examples)}", flush=True) if (i // batch_size) % 10 == 0 else None
    return outputs
