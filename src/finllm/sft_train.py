"""Pure-Python helpers for SFT, kept free of torch so they can be unit-tested.

The key correctness point: loss is computed on the ANSWER tokens only. The prompt
(report text and question) is masked with -100, so the model learns to write
solutions, not to memorise report text.
"""
from __future__ import annotations

IGNORE = -100
END = "<|im_end|>"


def encode(tok, messages: list[dict], max_len: int = 2048) -> dict | None:
    """messages = [system, user, assistant]. Returns input_ids and labels, or None if too long."""
    prompt_text = tok.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    answer_text = messages[-1]["content"] + END
    p = tok(prompt_text, add_special_tokens=False)["input_ids"]
    a = tok(answer_text, add_special_tokens=False)["input_ids"]
    if len(p) + len(a) > max_len:
        return None
    return {"input_ids": p + a, "labels": [IGNORE] * len(p) + a}


def pad_batch(batch: list[dict], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch. Padding is masked out of attention and loss."""
    width = max(len(b["input_ids"]) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        n = width - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * n)
        labels.append(b["labels"] + [IGNORE] * n)
        mask.append([1] * len(b["input_ids"]) + [0] * n)
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}
