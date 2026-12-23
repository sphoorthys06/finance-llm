"""Pure helpers for GRPO (reinforcement learning with a verifiable reward).

Idea: for each question the model writes several answers. A program (our scorer) checks each
final number, so the reward is objective: no human or judge model is needed. Answers that beat
their own group's average get pushed up; ones below it get pushed down.
"""
from __future__ import annotations

import math

from .data import Example
from .prompt import extract_final
from .scorer import is_correct

R_CORRECT = 1.0
R_WRONG = 0.0
R_NO_ANSWER = -0.2   # never reached "Final answer:" (rambling or cut off): a small penalty


def reward(output: str, ex: Example) -> float:
    if extract_final(output) is None:
        return R_NO_ANSWER
    return R_CORRECT if is_correct(output, ex.gold, ex.answer_text) else R_WRONG


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float]:
    """(r - mean) / (std + eps). All-equal groups have no signal and return zeros."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    if std < 1e-8:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


def trim_at_eos(ids: list[int], eos_id: int) -> tuple[list[int], bool]:
    """Keep tokens up to and including the first EOS. Returns (ids, ended_with_eos)."""
    if eos_id in ids:
        return ids[: ids.index(eos_id) + 1], True
    return ids, False
