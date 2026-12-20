"""One prompt format used by every stage, so stages stay comparable."""
from __future__ import annotations

import re

from .data import Example

SYSTEM = (
    "You are a careful financial analyst. Read the report excerpt and answer the question. "
    "Work step by step, using only numbers from the excerpt. "
    "End with one final line in exactly this form: Final answer: <number>. "
    "For percentages write the number followed by %."
)

_FINAL_RE = re.compile(r"final answer\s*:\s*(.+)", re.IGNORECASE)


def user_message(ex: Example) -> str:
    return f"{ex.context}\n\nQuestion: {ex.question}"


def build_messages(ex: Example) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(ex)},
    ]


def extract_final(text: str) -> str | None:
    """Text after the LAST 'Final answer:' line, or None if the format was not followed."""
    matches = _FINAL_RE.findall(text or "")
    return matches[-1].strip() if matches else None
