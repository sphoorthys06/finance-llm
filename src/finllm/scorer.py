"""Score a model answer against FinQA's gold execution answer.

Rules (kept deliberately simple and written down so the number can be defended):
- Parse the text after 'Final answer:'; strip $, commas, units words, and read (x) as -x.
- A trailing % means percent. FinQA stores percent answers as fractions in exe_ans
  (14.1% -> 0.141) while the human answer says "14.1%", so we accept either scale
  when the gold answer text contains '%' or the prediction does.
- Correct if within 0.5% relative or 0.01 absolute (covers rounding to 1-2 decimals).
- No 'Final answer:' line means wrong, and is counted separately as a format failure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Example
from .prompt import extract_final

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def parse_number(text: str | None) -> tuple[float, bool] | None:
    """Return (value, had_percent_sign) or None if no number found."""
    if not text:
        return None
    s = text.strip()
    neg = s.startswith("(") and ")" in s
    m = _NUM_RE.search(s.replace("$", ""))
    if not m:
        return None
    try:
        val = float(m.group(0).replace(",", ""))
    except ValueError:
        return None
    if neg and val > 0:
        val = -val
    return val, "%" in s


def close(a: float, b: float, rel: float = 0.005, abs_: float = 0.01) -> bool:
    return abs(a - b) <= max(abs_, rel * abs(b))


def is_correct(pred_text: str | None, gold: float | None, answer_text: str = "") -> bool:
    if gold is None:
        return False
    parsed = parse_number(extract_final(pred_text or ""))
    if parsed is None:
        return False
    value, pred_pct = parsed
    preds = {value}
    golds = {gold}
    if pred_pct:
        preds.add(value / 100)
    if "%" in answer_text:
        golds.add(gold * 100)
    return any(close(p, g) for p in preds for g in golds)


@dataclass
class Report:
    n: int
    accuracy: float
    format_rate: float
    correct: int
    formatted: int


def score_all(examples: list[Example], outputs: list[str]) -> tuple[Report, list[dict]]:
    if len(examples) != len(outputs):
        raise ValueError("examples and outputs differ in length")
    rows, correct, formatted = [], 0, 0
    for ex, out in zip(examples, outputs):
        has_fmt = extract_final(out) is not None
        ok = is_correct(out, ex.gold, ex.answer_text)
        formatted += has_fmt
        correct += ok
        rows.append({"id": ex.id, "correct": ok, "formatted": has_fmt,
                     "gold": ex.gold, "answer_text": ex.answer_text, "output": out})
    n = len(examples) or 1
    return Report(len(examples), correct / n, formatted / n, correct, formatted), rows
