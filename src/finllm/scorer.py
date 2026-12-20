"""Score a model answer against FinQA's gold execution answer.

Rules (kept deliberately simple and written down so the number can be defended):
- Parse the text after 'Final answer:'; strip $, commas, units words, and read (x) as -x.
- A trailing % means percent. FinQA stores percent answers as fractions in exe_ans
  (14.1% -> 0.141) while the human answer says "14.1%", so we accept either scale
  when the gold answer text contains '%' or the prediction does.
- Correct if within 0.5% relative or 0.01 absolute (covers rounding to 1-2 decimals).
- FinQA has label noise: in some rows the computed value (exe_ans) and the human-written
  answer disagree. `is_correct` accepts a match to EITHER; `is_correct_strict` uses exe_ans only.
  Report both, and the count of rows where the two labels conflict.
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


def _candidates(value: float, pct: bool) -> set[float]:
    return {value, value / 100} if pct else {value}


def _gold_candidates(gold: float | None, answer_text: str, strict: bool) -> set[float]:
    out: set[float] = set()
    if gold is not None:
        out.add(gold)
        if "%" in answer_text:
            out.add(gold * 100)
    if not strict:
        human = parse_number(answer_text)
        if human is not None:
            out |= _candidates(*human)
            if "%" in answer_text:
                out.add(human[0])
    return out


def _check(pred_text: str | None, gold: float | None, answer_text: str, strict: bool) -> bool:
    parsed = parse_number(extract_final(pred_text or ""))
    if parsed is None:
        return False
    golds = _gold_candidates(gold, answer_text, strict)
    return any(close(p, g) for p in _candidates(*parsed) for g in golds)


def is_correct(pred_text: str | None, gold: float | None, answer_text: str = "") -> bool:
    """Lenient: matches exe_ans or the human answer."""
    return _check(pred_text, gold, answer_text, strict=False)


def is_correct_strict(pred_text: str | None, gold: float | None, answer_text: str = "") -> bool:
    """Strict: matches exe_ans only (the official FinQA execution answer)."""
    return _check(pred_text, gold, answer_text, strict=True)


@dataclass
class Report:
    n: int
    accuracy: float
    format_rate: float
    correct: int
    formatted: int
    strict_accuracy: float = 0.0
    label_conflicts: int = 0


def score_all(examples: list[Example], outputs: list[str]) -> tuple[Report, list[dict]]:
    if len(examples) != len(outputs):
        raise ValueError("examples and outputs differ in length")
    rows, correct, formatted, strict, conflicts = [], 0, 0, 0, 0
    for ex, out in zip(examples, outputs):
        has_fmt = extract_final(out) is not None
        ok = is_correct(out, ex.gold, ex.answer_text)
        ok_strict = is_correct_strict(out, ex.gold, ex.answer_text)
        human = parse_number(ex.answer_text)
        conflict = (ex.gold is not None and human is not None
                    and not any(close(h, g) for h in _candidates(*human)
                                for g in _gold_candidates(ex.gold, ex.answer_text, True)))
        formatted += has_fmt
        correct += ok
        strict += ok_strict
        conflicts += conflict
        rows.append({"id": ex.id, "correct": ok, "strict": ok_strict, "conflict": conflict,
                     "formatted": has_fmt,
                     "gold": ex.gold, "answer_text": ex.answer_text, "output": out})
    n = len(examples) or 1
    return Report(len(examples), correct / n, formatted / n, correct, formatted,
                  strict / n, conflicts), rows