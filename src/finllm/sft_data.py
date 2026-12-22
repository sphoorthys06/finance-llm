"""Turn FinQA gold programs into worked solutions for supervised fine-tuning (SFT).

FinQA annotators wrote a tiny program per question, e.g.
    subtract(5829, 5735), divide(#0, 5735)
We run it ourselves and write each step out in plain text, ending with
'Final answer: ...'. No LLM is involved, so the solutions are exactly as correct as
the labels. Every solution is re-checked with our own scorer; ones that fail are
dropped and counted, never silently kept.

Only the TRAIN split is ever used to build training data.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .data import Example, download, load_split
from .prompt import build_messages
from .scorer import is_correct

OPS = {
    "add": ("+", lambda a, b: a + b),
    "subtract": ("-", lambda a, b: a - b),
    "multiply": ("*", lambda a, b: a * b),
    "divide": ("/", lambda a, b: a / b),
    "exp": ("^", lambda a, b: a ** b),
}
_CALL_RE = re.compile(r"(\w+)\(([^()]*)\)")


class Unsupported(Exception):
    pass


def fmt(x: float, places: int = 6) -> str:
    s = f"{x:.{places}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _arg(token: str, results: list[float]) -> float:
    t = token.strip()
    if t.startswith("#"):
        return results[int(t[1:])]
    if t.startswith("const_"):
        c = t[len("const_"):]
        return -float(c[1:]) if c.startswith("m") else float(c)
    pct = t.endswith("%")  # "23.6%" as an argument means 0.236
    try:
        value = float(t.replace("$", "").replace(",", "").replace("%", ""))
    except ValueError as e:
        raise Unsupported(f"argument {t!r}") from e
    return value / 100 if pct else value


def parse_calls(program: str) -> list[tuple[str, list[str]]]:
    """Split a FLAT FinQA program into (operation, [argument tokens])."""
    if re.search(r"\(\s*\w+\(", program):
        raise Unsupported("nested program (need the flat 'program' field)")
    calls = _CALL_RE.findall(program)
    if not calls:
        raise Unsupported("empty program")
    out = []
    for op, raw in calls:
        if op not in OPS:
            raise Unsupported(f"operation {op!r}")
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) != 2:
            raise Unsupported("expected two arguments")
        out.append((op, parts))
    return out


def run_calls(calls: list[tuple[str, list[str]]]) -> tuple[list[str], list[float]]:
    """Execute parsed calls. Returns (step lines, value of every step)."""
    results: list[float] = []
    lines: list[str] = []
    for i, (op, parts) in enumerate(calls):
        a, b = (_arg(p, results) for p in parts)
        symbol, fn = OPS[op]
        try:
            value = fn(a, b)
        except (ZeroDivisionError, OverflowError) as e:
            raise Unsupported("arithmetic error") from e
        if isinstance(value, complex):
            raise Unsupported("complex result")
        results.append(value)
        lines.append(f"Step {i + 1}: {fmt(a)} {symbol} {fmt(b)} = {fmt(value)}")
    return lines, results


def run_program(program: str) -> tuple[list[str], float]:
    """Execute a FinQA program. Returns (step lines, final value)."""
    lines, results = run_calls(parse_calls(program))
    return lines, results[-1]


def final_text(value: float, ex: Example) -> str | None:
    """Write the final answer the way the human answer does; verify with our scorer."""
    pct = "%" in ex.answer_text
    candidates = [value * 100, value] if pct else [value]
    for c in candidates:
        c = round(c, 2) if abs(c) >= 1 else round(c, 4)
        text = f"{fmt(c, 4)}{'%' if pct else ''}"
        if is_correct(f"Final answer: {text}", ex.gold, ex.answer_text):
            return text
    return None


MAX_FACT_CHARS = 300


def solution(ex: Example, evidence: bool = False) -> str:
    """Worked solution text, or raise Unsupported.

    evidence=True first lists the facts FinQA annotators marked as supporting the answer,
    so the model also learns WHICH numbers to pick, not just how to compute them.
    """
    if ex.gold is None:
        raise Unsupported("non-numeric answer")
    lines, value = run_program(ex.program)
    final = final_text(value, ex)
    if final is None:
        raise Unsupported("program result disagrees with the label")
    steps = "\n".join(lines) + f"\nFinal answer: {final}"
    if evidence and ex.evidence:
        facts = "\n".join(f"- {f[:MAX_FACT_CHARS]}" for f in ex.evidence)
        return f"First I find the relevant facts, then work step by step.\nRelevant facts:\n{facts}\n{steps}"
    return "I will work through this step by step.\n" + steps


def build(examples: list[Example], evidence: bool = False) -> tuple[list[dict], dict[str, int]]:
    rows: list[dict] = []
    skipped: dict[str, int] = {}
    for ex in examples:
        try:
            sol = solution(ex, evidence=evidence)
        except Unsupported as e:
            key = str(e).split(" ")[0] if str(e).startswith(("operation", "argument")) else str(e)
            skipped[key] = skipped.get(key, 0) + 1
            continue
        rows.append({"id": ex.id, "messages": build_messages(ex) + [{"role": "assistant", "content": sol}]})
    return rows, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--evidence", action="store_true", help="list supporting facts before the steps")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    examples = load_split(download("train"), limit=args.limit)
    rows, skipped = build(examples, evidence=args.evidence)
    args.out = args.out or ("data/sft_train_evidence.jsonl" if args.evidence else "data/sft_train.jsonl")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} of {len(examples)} solutions kept -> {args.out}")
    print("skipped:", skipped or "none")
    if rows:
        print("\nSample:\n" + rows[0]["messages"][-1]["content"])


if __name__ == "__main__":
    main()