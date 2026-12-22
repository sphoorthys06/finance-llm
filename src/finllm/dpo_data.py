"""Build preference pairs for DPO: a correct solution (chosen) vs a plausible wrong one (rejected).

Rejected solutions are made by corrupting the gold program in the ways we saw the base
model fail on dev: using the wrong number, using the wrong operation, and stopping before the
last step. (Percent-scale slips are NOT used: our scorer deliberately accepts either scale,
so they would not be wrong by our own metric.) Each rejected answer is re-scored with our
scorer and kept only if it is truly wrong.

Honest caveat: these negatives are synthetic (off-policy). They teach "prefer the correct
computation", but they are not the model's own mistakes. A stronger version samples the
model's own wrong answers; see notes in the README.
Only the TRAIN split is used.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .data import Example, download, load_split
from .prompt import build_messages
from .scorer import is_correct
from .sft_data import (OPS, Unsupported, final_text, fmt, parse_calls, run_calls,
                       solution)

_CTX_NUM = re.compile(r"\d[\d,]*\.?\d*")
SWAP = {"add": "subtract", "subtract": "add", "multiply": "divide", "divide": "multiply"}


def context_numbers(ctx: str) -> list[str]:
    seen, out = set(), []
    for m in _CTX_NUM.findall(ctx):
        t = m.rstrip(".,")
        if t and t not in seen and float(t.replace(",", "")) != 0:
            seen.add(t)
            out.append(t.replace(",", ""))
    return out


def _literal_slots(calls) -> list[tuple[int, int]]:
    """Positions (call index, arg index) holding plain numbers, not #refs or constants."""
    slots = []
    for i, (_, parts) in enumerate(calls):
        for j, tok in enumerate(parts):
            if not tok.startswith(("#", "const_")):
                slots.append((i, j))
    return slots


def _render(calls, ex: Example, head: str, drop_last: bool = False) -> str | None:
    lines, results = run_calls(calls)
    value = results[-2] if drop_last else results[-1]
    if drop_last:
        lines = lines[:-1]
    final = final_text_any(value, ex)
    return f"{head}\n" + "\n".join(lines) + f"\nFinal answer: {final}"


def final_text_any(value: float, ex: Example) -> str:
    """Format a (possibly wrong) value the same way a correct answer would be written."""
    pct = "%" in ex.answer_text
    v = value * 100 if pct else value
    v = round(v, 2) if abs(v) >= 1 else round(v, 4)
    return f"{fmt(v, 4)}{'%' if pct else ''}"


def corrupt(ex: Example, rng: random.Random, head: str) -> tuple[str, str] | None:
    """Return (kind, wrong solution text) or None if no valid corruption was found."""
    calls = parse_calls(ex.program)
    kinds = ["wrong_number", "wrong_op"]
    if len(calls) >= 2:
        kinds.append("stops_early")
    rng.shuffle(kinds)
    nums = context_numbers(ex.context)
    for kind in kinds:
        try:
            text = _make(kind, calls, ex, rng, nums, head)
        except Unsupported:
            continue
        if text and not is_correct(text, ex.gold, ex.answer_text):
            return kind, text
    return None


def _make(kind, calls, ex, rng, nums, head):
    new = [(op, list(parts)) for op, parts in calls]
    if kind == "wrong_number":
        slots = _literal_slots(new)
        if not slots or len(nums) < 2:
            return None
        i, j = rng.choice(slots)
        options = [n for n in nums if n != new[i][1][j]]
        if not options:
            return None
        new[i][1][j] = rng.choice(options)
        return _render(new, ex, head)
    if kind == "wrong_op":
        idx = [i for i, (op, _) in enumerate(new) if op in SWAP]
        if not idx:
            return None
        i = rng.choice(idx)
        new[i] = (SWAP[new[i][0]], new[i][1])
        return _render(new, ex, head)
    if kind == "stops_early":
        return _render(new, ex, head, drop_last=True)
    return None


def build_pairs(examples: list[Example], evidence: bool = False, seed: int = 0,
                max_pairs: int | None = None) -> tuple[list[dict], Counter, Counter]:
    pairs: list[dict] = []
    kinds: Counter = Counter()
    skipped: Counter = Counter()
    for ex in examples:
        if max_pairs and len(pairs) >= max_pairs:
            break
        try:
            chosen = solution(ex, evidence=evidence)
        except Unsupported as e:
            skipped[str(e).split(" ")[0]] += 1
            continue
        lines = chosen.splitlines()
        cut = next(i for i, l in enumerate(lines) if l.startswith("Step 1:"))
        head = "\n".join(lines[:cut])      # intro line, plus the facts block in the evidence variant
        rng = random.Random(f"{seed}-{ex.id}")
        bad = corrupt(ex, rng, head)
        if bad is None:
            skipped["no_corruption"] += 1
            continue
        kind, rejected = bad
        kinds[kind] += 1
        pairs.append({"id": ex.id, "kind": kind,
                      "prompt": build_messages(ex), "chosen": chosen, "rejected": rejected})
    return pairs, kinds, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", action="store_true", help="match the SFT evidence variant")
    ap.add_argument("--max-pairs", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    examples = load_split(download("train"))
    random.Random(1).shuffle(examples)
    pairs, kinds, skipped = build_pairs(examples, evidence=args.evidence, max_pairs=args.max_pairs)
    out = args.out or ("data/dpo_pairs_evidence.jsonl" if args.evidence else "data/dpo_pairs.jsonl")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("".join(json.dumps(p) + "\n" for p in pairs))
    print(f"{len(pairs)} pairs -> {out}")
    print("kinds:", dict(kinds))
    print("skipped:", dict(skipped) or "none")
    if pairs:
        p = pairs[0]
        print(f"\n[{p['kind']}] REJECTED:\n{p['rejected']}\n\nCHOSEN:\n{p['chosen']}")


if __name__ == "__main__":
    main()
