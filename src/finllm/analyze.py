"""Compare model outputs on the same questions, with uncertainty. No GPU needed.

    python -m finllm.analyze --split dev --limit 300 \
        base=outputs/base_dev300.jsonl sft=outputs/sft_evidence_dev300.jsonl grpo=outputs/grpo_grpo_compare_dev300.jsonl

The FIRST model is the reference; every other row shows its difference to it.
Each jsonl line is {"id": ..., "output": ...}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import Example, download, load_split
from .scorer import is_correct, is_correct_strict
from .prompt import extract_final
from .sft_data import Unsupported, parse_calls
from .stats import mcnemar_exact, paired_bootstrap, wilson_ci


def step_bucket(ex: Example) -> str:
    try:
        n = len(parse_calls(ex.program))
    except Unsupported:
        return "other"
    return "1 step" if n == 1 else "2 steps" if n == 2 else "3+ steps"


def load_preds(path: str) -> dict[str, str]:
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["id"]] = row["output"]
    return out


def judge(examples: list[Example], preds: dict[str, str]) -> dict[str, list[bool]]:
    return {
        "correct": [is_correct(preds[e.id], e.gold, e.answer_text) for e in examples],
        "strict": [is_correct_strict(preds[e.id], e.gold, e.answer_text) for e in examples],
        "formatted": [extract_final(preds[e.id]) is not None for e in examples],
    }


def common_examples(examples: list[Example], all_preds: dict[str, dict[str, str]]) -> list[Example]:
    ids = set.intersection(*(set(p) for p in all_preds.values()))
    return [e for e in examples if e.id in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=None, help="use only the first N questions of the split")
    ap.add_argument("models", nargs="+", help="name=path.jsonl (first one is the reference)")
    args = ap.parse_args()

    named = [m.split("=", 1) for m in args.models]
    all_preds = {name: load_preds(path) for name, path in named}
    examples = common_examples(load_split(download(args.split), limit=args.limit), all_preds)
    if not examples:
        raise SystemExit("no questions are shared by all the files")
    verdicts = {name: judge(examples, p) for name, p in all_preds.items()}
    ref = named[0][0]
    n = len(examples)
    print(f"{n} questions scored by every model (reference = {ref})\n")
    print(f"{'model':10s} {'accuracy':>9s} {'95% CI':>15s} {'strict':>7s} {'format':>7s}   vs {ref}: diff [95% CI]  p")
    for name, _ in named:
        v = verdicts[name]
        k = sum(v["correct"])
        lo, hi = wilson_ci(k, n)
        line = (f"{name:10s} {k / n:9.1%} [{lo:5.1%},{hi:5.1%}] {sum(v['strict']) / n:7.1%} "
                f"{sum(v['formatted']) / n:7.1%}")
        if name != ref:
            a, b = verdicts[ref]["correct"], v["correct"]
            d, dlo, dhi = paired_bootstrap(a, b)
            only_a = sum(x and not y for x, y in zip(a, b))
            only_b = sum(y and not x for x, y in zip(a, b))
            line += f"   {d * 100:+5.1f} pts [{dlo * 100:+5.1f},{dhi * 100:+5.1f}]  p={mcnemar_exact(only_a, only_b):.3f}"
        print(line)

    print("\nAccuracy by number of reasoning steps in the gold program:")
    buckets: dict[str, list[int]] = {}
    for i, e in enumerate(examples):
        buckets.setdefault(step_bucket(e), []).append(i)
    print(f"{'':10s}" + "".join(f"{b + f' (n={len(ix)})':>16s}" for b, ix in sorted(buckets.items())))
    for name, _ in named:
        c = verdicts[name]["correct"]
        print(f"{name:10s}" + "".join(f"{sum(c[i] for i in ix) / len(ix):16.1%}" for _, ix in sorted(buckets.items())))
    print("\nIntervals and p-values describe sampling noise only. 'p' is McNemar's exact test on the questions where the two models disagree.")


if __name__ == "__main__":
    main()
