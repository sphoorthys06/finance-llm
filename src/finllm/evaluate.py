"""Score a predictions file. Usage:
    python -m finllm.evaluate --split dev --preds outputs/base_dev.jsonl
The jsonl has one {"id": ..., "output": ...} per line.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import download, load_split
from .scorer import score_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--preds", required=True)
    args = ap.parse_args()

    examples = load_split(download(args.split))
    preds = {}
    for line in Path(args.preds).read_text().splitlines():
        row = json.loads(line)
        preds[row["id"]] = row["output"]
    examples = [e for e in examples if e.id in preds]
    if not examples:
        raise SystemExit("no ids in the predictions file match this split")
    report, _ = score_all(examples, [preds[e.id] for e in examples])
    print(f"n={report.n}  accuracy={report.accuracy:.1%}  format_rate={report.format_rate:.1%}")


if __name__ == "__main__":
    main()
