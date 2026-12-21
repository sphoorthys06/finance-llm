"""Load the official FinQA splits and turn them into prompt-ready examples.

Source: https://github.com/czyssrs/FinQA (CC-BY-4.0). We use the official
train / dev / test split so our numbers are comparable to the paper.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{split}.json"
SPLITS = {"train": "train", "dev": "dev", "test": "test"}


@dataclass
class Example:
    id: str
    question: str
    context: str          # report text + table, flattened for the model
    gold: float | None    # execution answer (exe_ans), full precision
    answer_text: str      # human-written answer, e.g. "14.1%"
    program: str          # gold program, FLAT form: "subtract(5829, 5735), divide(#0, 5735)"
    evidence: list[str] = field(default_factory=list)  # annotated supporting sentences / table rows


def download(split: str, dest_dir: str | Path = "data/raw") -> Path:
    """Fetch one official split to disk (skips if already there)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{split}.json"
    if not path.exists():
        urllib.request.urlretrieve(BASE_URL.format(split=SPLITS[split]), path)
    return path


def format_table(rows: list[list[str]]) -> str:
    """Flatten a table to pipe-separated lines. Header row first."""
    return "\n".join(" | ".join(str(c).strip() for c in row) for row in rows)


def build_context(item: dict) -> str:
    pre = " ".join(item.get("pre_text", []))
    post = " ".join(item.get("post_text", []))
    table = format_table(item.get("table", []))
    parts = [p for p in (pre, "Table:\n" + table if table else "", post) if p]
    return "\n\n".join(parts)


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _evidence(qa: dict) -> list[str]:
    gi = qa.get("gold_inds")
    if not isinstance(gi, dict):
        return []
    return [" ".join(str(v).split()) for v in gi.values() if str(v).strip()]


def parse_item(item: dict) -> Example:
    qa = item["qa"]
    return Example(
        id=item["id"],
        question=qa["question"].strip(),
        context=build_context(item),
        gold=_to_float(qa.get("exe_ans")),
        answer_text=str(qa.get("answer", "")).strip(),
        program=str(qa.get("program") or qa.get("program_re") or "").strip(),
        evidence=_evidence(qa),
    )


def load_split(path: str | Path, limit: int | None = None) -> list[Example]:
    items = json.loads(Path(path).read_text())
    if limit:
        items = items[:limit]
    return [parse_item(i) for i in items]