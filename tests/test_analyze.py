import json
import math

import pytest

from finllm import analyze
from finllm.data import Example
from finllm.stats import mcnemar_exact, paired_bootstrap, wilson_ci


def test_wilson_contains_point_estimate_and_shrinks_with_n():
    lo, hi = wilson_ci(74, 100)
    assert lo < 0.74 < hi
    lo2, hi2 = wilson_ci(740, 1000)
    assert (hi2 - lo2) < (hi - lo)
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(3, 8) == pytest.approx(2 * sum(math.comb(11, i) for i in range(4)) / 2 ** 11)


def test_bootstrap_mean_and_interval_order():
    a = [True] * 50 + [False] * 50
    b = [True] * 60 + [False] * 40
    mean, lo, hi = paired_bootstrap(a, b)
    assert mean == pytest.approx(0.10)
    assert lo <= mean <= hi


def test_bootstrap_identical_models_have_zero_diff():
    a = [True, False, True, True]
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0)


def test_bootstrap_length_mismatch():
    with pytest.raises(ValueError):
        paired_bootstrap([True], [True, False])


def test_step_buckets():
    mk = lambda prog: Example("a", "q", "c", 1.0, "1", prog)
    assert analyze.step_bucket(mk("subtract(1, 2)")) == "1 step"
    assert analyze.step_bucket(mk("subtract(1, 2), divide(#0, 2)")) == "2 steps"
    assert analyze.step_bucket(mk("add(1, 2), add(#0, 3), add(#1, 4)")) == "3+ steps"
    assert analyze.step_bucket(mk("table_sum(x, none)")) == "other"


def test_cli_end_to_end(tmp_path, raw_item, monkeypatch, capsys):
    split = tmp_path / "dev.json"
    items = []
    for i in range(6):
        it = json.loads(json.dumps(raw_item)); it["id"] = f"q{i}"; items.append(it)
    split.write_text(json.dumps(items))
    good = tmp_path / "good.jsonl"; bad = tmp_path / "bad.jsonl"
    good.write_text("".join(json.dumps({"id": f"q{i}", "output": "Final answer: 1.6%"}) + "\n" for i in range(6)))
    bad.write_text("".join(json.dumps({"id": f"q{i}", "output": "Final answer: 9%"}) + "\n" for i in range(6)))
    monkeypatch.setattr(analyze, "download", lambda s: split)
    monkeypatch.setattr("sys.argv", ["x", "--split", "dev", f"bad={bad}", f"good={good}"])
    analyze.main()
    out = capsys.readouterr().out
    assert "6 questions scored by every model (reference = bad)" in out
    assert "good" in out and "+100.0 pts" in out and "2 steps" in out
