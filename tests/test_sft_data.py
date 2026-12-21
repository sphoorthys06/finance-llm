import json

import pytest

from finllm.data import Example, parse_item
from finllm.scorer import is_correct
from finllm.sft_data import Unsupported, build, run_program, solution


def test_run_program_steps_and_refs():
    lines, value = run_program("subtract(5829, 5735), divide(#0, 5735)")
    assert lines[0] == "Step 1: 5829 - 5735 = 94"
    assert lines[1].startswith("Step 2: 94 / 5735 = 0.016391")
    assert value == pytest.approx(94 / 5735)


def test_constants():
    _, v = run_program("multiply(3, const_100)")
    assert v == 300
    _, v = run_program("multiply(3, const_m1)")
    assert v == -3


def test_unsupported_ops_and_args():
    with pytest.raises(Unsupported):
        run_program("table_sum(net sales, none)")
    with pytest.raises(Unsupported):
        run_program("add(abc, 2)")
    with pytest.raises(Unsupported):
        run_program("divide(1, 0)")
    with pytest.raises(Unsupported):
        run_program("")


def test_percent_solution_scores_correct(raw_item):
    ex = parse_item(raw_item)
    sol = solution(ex)
    assert sol.endswith("Final answer: 1.64%") or sol.endswith("Final answer: 1.6%")
    assert is_correct(sol, ex.gold, ex.answer_text)
    assert sol.startswith("I will work through")


def test_plain_number_solution():
    ex = Example("a", "q", "c", 94.0, "94", "subtract(5829, 5735)")
    assert solution(ex).endswith("Final answer: 94")


def test_non_numeric_gold_skipped():
    ex = Example("a", "q", "c", None, "yes", "greater(1, 2)")
    with pytest.raises(Unsupported):
        solution(ex)


def test_label_disagreement_dropped():
    ex = Example("a", "q", "c", 999.0, "999", "subtract(5829, 5735)")
    with pytest.raises(Unsupported):
        solution(ex)


def test_build_counts_skips_and_shapes_messages(raw_item):
    good = parse_item(raw_item)
    bad = Example("b", "q", "c", None, "yes", "greater(1, 2)")
    rows, skipped = build([good, bad])
    assert len(rows) == 1 and sum(skipped.values()) == 1
    roles = [m["role"] for m in rows[0]["messages"]]
    assert roles == ["system", "user", "assistant"]
    json.dumps(rows[0])


def test_percent_argument_means_fraction():
    # real case: divide(9896, 23.6%) has exe_ans 41932.2
    _, v = run_program("divide(9896, 23.6%)")
    assert v == pytest.approx(41932.2034, rel=1e-4)


def test_nested_program_rejected_not_misrun():
    with pytest.raises(Unsupported):
        run_program("divide(subtract(10, 12), 12)")


def test_loader_prefers_flat_program(raw_item):
    assert parse_item(raw_item).program == "subtract(5829, 5735), divide(#0, 5735)"


def test_real_dev_cases_from_train():
    ex = Example("a", "q", "c", -0.16667, "-16.7%", "subtract(10, 12), divide(#0, 12)")
    assert solution(ex).endswith("Final answer: -16.67%")
    ex2 = Example("b", "q", "c", 41932.20339, "41932", "divide(9896, 23.6%)")
    assert solution(ex2).endswith("Final answer: 41932.2")


def test_evidence_variant_lists_facts_first():
    ex = Example("a", "q", "c", 94.0, "94", "subtract(5829, 5735)",
                 evidence=["net sales were 5829 in 2009", "x" * 500])
    sol = solution(ex, evidence=True)
    assert sol.index("Relevant facts:") < sol.index("Step 1:") < sol.index("Final answer: 94")
    assert "- net sales were 5829 in 2009" in sol
    assert max(len(line) for line in sol.splitlines()) <= 302
    assert is_correct(sol, ex.gold, ex.answer_text)


def test_evidence_variant_falls_back_without_facts():
    ex = Example("a", "q", "c", 94.0, "94", "subtract(5829, 5735)")
    assert "Relevant facts" not in solution(ex, evidence=True)


def test_plain_variant_unchanged():
    ex = Example("a", "q", "c", 94.0, "94", "subtract(5829, 5735)", evidence=["fact"])
    assert "Relevant facts" not in solution(ex)


def test_gold_inds_parsed(raw_item):
    raw_item["qa"]["gold_inds"] = {"text_0": "net sales were 5829 .", "table_1": "the net sales of 2009 is 5829 ;"}
    assert len(parse_item(raw_item).evidence) == 2


def test_gold_inds_missing_is_empty(raw_item):
    assert parse_item(raw_item).evidence == []