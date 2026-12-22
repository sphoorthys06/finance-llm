import math
import random

import pytest

from finllm.data import Example, parse_item
from finllm.dpo import dpo_loss, dpo_margin
from finllm.dpo_data import build_pairs, context_numbers, corrupt, final_text_any
from finllm.scorer import is_correct


def logsig(x):
    return -math.log1p(math.exp(-x))


def test_loss_is_log2_when_policy_equals_reference():
    assert dpo_loss(-10, -12, -10, -12, 0.1, logsig) == pytest.approx(math.log(2))


def test_loss_falls_when_policy_prefers_chosen_more():
    base = dpo_loss(-10, -12, -10, -12, 0.1, logsig)
    better = dpo_loss(-8, -14, -10, -12, 0.1, logsig)    # chosen up, rejected down
    worse = dpo_loss(-12, -10, -10, -12, 0.1, logsig)    # preferences flipped
    assert better < base < worse


def test_margin_sign():
    assert dpo_margin(-8, -14, -10, -12) == 4
    assert dpo_margin(-10, -12, -10, -12) == 0


def make_ex(**kw):
    base = dict(id="a", question="q", gold=94.0, answer_text="94",
                context="sales were 5829 and 5735 and 120 in total", program="subtract(5829, 5735)")
    base.update(kw)
    return Example(**base)


def test_context_numbers_dedup_and_clean():
    assert context_numbers("a 1,234 b 1,234 c 0 d 7.5.") == ["1234", "7.5"]


def test_corruptions_are_really_wrong():
    ex = make_ex()
    for seed in range(30):
        got = corrupt(ex, random.Random(seed), "I will work through this step by step.")
        if got:
            kind, text = got
            assert not is_correct(text, ex.gold, ex.answer_text), (kind, text)
            assert text.rstrip().splitlines()[-1].startswith("Final answer:")


def test_stops_early_needs_two_steps_and_is_wrong():
    ex = make_ex(gold=0.01639, answer_text="1.6%", program="subtract(5829, 5735), divide(#0, 5735)")
    kinds = set()
    for seed in range(60):
        got = corrupt(ex, random.Random(seed), "head")
        if got:
            kinds.add(got[0])
            assert not is_correct(got[1], ex.gold, ex.answer_text)
    assert {"stops_early", "wrong_op"} <= kinds


def test_no_percent_scale_kind_because_scorer_accepts_either_scale():
    ex = make_ex(gold=0.01639, answer_text="1.6%", program="subtract(5829, 5735), divide(#0, 5735)")
    kinds = {got[0] for seed in range(100) if (got := corrupt(ex, random.Random(seed), "head"))}
    assert "percent_scale" not in kinds


def test_build_pairs_shapes_and_determinism(raw_item):
    exs = [parse_item(raw_item)]
    p1, kinds, _ = build_pairs(exs, seed=3)
    p2, _, _ = build_pairs(exs, seed=3)
    assert p1 == p2 and len(p1) == 1
    pair = p1[0]
    assert [m["role"] for m in pair["prompt"]] == ["system", "user"]
    assert pair["chosen"] != pair["rejected"]
    assert is_correct(pair["chosen"], exs[0].gold, exs[0].answer_text)
    assert not is_correct(pair["rejected"], exs[0].gold, exs[0].answer_text)
    assert sum(kinds.values()) == 1


def test_evidence_variant_keeps_facts_in_both(raw_item):
    raw_item["qa"]["gold_inds"] = {"text_0": "net sales were 5829 in 2009 ."}
    pair = build_pairs([parse_item(raw_item)], evidence=True)[0][0]
    assert "Relevant facts:" in pair["chosen"] and "Relevant facts:" in pair["rejected"]


def test_unsupported_examples_are_skipped():
    ex = make_ex(gold=None, answer_text="yes", program="greater(1, 2)")
    pairs, _, skipped = build_pairs([ex])
    assert pairs == [] and sum(skipped.values()) == 1


def test_max_pairs(raw_item):
    exs = [parse_item(raw_item)] * 5
    assert len(build_pairs(exs, max_pairs=2)[0]) == 2


def test_final_text_any_percent():
    ex = make_ex(answer_text="1.6%")
    assert final_text_any(0.01639, ex) == "1.64%"
