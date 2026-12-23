import pytest

from finllm.data import Example
from finllm.grpo import R_NO_ANSWER, group_advantages, reward, trim_at_eos

EX = Example("a", "q", "c", 94.0, "94", "subtract(5829, 5735)")


def test_reward_levels():
    assert reward("Step 1: ...\nFinal answer: 94", EX) == 1.0
    assert reward("Final answer: 95", EX) == 0.0
    assert reward("I ran out of room while", EX) == R_NO_ANSWER


def test_advantages_zero_mean_and_ordered():
    adv = group_advantages([1.0, 0.0, 0.0, 1.0])
    assert sum(adv) == pytest.approx(0, abs=1e-9)
    assert adv[0] > 0 > adv[1]
    assert adv[0] == pytest.approx(adv[3])


def test_uniform_group_has_no_signal():
    assert group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert group_advantages([0.0, 0.0]) == [0.0, 0.0]


def test_single_correct_gets_big_push():
    adv = group_advantages([1.0, 0.0, 0.0, 0.0])
    assert adv[0] > 1.5 and all(a < 0 for a in adv[1:])


def test_trim_at_eos():
    assert trim_at_eos([5, 6, 99, 7, 8], 99) == ([5, 6, 99], True)
    assert trim_at_eos([5, 6, 7], 99) == ([5, 6, 7], False)
