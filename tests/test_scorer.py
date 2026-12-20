import pytest

from finllm.data import Example
from finllm.prompt import extract_final
from finllm.scorer import is_correct, is_correct_strict, parse_number, score_all


def test_extract_final_last_wins():
    assert extract_final("Final answer: 3\nthinking\nFinal answer: 4") == "4"
    assert extract_final("no marker here") is None
    assert extract_final(None) is None


@pytest.mark.parametrize("text,expected", [
    ("$1,234.5", (1234.5, False)),
    ("14.1%", (14.1, True)),
    ("(250)", (-250.0, False)),
    ("-3", (-3.0, False)),
    ("about 7 million", (7.0, False)),
])
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_parse_number_none():
    assert parse_number("unknown") is None
    assert parse_number("") is None
    assert parse_number(None) is None


def test_plain_number_correct():
    assert is_correct("Final answer: 94", 94.0)


def test_rounding_tolerance():
    assert is_correct("Final answer: 14.1", 14.1234)
    assert not is_correct("Final answer: 15", 14.1234)


def test_percent_vs_fraction():
    # gold stored as fraction, answer text says percent
    assert is_correct("Final answer: 1.6%", 0.01639, "1.6%")
    assert is_correct("Final answer: 0.016", 0.01639, "1.6%")


def test_percent_not_accepted_for_plain_amounts():
    assert not is_correct("Final answer: 5900", 59.0, "59")


def test_negative_in_parens():
    assert is_correct("Final answer: (250)", -250.0)


def test_missing_format_is_wrong():
    assert not is_correct("The answer is 94", 94.0)


def test_none_gold_is_wrong():
    assert not is_correct("Final answer: 1", None)


def test_score_all_counts_format_separately():
    exs = [Example("a", "q", "c", 10.0, "10", ""), Example("b", "q", "c", 5.0, "5", "")]
    report, rows = score_all(exs, ["Final answer: 10", "it is 5"])
    assert report.correct == 1 and report.formatted == 1
    assert report.accuracy == 0.5 and report.format_rate == 0.5
    assert rows[1]["formatted"] is False


def test_score_all_length_mismatch():
    with pytest.raises(ValueError):
        score_all([Example("a", "q", "c", 1.0, "1", "")], [])


def test_label_conflict_lenient_vs_strict():
    # real FinQA case: exe_ans 19.2 but human answer 18.6; model said 18.6
    assert is_correct("Final answer: 18.6", 19.2, "18.6")
    assert not is_correct_strict("Final answer: 18.6", 19.2, "18.6")
    assert is_correct_strict("Final answer: 19.2", 19.2, "18.6")


def test_conflict_counted():
    exs = [Example("a", "q", "c", 19.2, "18.6", "")]
    report, rows = score_all(exs, ["Final answer: 18.6"])
    assert report.accuracy == 1.0 and report.strict_accuracy == 0.0
    assert report.label_conflicts == 1 and rows[0]["conflict"] is True


def test_wrong_answer_still_wrong_when_lenient():
    assert not is_correct("Final answer: 3116000", 0.19495, "25%")