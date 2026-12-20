import json

from finllm.data import build_context, load_split, parse_item
from finllm.prompt import build_messages


def test_parse_item(raw_item):
    ex = parse_item(raw_item)
    assert ex.id == "ABC/2009/page_1.pdf-1"
    assert ex.gold == 0.01639
    assert ex.answer_text == "1.6%"
    assert "subtract" in ex.program


def test_context_has_text_and_table(raw_item):
    ctx = build_context(raw_item)
    assert "net sales were" in ctx and "Table:" in ctx and "5829 | 5735" in ctx
    assert ctx.index("net sales were") < ctx.index("Table:") < ctx.index("amounts are")


def test_load_split_and_limit(tmp_path, raw_item):
    p = tmp_path / "dev.json"
    p.write_text(json.dumps([raw_item, raw_item]))
    assert len(load_split(p)) == 2
    assert len(load_split(p, limit=1)) == 1


def test_messages_shape(raw_item):
    msgs = build_messages(parse_item(raw_item))
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "Question:" in msgs[1]["content"]


def test_missing_exe_ans():
    item = {"id": "x", "pre_text": [], "post_text": [], "table": [],
            "qa": {"question": "q", "answer": "yes", "exe_ans": "yes"}}
    assert parse_item(item).gold is None
