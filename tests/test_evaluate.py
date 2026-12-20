import json

from finllm import evaluate


def test_cli_scores_matching_ids(tmp_path, raw_item, monkeypatch, capsys):
    split = tmp_path / "dev.json"
    split.write_text(json.dumps([raw_item]))
    preds = tmp_path / "p.jsonl"
    preds.write_text(json.dumps({"id": raw_item["id"], "output": "Final answer: 1.6%"}) + "\n")
    monkeypatch.setattr(evaluate, "download", lambda s: split)
    monkeypatch.setattr("sys.argv", ["x", "--split", "dev", "--preds", str(preds)])
    evaluate.main()
    assert "accuracy=100.0%" in capsys.readouterr().out
