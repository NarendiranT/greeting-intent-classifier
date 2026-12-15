import json
import sys

from harness.cli import main


def test_single_json(monkeypatch, capsys, model_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model-path", str(model_path), "--text", "Hello", "--json"],
    )
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["text"] == "Hello"
    assert result["recommended_route"] in {"greeting", "rag"}


def test_batch_json_preserves_order(monkeypatch, capsys, model_path, tmp_path):
    texts = ["Hello", "Explain sorting", "Hello again"]
    output = tmp_path / "predictions.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cli",
            "--model-path",
            str(model_path),
            "--batch",
            *texts,
            "--json",
            "--output",
            str(output),
        ],
    )
    assert main() == 0
    results = json.loads(capsys.readouterr().out)
    assert [r["text"] for r in results] == texts
    assert json.loads(output.read_text()) == results


def test_blank_input_fails(monkeypatch, capsys, model_path):
    monkeypatch.setattr(
        sys, "argv", ["cli", "--model-path", str(model_path), "--text", " ", "--json"]
    )
    assert main() != 0
    captured = capsys.readouterr()
    assert not captured.out
    assert "blank" in captured.err
