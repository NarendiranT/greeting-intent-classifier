import json
import logging
import sys

import pytest

from harness.cli import main
from logging_config import configure_logging
from predictor import GreetingClassifier


@pytest.fixture(autouse=True)
def isolated_logging(monkeypatch):
    app = logging.getLogger("greeting_classifier")
    monkeypatch.setattr(app, "handlers", [])
    monkeypatch.setattr(app, "propagate", False)
    original = app.level
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    yield
    app.setLevel(original)
    for handler in app.handlers:
        handler.close()


def test_levels_and_safe_fallback(monkeypatch, capsys):
    app = logging.getLogger("greeting_classifier")
    configure_logging()
    assert app.level == logging.INFO
    monkeypatch.setenv("LOG_LEVEL", "dEbUg")
    configure_logging()
    assert app.level == logging.DEBUG
    monkeypatch.setenv("LOG_LEVEL", "private-invalid-value")
    configure_logging()
    assert app.level == logging.INFO
    error = capsys.readouterr().err
    assert "Invalid LOG_LEVEL" in error
    assert "private-invalid-value" not in error


def test_repeated_configuration_emits_once(capsys):
    configure_logging()
    configure_logging()
    logging.getLogger("greeting_classifier.test").info("one event")
    assert capsys.readouterr().err.count("one event") == 1


def test_inference_logs_only_metadata(monkeypatch, capsys, model_path):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    configure_logging()
    model = GreetingClassifier(model_path)
    model.predict("privateAlpha")
    model.predict_batch(["privateBeta", "privateGamma"])
    logs = capsys.readouterr().err
    assert "private" not in logs
    assert logs.count("Prediction duration_ms=") == 1
    assert "coverage=" in logs and "reason=" in logs
    assert logs.count("Batch size=2") == 1
    assert "greeting_routes=0 rag_routes=2" in logs


def test_debug_json_separates_streams(monkeypatch, capsys, model_path):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model-path", str(model_path), "--text", "privateDelta", "--json"],
    )
    assert main() == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["text"] == "privateDelta"
    assert "Model loaded" in err and "DEBUG" in err
    assert "privateDelta" not in err


def test_missing_model_hides_path(monkeypatch, capsys, tmp_path):
    missing = tmp_path / "confidential.joblib"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "--model-path", str(missing), "--text", "privateEcho", "--json"],
    )
    assert main() != 0
    out, err = capsys.readouterr()
    assert not out and "Model artifact missing" in err
    assert "Check the trusted model" in err
    assert all(
        s not in err for s in (str(tmp_path), missing.name, "privateEcho", "Traceback")
    )
