import json

import pytest

from predictor import GreetingClassifier
from schemas import PredictionResult


@pytest.fixture
def classifier(model_path):
    return GreetingClassifier(model_path)


def test_single_prediction_preserves_input(classifier):
    result = classifier.predict("  Hello there! ")
    assert isinstance(result, PredictionResult)
    assert result.text == "  Hello there! "
    assert result.intent == {0: "non_greeting", 1: "greeting"}[result.predicted_label]
    assert result.vocabulary_coverage == 1


def test_batch_agrees_with_single_predictions(classifier):
    texts = ["Explain sorting", "Hello", "Hello xyzabc123"]
    batch = classifier.predict_batch(texts)
    assert [r.text for r in batch] == texts
    for result in batch:
        single = classifier.predict(result.text)
        assert result.predicted_label == single.predicted_label
        assert result.greeting_probability == pytest.approx(single.greeting_probability)
        assert result.recommended_route == single.recommended_route
    assert batch[-1].vocabulary_coverage == 0.5
    assert batch[-1].routing_reason == "partial_vocabulary_coverage"


def test_probabilities_are_json_serializable(classifier):
    result = classifier.predict("Explain gravity")
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    probabilities = [data["non_greeting_probability"], data["greeting_probability"]]
    assert all(0 <= p <= 1 for p in probabilities)
    assert sum(probabilities) == pytest.approx(1)
    assert data["confidence"] == pytest.approx(probabilities[result.predicted_label])


@pytest.mark.parametrize(
    "text,error", [("", ValueError), ("  ", ValueError), (None, TypeError)]
)
def test_invalid_message(classifier, text, error):
    with pytest.raises(error):
        classifier.predict(text)


def test_unknown_vocabulary_routes_to_rag(classifier):
    result = classifier.predict("xyzabc123")
    assert result.is_out_of_vocabulary
    assert result.vocabulary_coverage == 0
    assert result.recommended_route == "rag"
    assert result.routing_reason == "unknown_vocabulary"


@pytest.mark.parametrize(
    "threshold,route,reason",
    [
        (0.91, "rag", "low_greeting_probability"),
        (0.90, "greeting", "high_confidence_greeting"),
    ],
)
def test_greeting_threshold_is_inclusive(
    model_path, monkeypatch, threshold, route, reason
):
    model = GreetingClassifier(model_path, greeting_threshold=threshold)
    # Control both model outputs while keeping real feature extraction and routing.
    monkeypatch.setattr(model._classifier, "predict", lambda features: [1])
    monkeypatch.setattr(
        model._classifier, "predict_proba", lambda features: [[0.1, 0.9]]
    )
    result = model.predict("Hello")
    assert result.predicted_label == 1
    assert result.vocabulary_coverage == 1
    assert result.is_low_confidence == (route == "rag")
    assert result.recommended_route == route
    assert result.routing_reason == reason
