"""Inference using a trusted, already fitted greeting pipeline."""

from collections.abc import Sequence
from dataclasses import replace
from math import isclose
from numbers import Real
from pathlib import Path
from time import perf_counter_ns

import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from schemas import PredictionResult

MODEL_PATH = Path(__file__).resolve().parent / "models" / "greeting_pipeline.joblib"


def _load_pipeline(path: Path) -> Pipeline:
    """Deserialize only application-controlled artifacts. Joblib can execute code."""
    try:
        with path.open("rb") as stream:
            model = joblib.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Greeting model not found: {path}") from exc
    except OSError as exc:
        raise OSError(f"Cannot read greeting model {path}: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Corrupt or incompatible Joblib artifact: {path}") from exc

    if not isinstance(model, Pipeline) or len(model.steps) != 2:
        raise ValueError(f"Expected a two-step scikit-learn Pipeline: {path}")
    vectorizer, classifier = model.steps[0][1], model.steps[1][1]
    if not (
        isinstance(vectorizer, CountVectorizer)
        and vectorizer.input == "content"
        and isinstance(classifier, LogisticRegression)
        and all(
            callable(getattr(model, method, None))
            for method in ("predict", "predict_proba")
        )
    ):
        raise ValueError(
            "Expected CountVectorizer and LogisticRegression with prediction methods"
        )
    try:
        check_is_fitted(vectorizer, "vocabulary_")
        check_is_fitted(
            classifier, ["classes_", "coef_", "intercept_", "n_features_in_"]
        )
    except ValueError as exc:
        raise ValueError(f"Pipeline is not fitted: {path}") from exc
    if sorted(model.classes_.tolist()) != [0, 1]:
        raise ValueError(f"Expected labels 0 and 1, got {model.classes_!r}")
    size = len(vectorizer.vocabulary_)
    if (
        not size
        or classifier.n_features_in_ != size
        or classifier.coef_.shape != (1, size)
    ):
        raise ValueError("Incompatible vocabulary and classifier dimensions")
    return model


class GreetingClassifier:
    """Load once per instance. Never accept a model path from a prediction request."""

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        greeting_threshold: float = 0.90,
        max_input_length: int = 10000,
        max_batch_size: int = 1000,
    ) -> None:
        if isinstance(greeting_threshold, bool) or not isinstance(
            greeting_threshold, Real
        ):
            raise TypeError("greeting_threshold must be a real number")
        if not 0.5 <= greeting_threshold <= 1.0:
            raise ValueError("greeting_threshold must be finite and in [0.5, 1.0]")
        for name, value in (
            ("max_input_length", max_input_length),
            ("max_batch_size", max_batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be positive")
        self.greeting_threshold = float(greeting_threshold)
        self.max_input_length = max_input_length
        self.max_batch_size = max_batch_size
        model = _load_pipeline(Path(model_path))
        self._vectorizer, self._classifier = model[0], model[1]
        self._analyze = self._vectorizer.build_analyzer()
        self._columns = {int(label): i for i, label in enumerate(model.classes_)}

    def predict(self, text: str) -> PredictionResult:
        """Predict one message without modifying its original text."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: Sequence[str]) -> list[PredictionResult]:
        """Validate the full batch first. Each result carries amortized latency."""
        if isinstance(texts, (str, bytes, bytearray)) or not isinstance(
            texts, Sequence
        ):
            raise TypeError(
                "Expected a sequence of messages, not a single string or bytes"
            )
        if not 1 <= len(texts) <= self.max_batch_size:
            raise ValueError(f"Batch must contain 1 to {self.max_batch_size} messages")
        messages = list(texts)
        for i, text in enumerate(messages):
            if not isinstance(text, str):
                raise TypeError(f"Message {i} must be a string")
            if len(text) > self.max_input_length:
                raise ValueError(
                    f"Message {i} exceeds {self.max_input_length} characters"
                )
            if not text.strip():
                raise ValueError(f"Message {i} cannot be empty or blank")

        start = perf_counter_ns()
        try:
            features = self._vectorizer.transform(messages)
            labels = self._classifier.predict(features)
            scores = self._classifier.predict_proba(features)
            results = [
                self._result(
                    text,
                    int(label),
                    float(row[self._columns[1]]),
                    float(row[self._columns[0]]),
                )
                for text, label, row in zip(messages, labels, scores, strict=True)
            ]
        except Exception as exc:
            raise RuntimeError("Greeting inference failed") from exc
        elapsed_ms = (perf_counter_ns() - start) / 1_000_000
        return [
            replace(result, inference_latency_ms=elapsed_ms / len(messages))
            for result in results
        ]

    def _result(
        self, text: str, label: int, greeting: float, other: float
    ) -> PredictionResult:
        """Count repeated analyzed features and apply routing rules in priority order."""
        if label not in self._columns or not (
            0 <= greeting <= 1
            and 0 <= other <= 1
            and isclose(greeting + other, 1.0, abs_tol=1e-7)
        ):
            raise ValueError("Unexpected classifier label or probabilities")
        features = list(self._analyze(text))
        known = sum(feature in self._vectorizer.vocabulary_ for feature in features)
        coverage = known / len(features) if features else 0.0
        confidence = greeting if label == 1 else other
        if not known:
            reason = "unknown_vocabulary"
        elif coverage < 1:
            reason = "partial_vocabulary_coverage"
        elif label == 0:
            reason = "predicted_non_greeting"
        elif greeting < self.greeting_threshold:
            reason = "low_greeting_probability"
        else:
            reason = "high_confidence_greeting"
        return PredictionResult(
            text=text,
            predicted_label=label,
            intent="greeting" if label == 1 else "non_greeting",
            confidence=confidence,
            greeting_probability=greeting,
            non_greeting_probability=other,
            greeting_threshold=self.greeting_threshold,
            is_low_confidence=confidence < self.greeting_threshold,
            is_out_of_vocabulary=known == 0,
            vocabulary_coverage=coverage,
            recommended_route="greeting"
            if reason == "high_confidence_greeting"
            else "rag",
            routing_reason=reason,
            inference_latency_ms=0.0,
        )
