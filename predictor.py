"""Inference using a trusted, already fitted greeting pipeline."""

import logging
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

logger = logging.getLogger(f"greeting_classifier.{__name__}")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "greeting_pipeline.joblib"


def _load_pipeline(path: Path) -> Pipeline:
    """Deserialize only application-controlled artifacts. Joblib can execute code."""
    try:
        with path.open("rb") as stream:
            model = joblib.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Greeting model not found. Check the model path."
        ) from exc
    except OSError as exc:
        raise OSError("Cannot read greeting model. Check file permissions.") from exc
    except Exception as exc:
        raise ValueError(
            "Corrupt or incompatible Joblib artifact. Restore the trusted model."
        ) from exc

    if not isinstance(model, Pipeline) or len(model.steps) != 2:
        raise ValueError("Expected a two-step scikit-learn Pipeline.")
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
        raise ValueError("Pipeline is not fitted.") from exc
    if sorted(model.classes_.tolist()) != [0, 1]:
        raise ValueError("Expected model labels 0 and 1.")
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
        start = perf_counter_ns()
        try:
            model = _load_pipeline(Path(model_path))
            self._vectorizer, self._classifier = model[0], model[1]
            self._analyze = self._vectorizer.build_analyzer()
            self._columns = {int(label): i for i, label in enumerate(model.classes_)}
        except FileNotFoundError:
            logger.error("Model artifact missing")
            raise
        except OSError:
            logger.error("Model artifact unreadable")
            raise
        except ValueError:
            logger.error("Invalid or incompatible model artifact")
            raise
        except Exception as exc:
            logger.error("Model initialization failed (%s)", type(exc).__name__)
            raise RuntimeError(
                "Model initialization failed. Check the trusted pipeline."
            ) from exc
        logger.info(
            "Model loaded initialization_ms=%.3f",
            (perf_counter_ns() - start) / 1_000_000,
        )

    def predict(self, text: str) -> PredictionResult:
        """Predict one message without modifying its original text."""
        result = self._predict([text])[0]
        logger.debug(
            "Prediction duration_ms=%.3f route=%s reason=%s coverage=%.3f low_confidence=%s",
            result.inference_latency_ms,
            result.recommended_route,
            result.routing_reason,
            result.vocabulary_coverage,
            result.is_low_confidence,
        )
        return result

    def predict_batch(self, texts: Sequence[str]) -> list[PredictionResult]:
        """Validate the full batch first. Each result carries amortized latency."""
        return self._predict(texts, batch=True)

    def _predict(
        self, texts: Sequence[str], *, batch: bool = False
    ) -> list[PredictionResult]:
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
            logger.error("Inference failed (%s)", type(exc).__name__)
            raise RuntimeError(
                "Greeting inference failed. Check the model installation."
            ) from exc
        elapsed_ms = (perf_counter_ns() - start) / 1_000_000
        if batch and logger.isEnabledFor(logging.DEBUG):
            greetings = sum(r.recommended_route == "greeting" for r in results)
            logger.debug(
                "Batch size=%d duration_ms=%.3f greeting_routes=%d rag_routes=%d",
                len(results),
                elapsed_ms,
                greetings,
                len(results) - greetings,
            )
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
