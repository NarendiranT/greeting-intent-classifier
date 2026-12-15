"""Evaluate the saved classifier and its routing decisions on labeled messages."""

import csv
import json
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean

from sklearn.metrics import accuracy_score, confusion_matrix

from dataset_validator import DATASET_PATH, normalize_sentence
from predictor import MODEL_PATH, GreetingClassifier
from schemas import PredictionResult

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/evaluation_dataset.csv"
REPORT = ROOT / "reports/model_evaluation.json"
CATEGORIES = (
    "pure_greeting",
    "non_greeting",
    "mixed_intent",
    "unfamiliar_vocabulary",
    "conversational",
)
LABELS = ["non_greeting", "greeting"]
THRESHOLDS = (0.70, 0.80, 0.85, 0.90, 0.95)


def load_examples(path: Path = DATA) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Reject malformed, repeated or training-set messages before inference."""
    with DATASET_PATH.open(encoding="utf-8", newline="") as f:
        original = {normalize_sentence(row["Sentence"]) for row in csv.DictReader(f)}
    keys = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != ["text", "expected_intent", "category"]:
            raise ValueError("Expected text,expected_intent,category")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty evaluation dataset")
    for i, row in enumerate(rows, 2):
        category = row["category"]
        if (
            None in row
            or category not in CATEGORIES
            or row["expected_intent"]
            != ("greeting" if category == "pure_greeting" else "non_greeting")
        ):
            raise ValueError(f"Invalid category, intent or field count at row {i}")
        key = normalize_sentence(row["text"])
        if not key:
            raise ValueError(f"Blank message at row {i}")
        keys.append(key)
    checks = {
        "normalized_overlap_count": len(original.intersection(keys)),
        "normalized_duplicate_count": len(keys) - len(set(keys)),
    }
    if any(checks.values()):
        raise ValueError(
            f"Evaluation data must be distinct from training and itself: {checks}"
        )
    return rows, checks


def ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def classification(expected: list[str], predicted: list[str]) -> dict:
    matrix = confusion_matrix(expected, predicted, labels=LABELS).tolist()
    (tn, fp), (fn, tp) = matrix
    return dict(
        positive_class="greeting",
        accuracy=float(accuracy_score(expected, predicted)),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        confusion_matrix=matrix,
        label_order=LABELS,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        true_positives=tp,
    )


def routing(expected: list[str], results: list[PredictionResult]) -> dict:
    """Score the routes returned by the predictor, independently of predicted labels."""
    actual = expected.count("greeting")
    bypassed = [
        label
        for label, r in zip(expected, results, strict=True)
        if r.recommended_route == "greeting"
    ]
    correct = bypassed.count("greeting")
    wrong = len(bypassed) - correct
    total = len(expected)
    return dict(
        total=total,
        actual_greetings=actual,
        actual_non_greetings=total - actual,
        routed_to_greeting=len(bypassed),
        routed_to_rag=total - len(bypassed),
        correct_bypasses=correct,
        incorrect_bypasses=wrong,
        greetings_to_rag=actual - correct,
        false_greeting_bypass_rate=ratio(wrong, total - actual),
        greeting_bypass_rate=ratio(correct, actual),
        overall_bypass_rate=ratio(len(bypassed), total),
        greeting_route_precision=ratio(correct, len(bypassed)),
    )


def summarize(rows: list[dict]) -> dict:
    bypasses = [r for r in rows if r["recommended_route"] == "greeting"]
    return dict(
        count=len(rows),
        average_coverage=mean(r["vocabulary_coverage"] for r in rows) if rows else None,
        accuracy=ratio(
            sum(r["intent"] == r["expected_intent"] for r in rows), len(rows)
        ),
        routed_to_greeting=len(bypasses),
        routed_to_rag=len(rows) - len(bypasses),
        incorrect_bypasses=sum(r["expected_intent"] != "greeting" for r in bypasses),
    )


def coverage_group(value: float) -> str:
    if value == 0:
        return "none"
    return "complete" if value == 1 else "partial"


def main() -> None:
    examples, checks = load_examples()
    texts = [e["text"] for e in examples]
    expected = [e["expected_intent"] for e in examples]
    model = GreetingClassifier()
    baseline = model.predict_batch(texts)
    predicted = [r.intent for r in baseline]
    scores = classification(expected, predicted)
    print("Classification:", scores)
    print(
        "Threshold Total Greet RAG Correct Wrong Missed   False%  Greet% Overall% Precision"
    )
    comparison = []
    failures = []
    for threshold in THRESHOLDS:
        results = (
            baseline
            if threshold == model.greeting_threshold
            else GreetingClassifier(greeting_threshold=threshold).predict_batch(texts)
        )
        if [r.intent for r in results] != predicted:
            raise RuntimeError("Predicted intents changed across thresholds")
        stats = routing(expected, results)
        comparison.append({"threshold": threshold, **stats})
        rates = [
            stats[k]
            for k in (
                "false_greeting_bypass_rate",
                "greeting_bypass_rate",
                "overall_bypass_rate",
                "greeting_route_precision",
            )
        ]
        print(
            f"{threshold:9.2f} {stats['total']:5} {stats['routed_to_greeting']:5} {stats['routed_to_rag']:3} {stats['correct_bypasses']:7} {stats['incorrect_bypasses']:5} {stats['greetings_to_rag']:6}",
            " ".join(f"{v:8.1%}" if v is not None else "     n/a" for v in rates),
        )
        for e, r in zip(examples, results, strict=True):
            if (
                e["expected_intent"] == "non_greeting"
                and r.recommended_route == "greeting"
            ):
                failures.append({**e, **r.to_dict()})
    best = min(
        comparison,
        key=lambda s: (
            s["incorrect_bypasses"],
            -s["correct_bypasses"],
            -s["threshold"],
        ),
    )
    rows = [{**e, **r.to_dict()} for e, r in zip(examples, baseline, strict=True)]
    report = dict(
        timestamp_utc=datetime.now(UTC).isoformat(),
        model_sha256=sha256(MODEL_PATH.read_bytes()).hexdigest(),
        evaluation_sha256=sha256(DATA.read_bytes()).hexdigest(),
        dataset_size=len(rows),
        category_distribution=Counter(e["category"] for e in examples),
        class_distribution=Counter(expected),
        **checks,
        classification=scores,
        default_threshold=model.greeting_threshold,
        threshold_comparison=comparison,
        vocabulary={
            g: summarize(
                [r for r in rows if coverage_group(r["vocabulary_coverage"]) == g]
            )
            for g in ("complete", "partial", "none")
        },
        categories={
            c: summarize([r for r in rows if r["category"] == c]) for c in CATEGORIES
        },
        misclassified=[r for r in rows if r["intent"] != r["expected_intent"]],
        incorrect_bypasses_all_thresholds=failures,
        missed_greetings=[
            r
            for r in rows
            if r["expected_intent"] == "greeting" and r["recommended_route"] == "rag"
        ],
        exploratory_recommendation={
            "threshold": best["threshold"],
            "criterion": "Minimize incorrect bypasses, then maximize correct bypasses, then prefer the higher threshold.",
        },
        limitations=[
            "Small manually authored sample, not representative of production.",
            "Normalized matching cannot exclude semantic overlap.",
            "Threshold selection uses this same sample and requires independent validation.",
            "Group results use the default threshold. Undefined ratios are null.",
        ],
    )
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_text(
        json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Exploratory threshold:", best["threshold"])


if __name__ == "__main__":
    main()
