"""Train and serialize a leakage-safe greeting intent classifier.

The raw text is split into train and test sets *before* any feature
extraction. A single scikit-learn Pipeline (CountVectorizer +
LogisticRegression) is fitted on the training split only and saved as one
Joblib artifact that accepts raw text at inference time.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "greeting_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "greeting_pipeline.joblib"

TEXT_COLUMN = "Sentence"
LABEL_COLUMN = "Label"
# Existing label encoding, preserved from the dataset.
CLASS_NAMES = {0: "non-greeting", 1: "greeting"}
POSITIVE_LABEL = 1
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_dataset(path: Path = DATASET_PATH) -> Tuple[pd.Series, pd.Series]:
    """Load and validate the dataset, returning raw texts and labels.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If columns are missing, values are missing/blank, or
            labels are outside the supported label encoding.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    missing_columns = {TEXT_COLUMN, LABEL_COLUMN} - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required column(s): {sorted(missing_columns)}"
        )

    if data[[TEXT_COLUMN, LABEL_COLUMN]].isna().any().any():
        raise ValueError("Dataset contains missing values.")
    if (data[TEXT_COLUMN].astype(str).str.strip() == "").any():
        raise ValueError("Dataset contains blank sentences.")

    invalid_labels = {
        label.item() if hasattr(label, "item") else label
        for label in data[LABEL_COLUMN].unique()
        if label not in CLASS_NAMES
    }
    if invalid_labels:
        raise ValueError(
            f"Invalid label(s) {sorted(invalid_labels, key=str)}; "
            f"expected one of {sorted(CLASS_NAMES)}."
        )

    return data[TEXT_COLUMN].astype(str), data[LABEL_COLUMN].astype(int)


def split_dataset(
    texts: pd.Series, labels: pd.Series
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split raw texts and labels (80:20, stratified) before any vectorizing.

    Returns:
        x_train, x_test, y_train, y_test.

    Raises:
        ValueError: If the dataset cannot support a stratified split.
    """
    try:
        return train_test_split(
            texts,
            labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=labels,
        )
    except ValueError as error:
        counts = labels.value_counts().sort_index().to_dict()
        raise ValueError(
            f"Cannot perform a stratified {1 - TEST_SIZE:.0%}/"
            f"{TEST_SIZE:.0%} split. Each class needs enough samples to "
            f"appear in both train and test sets (class counts: {counts}). "
            f"Original error: {error}"
        ) from error


def build_pipeline() -> Pipeline:
    """Create the unfitted CountVectorizer + LogisticRegression pipeline."""
    return Pipeline(
        [
            ("vectorizer", CountVectorizer()),
            ("classifier", LogisticRegression()),
        ]
    )


def train_pipeline(
    pipeline: Pipeline, x_train: pd.Series, y_train: pd.Series
) -> Pipeline:
    """Fit the whole pipeline on the training split only."""
    return pipeline.fit(x_train, y_train)


def evaluate_pipeline(
    pipeline: Pipeline, x_test: pd.Series, y_test: pd.Series
) -> Dict[str, Any]:
    """Predict on the held-out test split and compute metrics.

    Precision, recall and F1 are binary metrics for the positive class
    (label 1, "greeting").
    """
    y_pred = pipeline.predict(x_test)
    labels = sorted(CLASS_NAMES)
    binary = {
        "pos_label": POSITIVE_LABEL,
        "average": "binary",
        "zero_division": 0,
    }
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, **binary),
        "recall": recall_score(y_test, y_pred, **binary),
        "f1": f1_score(y_test, y_pred, **binary),
        "report": classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=[CLASS_NAMES[label] for label in labels],
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels),
    }


def save_pipeline(pipeline: Pipeline, path: Path = MODEL_PATH) -> Path:
    """Serialize the fitted pipeline with Joblib, creating the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def print_results(
    y_train: pd.Series, y_test: pd.Series, metrics: Dict[str, Any]
) -> None:
    """Print sample counts, class distribution and evaluation metrics."""
    labels = sorted(CLASS_NAMES)
    label_order = ", ".join(
        f"{label} ({CLASS_NAMES[label]})" for label in labels
    )

    print(f"Training samples: {len(y_train)}")
    print(f"Testing samples:  {len(y_test)}")

    for name, split in (("Train", y_train), ("Test", y_test)):
        counts = split.value_counts()
        distribution = ", ".join(
            f"{label} ({CLASS_NAMES[label]}): {counts.get(label, 0)}"
            for label in labels
        )
        print(f"{name} class distribution: {distribution}")

    print(
        "\nMetrics on held-out test set (binary averaging; positive class = "
        f"{POSITIVE_LABEL} '{CLASS_NAMES[POSITIVE_LABEL]}')"
    )
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")

    print("\nClassification report:")
    print(metrics["report"])

    print("Confusion matrix (rows = actual, columns = predicted)")
    print(f"Label order: {label_order}")
    print(metrics["confusion_matrix"])


def main() -> None:
    """Run the full training workflow."""
    texts, labels = load_dataset()
    x_train, x_test, y_train, y_test = split_dataset(texts, labels)

    pipeline = train_pipeline(build_pipeline(), x_train, y_train)
    metrics = evaluate_pipeline(pipeline, x_test, y_test)
    print_results(y_train, y_test, metrics)

    model_path = save_pipeline(pipeline)
    print(f"\nSaved pipeline to: {model_path}")


if __name__ == "__main__":
    main()
