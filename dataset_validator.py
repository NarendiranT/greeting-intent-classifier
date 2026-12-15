"""Audit the CSV and prepare a reproducible split without fitting a model."""

import hashlib
import json
import unicodedata
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "greeting_dataset.csv"
REPORT_PATH = BASE_DIR / "reports" / "dataset_quality.json"
TEXT_COLUMN = "Sentence"
LABEL_COLUMN = "Label"
CLASS_NAMES = {0: "non-greeting", 1: "greeting"}
TEST_SIZE = 0.2
RANDOM_STATE = 42
type Report = dict[str, Any]
type Split = tuple[pd.Series, pd.Series, pd.Series, pd.Series]


def normalize_sentence(text: str) -> str:
    """Build a comparison key without changing the text supplied to the model."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def validate_schema(data: pd.DataFrame) -> None:
    """Require both training columns."""
    missing = {TEXT_COLUMN, LABEL_COLUMN} - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def record_issues(data: pd.DataFrame) -> pd.DataFrame:
    """Return separate missing, blank and invalid masks for each record."""
    texts, labels = data[TEXT_COLUMN], data[LABEL_COLUMN]
    return pd.DataFrame(
        {
            "missing_sentence": texts.isna(),
            "missing_label": labels.isna(),
            "empty_sentence": texts.map(lambda x: isinstance(x, str) and not x.strip()),
            "invalid_sentence": texts.notna()
            & ~texts.map(lambda x: isinstance(x, str)),
            "invalid_label": labels.notna()
            & ~labels.map(lambda x: str(x) in {"0", "1", "0.0", "1.0"}),
        }
    )


def distribution(labels: pd.Series) -> Report:
    """Summarize valid labels, leaving ties and undefined ratios null."""
    counts = {i: int((labels == i).sum()) for i in CLASS_NAMES}
    low, high = min(counts.values()), max(counts.values())
    return {
        "classes": {
            str(i): {
                "name": CLASS_NAMES[i],
                "count": n,
                "percentage": 100 * n / len(labels) if len(labels) else None,
            }
            for i, n in counts.items()
        },
        "majority_class": max(counts, key=counts.get) if high != low else None,
        "minority_class": min(counts, key=counts.get) if high != low else None,
        "imbalance_ratio": high / low if low else None,
    }


def duplicate_groups(keys: pd.Series, labels: pd.Series) -> tuple[int, list[Report]]:
    """Count repeated keys and list those associated with multiple labels."""
    groups = labels.groupby(keys)
    conflicts = [
        {"sentence": key, "labels": sorted(int(i) for i in values.unique())}
        for key, values in groups
        if values.nunique() > 1
    ]
    return int((groups.size() > 1).sum()), conflicts


def validate_records(data: pd.DataFrame, report: Report) -> pd.DataFrame:
    """Audit valid rows and keep first occurrences only if validation succeeds."""
    report["original_records"] = len(data)
    report["exact_duplicate_count"] = int(data.duplicated().sum())
    validate_schema(data)
    issues = record_issues(data)
    errors, warnings = report["errors"], report["warnings"]
    for name, count in issues.sum().items():
        report[name + "_count"] = int(count)
        if count:
            errors.append(f"{name.replace('_', ' ')}: {count}")
    valid = data.loc[~issues.any(axis=1), [TEXT_COLUMN, LABEL_COLUMN]].copy()
    report["valid_records"] = len(valid)
    valid[LABEL_COLUMN] = pd.to_numeric(valid[LABEL_COLUMN]).astype(int)
    lengths = valid[TEXT_COLUMN].str.len() if len(valid) else None
    if lengths is not None:
        report["sentence_length"] = {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
        }
    keys = valid[TEXT_COLUMN].map(normalize_sentence)
    labels = valid[LABEL_COLUMN]
    groups, conflicts = duplicate_groups(keys, labels)
    report.update(
        normalized_duplicate_group_count=groups,
        conflicting_label_group_count=len(conflicts),
        conflicting_labels=conflicts,
    )
    if groups > len(conflicts):
        warnings.append(f"{groups - len(conflicts)} same-label duplicate groups")
    if conflicts:
        errors.append(f"Conflicting labels require review: {conflicts}")
    before = report["distribution_before"] = distribution(labels)
    if before["majority_class"] is not None:
        warnings.append("Unequal class counts before deduplication")
    if missing := set(CLASS_NAMES) - set(labels):
        errors.append(f"Missing required classes: {sorted(missing)}")
    if errors:
        raise ValueError("Dataset validation failed")
    clean = valid.loc[~keys.duplicated()]
    report["removed_duplicate_records"] = len(valid) - len(clean)
    after = report["distribution_after"] = distribution(clean[LABEL_COLUMN])
    if after["majority_class"] is not None:
        warnings.append("Unequal class counts after deduplication")
    report["final_usable_records"] = len(clean)
    return clean


def normalized_overlap(train: pd.Series, test: pd.Series) -> set[str]:
    """Return distinct comparison keys shared by the two partitions."""
    return set(train.map(normalize_sentence)).intersection(test.map(normalize_sentence))


def split_dataset(
    texts: pd.Series, labels: pd.Series, report: Report | None = None
) -> Split:
    """Require both classes in each partition and reject normalized overlap."""
    try:
        train, test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=labels,
        )
    except ValueError as exc:
        raise ValueError(f"Cannot perform stratified 80/20 split: {exc}") from exc
    if report is not None:
        report.update(training_records=len(train), testing_records=len(test))
    if any(set(y) != set(CLASS_NAMES) for y in (y_train, y_test)):
        raise ValueError(
            "Insufficient samples for both classes in each stratified partition"
        )
    overlap = normalized_overlap(train, test)
    if report is not None:
        report["normalized_overlap_count"] = len(overlap)
    if overlap:
        raise ValueError(f"Normalized train-test overlap: {sorted(overlap)}")
    return train, test, y_train, y_test


def validate_dataset(
    path: Path = DATASET_PATH, report_path: Path = REPORT_PATH
) -> Split:
    """Write an audit on success or failure and return only a verified split."""
    report: Report = dict.fromkeys(
        """
        sha256 original_records valid_records missing_sentence_count missing_label_count
        empty_sentence_count invalid_sentence_count invalid_label_count exact_duplicate_count
        normalized_duplicate_group_count removed_duplicate_records conflicting_label_group_count
        conflicting_labels distribution_before distribution_after sentence_length
        final_usable_records training_records testing_records normalized_overlap_count
    """.split()
    )
    report.update(dataset=path.name, validation_status="failed", warnings=[], errors=[])
    try:
        raw = path.read_bytes()
        report["sha256"] = hashlib.sha256(raw).hexdigest()
        data = pd.read_csv(
            BytesIO(raw),
            keep_default_na=False,
            na_values=[""],
            skip_blank_lines=False,
            dtype={LABEL_COLUMN: "string"},
        )
        clean = validate_records(data, report)
        split = split_dataset(clean[TEXT_COLUMN], clean[LABEL_COLUMN], report)
        report["validation_status"] = "passed"
        return split
    except (ValueError, OSError) as exc:
        if not report["errors"]:
            report["errors"].append(str(exc))
        raise ValueError("; ".join(report["errors"])) from exc
    finally:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"Validation {report['validation_status']}: {report['original_records']} original, "
            f"{report['final_usable_records']} usable, overlap {report['normalized_overlap_count']}. Report: {report_path}"
        )
        for warning in report["warnings"]:
            print(f"Warning: {warning}")


if __name__ == "__main__":
    try:
        validate_dataset()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
