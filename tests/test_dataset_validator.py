import json

import pytest

from dataset_validator import normalize_sentence, validate_dataset


def test_valid_dataset_produces_stratified_split_and_report(dataset, tmp_path):
    path, report = tmp_path / "data.csv", tmp_path / "quality.json"
    dataset.to_csv(path, index=False)
    train, test, y_train, y_test = validate_dataset(path, report)
    assert (len(train), len(test)) == (8, 2)
    assert set(y_train) == set(y_test) == {0, 1}
    assert json.loads(report.read_text())["validation_status"] == "passed"


def test_normalized_duplicates_keep_first_original_text(dataset, tmp_path):
    dataset.loc[len(dataset)] = ["  HELLO   there ", 1]
    path, report = tmp_path / "data.csv", tmp_path / "quality.json"
    dataset.to_csv(path, index=False)
    train, test, _, _ = validate_dataset(path, report)
    assert sorted([*train, *test]) == sorted(dataset.Sentence.iloc[:-1])
    assert json.loads(report.read_text())["removed_duplicate_records"] == 1


def test_conflicting_labels_fail_and_are_reported(dataset, tmp_path):
    dataset.loc[len(dataset)] = ["hello THERE", 0]
    path, report = tmp_path / "data.csv", tmp_path / "quality.json"
    dataset.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Conflicting labels"):
        validate_dataset(path, report)
    audit = json.loads(report.read_text())
    assert audit["validation_status"] == "failed"
    assert audit["conflicting_labels"] == [
        {"sentence": "hello there", "labels": [0, 1]}
    ]
    assert audit["training_records"] is None


def test_no_normalized_overlap(dataset, tmp_path):
    for text, label in zip(dataset.Sentence.tolist(), dataset.Label.tolist()):
        dataset.loc[len(dataset)] = [text.upper(), label]
    path, report = tmp_path / "data.csv", tmp_path / "quality.json"
    dataset.to_csv(path, index=False)
    train, test, _, _ = validate_dataset(path, report)
    assert set(train.map(normalize_sentence)).isdisjoint(test.map(normalize_sentence))
    assert json.loads(report.read_text())["normalized_overlap_count"] == 0
