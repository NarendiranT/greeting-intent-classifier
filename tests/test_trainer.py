import joblib
import pytest

from dataset_validator import split_dataset
from trainer import build_pipeline, evaluate_pipeline, save_pipeline, train_pipeline


def test_fit_and_evaluate_held_out_text(dataset):
    train, test, y_train, y_test = split_dataset(dataset.Sentence, dataset.Label)
    model = train_pipeline(build_pipeline(), train, y_train)
    predictions = model.predict(test)
    assert len(predictions) == len(test)
    assert set(predictions) <= {0, 1}
    metrics = evaluate_pipeline(model, test, y_test)
    assert metrics["accuracy"] == pytest.approx((predictions == y_test).mean())
    assert metrics["confusion_matrix"].sum() == len(test)


def test_saved_pipeline_preserves_predictions(dataset, tmp_path):
    model = train_pipeline(build_pipeline(), dataset.Sentence, dataset.Label)
    messages = ["Hello", "Explain sorting"]
    expected = model.predict(messages).tolist()
    path = save_pipeline(model, tmp_path / "models" / "test.joblib")
    restored = joblib.load(path)
    assert restored.predict(messages).tolist() == expected
    assert restored.predict_proba(messages) == pytest.approx(
        model.predict_proba(messages)
    )
