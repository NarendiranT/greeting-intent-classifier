import pandas as pd
import pytest

from trainer import build_pipeline, save_pipeline, train_pipeline


@pytest.fixture
def dataset():
    return pd.DataFrame(
        {
            "Sentence": [
                "Hello there",
                "Hello friend",
                "Hello everyone",
                "Hello team",
                "Hello again",
                "Explain gravity",
                "Explain sorting",
                "Explain databases",
                "Explain recursion",
                "Explain caching",
            ],
            "Label": [1] * 5 + [0] * 5,
        }
    )


@pytest.fixture
def model_path(dataset, tmp_path):
    pipeline = train_pipeline(build_pipeline(), dataset.Sentence, dataset.Label)
    return save_pipeline(pipeline, tmp_path / "pipeline.joblib")
