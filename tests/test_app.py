from pathlib import Path

import pytest

from predictor import GreetingClassifier


@pytest.fixture
def app():
    pytest.importorskip(
        "streamlit", reason="Install the inference extra for Streamlit tests"
    )
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[1] / "harness" / "app.py"
    return AppTest.from_file(str(path), default_timeout=10).run()


def test_app_starts(app):
    assert not app.exception and not app.error
    assert app.title[0].value == "Greeting Intent Classifier"
    assert any(button.label == "Analyze Message" for button in app.button)


def test_single_prediction_displays_intent_and_route(app):
    expected = GreetingClassifier().predict("Hello")
    app.text_area(key="message").input(expected.text)
    next(b for b in app.button if b.label == "Analyze Message").click().run()
    assert not app.exception and not app.error
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Predicted intent"] == expected.intent.replace("_", "-").capitalize()
    assert metrics["Model confidence"] == f"{expected.confidence:.2%}"
    assert any(
        f"Recommended route · {expected.recommended_route.upper()}" in banner.value
        for banner in [*app.info, *app.success]
    )
