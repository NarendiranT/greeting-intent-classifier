"""Streamlit presentation for the local greeting classifier."""

import csv
import json
import logging
import sys
from copy import copy
from io import StringIO
from pathlib import Path
from statistics import mean

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from logging_config import configure_logging  # noqa: E402
from predictor import GreetingClassifier  # noqa: E402
from schemas import PredictionResult  # noqa: E402

logger = logging.getLogger(f"greeting_classifier.{__name__}")

REPORT = ROOT / "reports" / "dataset_quality.json"
EXAMPLES = [
    "Hello",
    "Good morning",
    "How are you?",
    "Explain Docker",
    "What is Kubernetes?",
    "Hi, explain RAG",
    "Hello, what is Python?",
    "xyzabc123",
    "Hello, good morning!",
]
REASONS = {
    "high_confidence_greeting": "The greeting meets the threshold and all features are recognized.",
    "low_greeting_probability": "Greeting probability falls below the routing threshold.",
    "unknown_vocabulary": "No analyzed features were recognized.",
    "partial_vocabulary_coverage": "Only some analyzed features were recognized.",
    "predicted_non_greeting": "The model predicted a non-greeting.",
}


@st.cache_resource(max_entries=1)
def load_model() -> GreetingClassifier:
    return GreetingClassifier()


def clear(*keys: str) -> None:
    for key in keys:
        st.session_state.pop(key, None)


def example_changed() -> None:
    st.session_state.message = st.session_state.example or ""
    clear("single")


def csv_messages(upload, limit: int) -> list[str]:
    if not upload or not upload.name.lower().endswith(".csv"):
        raise ValueError("Choose a CSV file.")
    if upload.size > 2 * 1024**2:
        raise ValueError("CSV exceeds 2 MiB.")
    try:
        reader = csv.reader(
            StringIO(upload.getvalue().decode("utf-8-sig"), newline=""), strict=True
        )
        if next(reader, None) != ["text"]:
            raise ValueError("Use one column with the header text.")
        messages = []
        for i, row in enumerate(reader, 2):
            if len(row) != 1:
                raise ValueError(
                    f"CSV row {i} must have exactly one field. Quote commas."
                )
            if len(messages) >= limit:
                raise ValueError(f"CSV row {i} exceeds the {limit} message limit.")
            messages.append(row[0])
        return messages
    except UnicodeDecodeError as exc:
        raise ValueError("Save the CSV as UTF-8.") from exc
    except csv.Error as exc:
        raise ValueError(
            f"Malformed CSV near line {reader.line_num}. Check quoting and field size."
        ) from exc


def download(data: dict | list, filename: str) -> None:
    st.download_button(
        "Download JSON",
        json.dumps(data, allow_nan=False),
        filename,
        "application/json",
        on_click="ignore",
    )


def show_prediction(r: PredictionResult) -> None:
    with st.container(border=True):
        a, b, c = st.columns(3)
        a.metric("Predicted intent", r.intent.replace("_", "-").capitalize())
        b.metric("Model confidence", f"{r.confidence:.2%}")
        c.metric("Vocabulary coverage", f"{r.vocabulary_coverage:.1%}")
        banner = st.success if r.recommended_route == "greeting" else st.info
        banner(
            f"**Recommended route · {r.recommended_route.upper()}**  —  {REASONS.get(r.routing_reason, r.routing_reason)}"
        )
        for label, p in [
            ("Greeting", r.greeting_probability),
            ("Non-greeting", r.non_greeting_probability),
        ]:
            st.progress(p, text=f"{label}   {p:.2%}")
        st.caption(
            f"Threshold {r.greeting_threshold:.0%}   ·   Unknown vocabulary: {'Yes' if r.is_out_of_vocabulary else 'No'}   ·   Low confidence: {'Yes' if r.is_low_confidence else 'No'}   ·   {r.inference_latency_ms:.3f} ms"
        )
        download(r.to_dict(), "prediction.json")


def single_panel(model: GreetingClassifier) -> None:
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.subheader("Message")
        st.selectbox(
            "Try an example",
            EXAMPLES,
            index=None,
            key="example",
            placeholder="Choose a message",
            on_change=example_changed,
        )
        text = st.text_area(
            "Input text",
            key="message",
            height=135,
            placeholder="Type a greeting or a question…",
            on_change=clear,
            args=("single",),
        )
        with st.container(horizontal=True):
            run = st.button("Analyze Message", type="primary")
            st.button("Clear", on_click=clear, args=("message", "example", "single"))
        if run:
            clear("single")
            try:
                st.session_state.single = model.predict(text)
            except (TypeError, ValueError):
                logger.debug("Single input rejected")
                st.error(
                    f"Enter a nonblank message up to {model.max_input_length:,} characters."
                )
            except RuntimeError:
                st.error("Prediction failed. Check the model installation and retry.")
    with right:
        st.subheader("Prediction")
        if "single" in st.session_state:
            show_prediction(st.session_state.single)
        else:
            with st.container(border=True):
                st.markdown("**Choose an example or enter a message to begin.**")
                st.write(
                    "Analyze the message to compare class probabilities and see why the classifier recommends a route."
                )
        st.caption(
            "Confidence is the predicted class probability. Greeting probability and vocabulary coverage affect routing. Probabilities may be uncalibrated."
        )


def batch_panel(model: GreetingClassifier) -> None:
    st.subheader("Analyze multiple messages")
    source = st.radio(
        "Input format",
        ["One per line", "CSV"],
        horizontal=True,
        on_change=clear,
        args=("batch",),
    )
    csv_mode = source == "CSV"
    if csv_mode:
        upload = st.file_uploader(
            "UTF-8 CSV · one column named text · 2 MiB maximum",
            type=["csv"],
            max_upload_size=2,
            on_change=clear,
            args=("batch",),
        )
    else:
        raw = st.text_area(
            "Messages",
            placeholder="Hello\nGood morning\nExplain Docker",
            on_change=clear,
            args=("batch",),
        )
    st.caption(
        f"Up to {model.max_batch_size:,} messages · {model.max_input_length:,} characters each"
    )
    if st.button("Analyze Batch", type="primary"):
        clear("batch")
        try:
            messages = (
                csv_messages(upload, model.max_batch_size)
                if csv_mode
                else raw.splitlines()
            )
            if not 1 <= len(messages) <= model.max_batch_size:
                raise ValueError(f"Enter 1 to {model.max_batch_size} messages.")
            for i, text in enumerate(messages, 2 if csv_mode else 1):
                if not text.strip() or len(text) > model.max_input_length:
                    raise ValueError(
                        f"Row {i} is blank or exceeds {model.max_input_length:,} characters."
                    )
            st.session_state.batch = model.predict_batch(messages)
        except (ValueError, TypeError) as exc:
            logger.debug(
                "Batch validation rejected source=%s", "csv" if csv_mode else "text"
            )
            st.error(str(exc))
        except RuntimeError:
            st.error("Batch inference failed. Check the model installation and retry.")
    rows = st.session_state.get("batch")
    if not rows:
        return
    metrics = [
        ("Messages", len(rows)),
        ("Predicted greetings", sum(r.intent == "greeting" for r in rows)),
        ("Predicted non-greetings", sum(r.intent == "non_greeting" for r in rows)),
        ("Low confidence", sum(r.is_low_confidence for r in rows)),
        ("Greeting routes", sum(r.recommended_route == "greeting" for r in rows)),
        ("RAG routes", sum(r.recommended_route == "rag" for r in rows)),
        ("Unknown vocabulary", sum(r.is_out_of_vocabulary for r in rows)),
        ("Amortized / message", f"{mean(r.inference_latency_ms for r in rows):.4f} ms"),
    ]
    for start in (0, 4):
        for col, (name, value) in zip(st.columns(4), metrics[start : start + 4]):
            col.metric(name, value)
    data = [r.to_dict() for r in rows]
    st.dataframe(
        data,
        hide_index=True,
        column_order=[
            "text",
            "intent",
            "confidence",
            "greeting_probability",
            "non_greeting_probability",
            "vocabulary_coverage",
            "recommended_route",
            "routing_reason",
            "inference_latency_ms",
        ],
    )
    st.caption(
        "Probabilities and coverage range from 0 to 1. Latency is total inference time divided by batch size, not a separate request measurement."
    )
    download(data, "batch_predictions.json")


def information() -> None:
    st.subheader("CountVectorizer → LogisticRegression")
    st.write("Labels · 0 non-greeting · 1 greeting")
    try:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        fields = [
            "original_records",
            "final_usable_records",
            "removed_duplicate_records",
            "training_records",
            "testing_records",
            "normalized_overlap_count",
        ]
        counts = [report[k] for k in fields]
        classes = report["distribution_after"]["classes"]
        distribution = [
            {
                "Class": classes[k]["name"],
                "Records": int(classes[k]["count"]),
                "Share": f"{classes[k]['percentage']:.2f}%",
            }
            for k in ("0", "1")
        ]
        if (
            any(type(n) is not int for n in counts)
            or report["validation_status"] != "passed"
        ):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        st.warning(
            "Dataset report unavailable, incomplete or failed. Run python dataset_validator.py and review the report."
        )
        return
    st.caption("Dataset validation passed · reports/dataset_quality.json")
    for i in (0, 3):
        for col, key, value in zip(st.columns(3), fields[i : i + 3], counts[i : i + 3]):
            col.metric(key.replace("_", " ").capitalize(), value)
    st.write("Class distribution after deduplication")
    st.dataframe(distribution, hide_index=True)


def main() -> None:
    configure_logging()
    st.set_page_config(page_title="Greeting Intent Classifier", layout="wide")
    st.title("Greeting Intent Classifier")
    st.write("Lightweight ML-based intent detection and confidence-aware RAG routing.")
    try:
        base = load_model()
    except (OSError, ValueError, RuntimeError):
        st.error(
            "Model unavailable. Restore the trusted greeting pipeline and check the locked environment."
        )
        return
    default = round(base.greeting_threshold * 100)
    with st.sidebar:
        st.header("Routing settings")
        threshold = st.slider(
            "Greeting threshold",
            50,
            100,
            default,
            format="%d%%",
            key="threshold",
            on_change=clear,
            args=("single", "batch"),
        )
        st.button(
            "Reset threshold", on_click=clear, args=("threshold", "single", "batch")
        )
        st.caption(
            "Changes the route recommendation only. The predicted class stays the same."
        )
        st.divider()
        st.subheader("Active model")
        st.write("CountVectorizer → LogisticRegression")
        st.caption("greeting_pipeline.joblib · binary classification")
        st.subheader("Routing policy")
        st.write(
            f"Only a predicted greeting with full vocabulary coverage and at least {threshold}% greeting probability qualifies. All other messages go to the RAG recommendation."
        )
        st.caption("No retrieval or response generation runs here.")
    model = copy(base)
    model.greeting_threshold = threshold / 100
    single, batch, info, about = st.tabs(
        [
            "Single Prediction",
            "Batch Prediction",
            "Model and Dataset Information",
            "About and Limitations",
        ]
    )
    with single:
        single_panel(model)
    with batch:
        batch_panel(model)
    with info:
        information()
    with about:
        st.subheader("Interpreting the recommendation")
        st.write(
            "CountVectorizer counts known word features. LogisticRegression estimates class probabilities from those counts. Unknown words supply no evidence, so incomplete coverage routes conservatively to RAG. Even full coverage cannot establish meaning."
        )
        st.write(
            "The training dataset is small. Normalized deduplication can miss semantic overlap. Probabilities are uncalibrated and the default threshold has not been optimized."
        )
        st.write(
            "Timings are observations from this run. They do not establish production performance. No RAG or LLM service is connected."
        )


if __name__ == "__main__":
    main()
