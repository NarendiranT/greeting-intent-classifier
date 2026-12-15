"""Time public classifier calls on the evaluation messages, without I/O."""

import json
import logging
import os
import platform
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from itertools import cycle, islice
from math import ceil
from statistics import mean, median
from time import perf_counter_ns

from logging_config import configure_logging
from evaluate import DATA, ROOT, load_examples
from predictor import MODEL_PATH, GreetingClassifier

REPORT = ROOT / "reports/benchmark_results.json"


def measure(predict, inputs: list, size: int, warmups: int, iterations: int) -> dict:
    """Time complete calls. P95 is the nearest-rank percentile of call durations."""
    requests = cycle(inputs)
    for _ in range(warmups):
        predict(next(requests))
    durations = []
    for _ in range(iterations):
        request = next(requests)
        start = perf_counter_ns()
        result = predict(request)
        elapsed = perf_counter_ns() - start
        durations.append(elapsed / 1_000_000)
        del result
    total = sum(durations)
    count = size * iterations
    return dict(
        batch_size=size,
        warmup_calls=warmups,
        measured_calls=iterations,
        total_messages=count,
        total_ms=total,
        min_ms=min(durations),
        max_ms=max(durations),
        mean_ms=mean(durations),
        median_ms=median(durations),
        p95_ms=sorted(durations)[ceil(0.95 * iterations) - 1],
        amortized_ms_per_message=total / count,
        messages_per_second=count * 1000 / total,
    )


def main() -> None:
    configure_logging()
    examples, _ = load_examples()
    texts = [row["text"] for row in examples]
    start = perf_counter_ns()
    model = GreetingClassifier()
    initialization_ms = (perf_counter_ns() - start) / 1_000_000
    single = measure(model.predict, texts, 1, 20, 200)
    batches = []
    for size in (10, 50):
        stream = cycle(texts)
        requests = [list(islice(stream, size)) for _ in range(20)]
        stats = measure(model.predict_batch, requests, size, 3, 20)
        stats["throughput_vs_single"] = (
            stats["messages_per_second"] / single["messages_per_second"]
        )
        batches.append(stats)
    report = dict(
        timestamp_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        operating_system=platform.system() + " " + platform.release(),
        architecture=platform.machine(),
        logical_cpus=os.cpu_count(),
        versions={
            name: version(name)
            for name in ("scikit-learn", "numpy", "scipy", "joblib", "pandas")
        },
        logging_level=logging.getLevelName(
            logging.getLogger("greeting_classifier").getEffectiveLevel()
        ),
        model_bytes=MODEL_PATH.stat().st_size,
        vocabulary_size=len(model._vectorizer.vocabulary_),
        model_sha256=sha256(MODEL_PATH.read_bytes()).hexdigest(),
        evaluation_sha256=sha256(DATA.read_bytes()).hexdigest(),
        greeting_threshold=model.greeting_threshold,
        initialization_ms=initialization_ms,
        single=single,
        batches=batches,
        timing="External wall time around predict or predict_batch. Nearest-rank P95 per call. Input preparation, loading, warm-ups and output excluded.",
        limitations=[
            "Local sequential measurements depend on hardware, software, inputs and system load.",
            "Amortized batch cost is not individual request latency. No concurrency, retrieval or network load tested.",
        ],
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Initialization: {initialization_ms:.3f} ms")
    for row in [single, *batches]:
        print(
            f"Size {row['batch_size']:2} | mean {row['mean_ms']:.4f} ms | median {row['median_ms']:.4f} ms | P95 {row['p95_ms']:.4f} ms | {row['messages_per_second']:,.0f} messages/s"
        )


if __name__ == "__main__":
    main()
