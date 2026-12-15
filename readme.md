<div align="center">

<img src="https://repository-images.githubusercontent.com/1296119780/9f8a66c0-e4a6-45a1-8e02-9590aaa475e3" alt="Greeting Intent Classifier" width="100%"/>

# Greeting Intent Classifier

**Lightweight, confidence-aware intent routing for conversational AI**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B)
[![CI](https://github.com/NarendiranT/greeting-intent-classifier/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NarendiranT/greeting-intent-classifier/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/NarendiranT/greeting-intent-classifier)](https://github.com/NarendiranT/greeting-intent-classifier/releases)
[![Source code license: MIT](https://img.shields.io/badge/Source%20code-MIT-yellow.svg)](LICENSE)

</div>

## Overview

A chat application may send a simple greeting through the same retrieval
and generation pipeline as a technical question. When is it safe to take
a shorter path?

This project explores that decision with a local **CountVectorizer**
and **LogisticRegression** pipeline. It recommends the greeting route
only when the model predicts a greeting, recognizes every analyzed token
and assigns the greeting class at least 90% probability by default.
Everything else goes to the normal **RAG** route.

The caller decides what to do next. This repository implements neither
retrieval-augmented generation nor LLM calls. An integration could avoid
some calls, but no cost savings have been measured.

## Key results

Both models saw the **same 100 synthetic challenge messages**.
The replacement changed the training data while keeping the model
architecture and routing rules fixed.

| Measure | Original | Replacement |
|---|---:|---:|
| Classification accuracy | 56% | **91%** |
| False positives among 70 non-greetings | 41 | **5** |
| Genuine greeting bypass rate at 0.90 | 0% | **30%** |
| Incorrect bypasses at 0.90 | 0/70 | **0/70** |

A bypass means the classifier recommended the shorter greeting path.
Zero observed incorrect bypasses on this sample leaves uncertainty about
unseen requests.

## Application screenshots

### Single prediction

A fully recognized greeting clears the threshold. The UI shows both
class probabilities and the reason for the recommendation.

![Streamlit predicts greeting at 94.98% with full coverage and recommends the greeting route](docs/images/streamlit-single.png)

### Batch prediction

Two of four messages receive the greeting label. Only one qualifies for
the greeting route. The table preserves input order and explains each decision.

![Streamlit batch results showing one greeting route and three RAG routes](docs/images/streamlit-batch.png)

The [getting started guide](docs/getting-started.md) includes the model
information view and CSV upload instructions.

## System architecture

```mermaid
flowchart TD
    subgraph Offline training
        A[Training CSV] --> B[Dataset validation]
        B --> C[Stratified 80/20 split]
        C --> D["scikit-learn Pipeline<br/>CountVectorizer → LogisticRegression"]
        D --> E[Joblib artifact]
    end
    subgraph Runtime inference
        F[CLI or Streamlit] --> G[GreetingClassifier]
        G --> H[Predicted class and probabilities]
        H --> I{Greeting, full vocabulary coverage<br/>and sufficient probability?}
        I -->|Yes| J[Recommend greeting]
        I -->|No| K[Recommend RAG]
    end
    E --> G
```

The [architecture guide](docs/architecture.md) traces the training and
inference paths, including what happens when vocabulary is missing.

## Key features

- Reuse one fitted pipeline for individual messages or ordered batches.
- Inspect class confidence, greeting probability, vocabulary coverage and routing reason.
- Explore thresholds from 0.50 to 1.00 without changing predicted labels.
- Process CSV input in Streamlit or emit JSON from the terminal.

## Quick start

Use Python 3.12 and UV from an authorized local checkout.
**Only load a trusted `models/greeting_pipeline.joblib`.** Joblib loading
can execute code. No training is required for these examples.

### Run a prediction

```bash
uv sync --locked --no-dev
uv run --locked --no-dev python -m harness.cli --text "Hello, good morning team!"
```

### Launch Streamlit

```bash
uv run --locked --extra inference streamlit run harness/app.py
```

Open the local URL printed by Streamlit. For pip, Docker Compose and
troubleshooting, see [Getting started](docs/getting-started.md).

## GitHub Packages

The planned image is `ghcr.io/narendirant/greeting-intent-classifier`.
Publication and platform verification are pending. Use the
[local Compose build](docs/getting-started.md#docker-and-docker-compose)
for authorized experiments. See [registry instructions](docs/getting-started.md#github-packages)
and [publication controls](docs/releasing.md#container-delivery) for future releases.

## Usage examples

### Compare two routes in Python

Run from the repository root in the synced environment.

```python
from predictor import GreetingClassifier

classifier = GreetingClassifier()
messages = ["Hello, good morning team!", "Hello, workshop crew!"]
for result in classifier.predict_batch(messages):
    print(result.intent, result.recommended_route, result.routing_reason)
```

```text
greeting greeting high_confidence_greeting
greeting rag low_greeting_probability
```

Both messages have complete vocabulary coverage. The second scores
82.72% for greeting, below the default 90% threshold.

### Get machine-readable output

```bash
uv run --locked --no-dev python -m harness.cli --batch "Why is my build queued?" "Hi, can you explain vector search?" --json
```

Results go to stdout and operational logs go to stderr. JSON includes
the input text, so treat exported predictions as sensitive.

## Model evaluation

The training CSV contains **1,000 usable records**. A stratified split
reserved 200 for internal testing and used 800 to fit the pipeline.
The following comparison uses the separate 100-message challenge set.

| Greeting classification | Original | Replacement |
|---|---:|---:|
| Precision | 39.71% | 83.87% |
| Recall | 90.00% | 86.67% |
| F1 | 55.10% | 85.25% |

The replacement missed one more greeting but made 36 fewer false-positive
classifications. All five remaining false positives had incomplete vocabulary
coverage and received the RAG recommendation.

[Confusion matrices and threshold comparison](docs/evaluation.md) ·
[Paired results](reports/model_comparison.json)

## Performance benchmarks

Local, sequential measurements on an arm64 Mac with the **25.08 KiB**
replacement model. P95 measures a complete call, including the whole
batch when applicable.

| Messages per call | P95 per call | Messages per second |
|---:|---:|---:|
| 1 | 0.1130 ms | 11,319 |
| 10 | 0.1635 ms | 69,707 |
| 50 | 0.5434 ms | 117,249 |

Batching 50 messages delivered **10.36×** the single-call throughput.
Single-call P95 increased from 0.0945 ms. These measurements exclude
network requests and waiting for a batch to fill.

[Benchmark methodology and trade-offs](docs/benchmarks.md)

## Engineering quality

- UV locks dependencies and generates hashed pip requirements.
- Dataset validation checks labels, duplicates and split overlap before fitting.
- The full local suite passed **25 tests** with **73% statement coverage**
  across the selected modules, including logging.
- [GitHub Actions](.github/workflows/ci.yml) checks the lockfile, Ruff,
  tests and Docker smoke checks in two jobs.

## Documentation

| Guide | What you’ll find |
|---|---|
| [Architecture](docs/architecture.md) | Training, model reuse and routing decisions |
| [Getting started](docs/getting-started.md) | UV, pip, CLI, Streamlit, CSV and Docker |
| [Model evaluation](docs/evaluation.md) | Dataset quality, errors and threshold trade-offs |
| [Performance benchmarks](docs/benchmarks.md) | Environment, timing and throughput |
| [Development guide](docs/development.md) | Dependencies, training, tests, logging and CI |
| [Dataset provenance](DATASET.md) | Label policy, review and release conditions |

## Project structure

```text
greeting-intent-classifier/
├── dataset_validator.py, trainer.py    Training and validation
├── predictor.py, schemas.py            Inference and result types
├── harness/                            CLI and Streamlit
├── greeting_dataset.csv, data/         Training and challenge inputs
├── models/                             Fitted pipeline
├── evaluate.py, benchmark.py           Measurement scripts
├── reports/                            Current results and historical aggregates
├── tests/                              Pytest suite
└── docs/                               Guides and screenshots
```

## Limitations and future improvements

Both datasets are AI-assisted and primarily English. Shared writing styles
can make the challenge easier than live traffic. Bag-of-words features lose
word order, probabilities are uncalibrated and unfamiliar words block bypasses.

Future work could compare a rule-based baseline, evaluate spelling and
language variation on human-authored messages, and test calibration before
choosing a threshold for a real application.

## License and release status

[GitHub Releases](https://github.com/NarendiranT/greeting-intent-classifier/releases) · [Changelog](CHANGELOG.md) · [Release guide](docs/releasing.md)

The [MIT license](LICENSE) covers original project source code.
**Local experimentation only** for the new datasets and model.
CC-BY-4.0 for both CSVs and MIT for the replacement model are intended
future terms pending human review, organizational agreement checks and
redistribution authority.

Keep screenshots and container images local pending approval. Historical
material has unresolved permissions, and dependencies retain their own
licenses. See [provenance and release conditions](DATASET.md).
