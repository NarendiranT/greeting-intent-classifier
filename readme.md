
<div align="center">

<img src="https://repository-images.githubusercontent.com/1296119780/9f8a66c0-e4a6-45a1-8e02-9590aaa475e3" alt="Greeting Intent Classifier" width="100%"/>

# Greeting Intent Classifier

**Lightweight Machine Learning for Conversational AI**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Text_Classification-0D9488?style=for-the-badge)

</div>

## Overview

A lightweight machine learning model designed to classify
text messages as greetings or non-greetings.

The project uses Bag-of-Words feature extraction and
Logistic Regression to perform binary text classification
without requiring a large language model.

It can serve as an intent detection component in
chatbots, virtual assistants, and RAG-based applications.

## Motivation

Not every user message requires an LLM.

Simple conversational greetings can potentially be
handled by a lightweight classifier before invoking
a computationally expensive AI pipeline.

This approach can help:

- Avoid unnecessary LLM requests.
- Reduce potential inference costs.
- Improve response latency for simple greetings.
- Separate conversational greetings from actual queries.

These are intended benefits of integration, rather
than measured performance results.

## Key Features

- Binary greeting intent classification.
- Bag-of-Words text representation.
- Logistic Regression classifier.
- CSV-based training dataset.
- Model evaluation using classification metrics.
- Reusable single-file model pipeline artifact.
- No LLM dependency for classification.

## Training Architecture

```mermaid
flowchart TD
    A[Labeled CSV Dataset] --> B[Validate Columns, Values and Labels]
    B --> C["Stratified 80:20 Split of Raw Text<br/>random_state=42"]
    C --> D[Training Text and Labels]
    C --> E[Held-out Test Text and Labels]
    D --> F["Pipeline.fit()"]
    subgraph P [Scikit-learn Pipeline]
        direction TB
        G[CountVectorizer] --> H[Logistic Regression]
    end
    F --> P
    P --> I["Pipeline.predict() on Test Text"]
    E --> I
    I --> J[Model Evaluation]
    P --> K[models/greeting_pipeline.joblib]
```

### Leakage-Safe Training

Earlier versions fitted `CountVectorizer` on the whole dataset
and only then split the feature matrix, so the vocabulary
included words that appear only in the test data. That is
preprocessing data leakage.

The training script now:

- Splits the raw text and labels first (80:20,
  `random_state=42`, stratified by label).
- Builds one `Pipeline` of `CountVectorizer` and
  `LogisticRegression`.
- Fits the pipeline on the training split only, so the
  vocabulary is learned exclusively from training data.
- Evaluates by calling the fitted pipeline on the raw
  held-out test text.
- Saves the whole fitted pipeline as a single artifact.

If a dataset cannot support a stratified split (for example,
a class with a single sample), the script stops with an
explanatory error.

## Potential Application Architecture

```mermaid
flowchart TD
    A[User Message] --> B[Greeting Classifier]
    B --> C{Greeting?}
    C -->|Yes| D[Direct Greeting Response]
    C -->|No| E[RAG or LLM Pipeline]
    D --> F[Return Response]
    E --> F
```

The application architecture above illustrates a
possible integration. The RAG and LLM components
are not included in this repository.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Dataset processing |
| Scikit-learn | Machine learning |
| CountVectorizer | Feature extraction |
| Logistic Regression | Classification |
| Joblib | Model persistence |

## Project Structure

```text
greeting-intent-classifier/
├── models/
│   └── greeting_pipeline.joblib
├── .gitignore
├── .python-version
├── greeting_dataset.csv
├── pyproject.toml
├── readme.md
├── requirements.txt
├── requirements-dev.txt
├── trainer.py
└── uv.lock
```

`pyproject.toml` is the only file to edit when dependencies change.
`uv.lock`, `requirements.txt`, and `requirements-dev.txt` are generated.

## Getting Started

Python 3.12 is the supported interpreter. It is a stable release with
security support through October 2028, and it is within the range tested
with the serialized scikit-learn 1.6.1 pipeline. Newer CPython releases
are intentionally not selected.

The checked-in model was serialized with scikit-learn 1.6.1. That version
is pinned so inference does not cross scikit-learn releases. SciPy is
constrained to `>=1.6.0,<1.16` because 1.16 deprecates, and 1.18 removes,
a solver option that scikit-learn 1.6.1 still passes.

### Recommended installation using UV

[UV](https://docs.astral.sh/uv/) resolves dependencies, writes `uv.lock`,
and manages the project virtual environment. Install it once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

UV reads `.python-version` and can download CPython 3.12 if it is not
already installed (`uv python install 3.12`).

```bash
git clone https://github.com/NarendiranT/greeting-intent-classifier.git
cd greeting-intent-classifier
uv sync --locked
uv run python trainer.py
```

`uv sync --locked` installs the locked runtime dependencies and the `dev`
group (pytest, pytest-cov, and Ruff). It fails if `uv.lock` is out of date.
Use `uv sync --locked --no-dev` for a runtime-only environment.

The script reads `greeting_dataset.csv` from the same directory as
`trainer.py`, so it can be run from any working directory.

The script prints sample counts, class distribution and evaluation
metrics, then generates a single artifact (the `models/` directory is
created if needed):

- `models/greeting_pipeline.joblib`

### Alternative installation using pip

`requirements.txt` is exported from `uv.lock`. Do not edit it by hand.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python trainer.py
```

The `python` command must be Python 3.12.

For Windows (Command Prompt):

```bat
.venv\Scripts\activate
```

For Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

A complete development environment, including the runtime packages, is:

```bash
pip install -r requirements-dev.txt
```

`requirements-dev.txt` is also generated. Do not edit it by hand.

### Dependency management

| File | Purpose |
|---|---|
| `pyproject.toml` | Source of truth for metadata, runtime dependencies, the `dev` group, and tool configuration |
| `uv.lock` | Fully resolved lockfile used by `uv sync --locked`. Do not edit it |
| `.python-version` | Selects CPython 3.12 for UV |
| `requirements.txt` | Pip-installable runtime export, including transitive packages, hashes, and environment markers |
| `requirements-dev.txt` | Pip-installable runtime plus development export |

This layout is not installed as a Python package (`tool.uv.package = false`).
Scripts stay at the repository root.

Add or remove a runtime dependency, then refresh the lockfile and exports:

```bash
uv add pandas
uv remove pandas
uv lock
uv export --locked --no-dev --no-emit-project --format requirements-txt --output-file requirements.txt
uv export --locked --group dev --no-emit-project --format requirements-txt --output-file requirements-dev.txt
```

Development tools use the `dev` group:

```bash
uv add --dev pytest
uv remove --dev pytest
uv lock --upgrade
```

`uv lock --upgrade` refreshes every locked package inside the constraints
in `pyproject.toml`. Upgrade one package with `uv lock --upgrade-package <name>`.

Run Ruff from the synced environment:

```bash
uv run ruff check .
```

`uv run ruff format` can rewrite Python layout. It is available, but the
current sources are not formatted with it, so formatting is not part of
the required check.

Future automated tests can be run with `uv run pytest`. No test suite is
included yet. Coverage reporting is available through pytest-cov once
tests exist.

Optional extras are not installed by `uv sync` unless requested with
`--extra`. The Streamlit inference harness should be added later as an
`inference` extra and must not be added until that task requires it.
The same project file can later grow more dependency groups for CI,
a CLI, or Docker without changing the training script. Docker and GitHub
Actions can install from `uv sync --locked` or from `requirements.txt`;
those workflows are not included yet.

The script reads `greeting_dataset.csv` from the same
directory as `trainer.py`, so it can be run from any
working directory, for example
`python /path/to/greeting-intent-classifier/trainer.py`.

The script prints sample counts, class distribution and
evaluation metrics, then generates a single artifact
(the `models/` directory is created if needed):

- `models/greeting_pipeline.joblib`

## Model Inference

The artifact is the complete fitted pipeline, so it accepts
raw text directly. No separate vectorizer is needed.

```python
from pathlib import Path

import joblib

model_path = Path("models/greeting_pipeline.joblib")
pipeline = joblib.load(model_path)

messages = [
    "Hello, good morning!",
    "What is Docker?"
]

predictions = pipeline.predict(messages)
probabilities = pipeline.predict_proba(messages)

for message, prediction, scores in zip(messages, predictions, probabilities):
    print(f"{message}: {prediction} {scores}")
```

Labels: `0` = non-greeting, `1` = greeting.
`predict_proba()` columns follow `pipeline.classes_`
(`[0, 1]`).

Predictions use the label encoding defined in
the training dataset.

Only load trusted serialized model artifacts.
Load them with scikit-learn 1.6.1, the version that serialized
`models/greeting_pipeline.joblib`. A different scikit-learn release
is not a supported loader for that artifact.

## Illustrative Use Cases

| Input | Intended Classification |
|---|---|
| Hello | Greeting |
| Good morning | Greeting |
| Hey there | Greeting |
| Explain machine learning | Non-greeting |
| What is Docker? | Non-greeting |

These examples illustrate expected behavior,
not verified model predictions.

## Model Evaluation

The training script reports metrics on the held-out test set:

- Training and testing sample counts
- Class distribution
- Accuracy
- Precision, Recall and F1-score (binary averaging,
  positive class `1` = greeting)
- Classification report (class-level support)
- Confusion matrix

Latest run (70 test samples, `random_state=42`):

| Metric | Value |
|---|---|
| Accuracy | 0.8571 |
| Precision | 0.8049 |
| Recall | 0.9429 |
| F1-score | 0.8684 |

Confusion matrix (rows = actual, columns = predicted;
order: non-greeting, greeting): `[[27, 8], [2, 33]]`.

These values come from a small dataset and a single split.
They are not a guarantee of production performance.

## Limitations

- Performance depends on the training dataset.
- Bag-of-Words does not capture full semantic context.
- Unseen vocabulary may affect predictions.
- The dataset contains duplicate sentences, so some test
  sentences also appear in the training split, which may
  make results optimistic.
- Some non-greeting questions (for example,
  "How does vector search work?") can be classified as
  greetings.
- Mixed greeting and question messages require
  additional evaluation.

## Author

**Narendiran T**

[GitHub](https://github.com/NarendiranT)
