
<div align="center">

<img src="https://repository-images.githubusercontent.com/1296119780/9f8a66c0-e4a6-45a1-8e02-9590aaa475e3" alt="Greeting Intent Classifier" width="100%"/>

# Greeting Intent Classifier

[![CI](https://github.com/NarendiranT/greeting-intent-classifier/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NarendiranT/greeting-intent-classifier/actions/workflows/ci.yml)

[![Source code license: MIT](https://img.shields.io/badge/Source%20code-MIT-yellow.svg)](LICENSE)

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
    B --> V[Check conflicts and deduplicate in memory]
    V --> C["Stratified 80:20 Split of Raw Text<br/>random_state=42"]
    C --> O[Verify zero normalized overlap]
    O --> D[Training Text and Labels]
    O --> E[Held-out Test Text and Labels]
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

- Validates and deduplicates rows before splitting.
- Splits the retained raw text and labels (80:20,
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
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── batch.png
│   └── single.png
├── data/
│   └── evaluation_dataset.csv
├── harness/
│   ├── __init__.py
│   ├── app.py
│   └── cli.py
├── models/
│   └── greeting_pipeline.joblib
├── reports/
│   ├── benchmark_results.json
│   ├── dataset_quality.json
│   └── model_evaluation.json
├── tests/
│   ├── conftest.py
│   ├── test_app.py
│   ├── test_cli.py
│   ├── test_dataset_validator.py
│   ├── test_logging.py
│   ├── test_predictor.py
│   └── test_trainer.py
├── .dockerignore
├── .gitignore
├── .python-version
├── Dockerfile
├── LICENSE
├── benchmark.py
├── docker-compose.yaml
├── dataset_validator.py
├── evaluate.py
├── greeting_dataset.csv
├── logging_config.py
├── predictor.py
├── pyproject.toml
├── readme.md
├── requirements.txt
├── requirements-dev.txt
├── requirements-inference.txt
├── schemas.py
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
uv run --locked python trainer.py
```

`uv sync --locked` installs the locked runtime dependencies and the `dev`
group (pytest, pytest-cov, and Ruff). It fails if `uv.lock` is out of date.
For runtime only, use `uv sync --locked --no-dev` and run training with
`uv run --locked --no-dev python trainer.py`.

The script reads `greeting_dataset.csv` from the same directory as
`trainer.py`, so it can be run from any working directory.

The script prints sample counts, class distribution and evaluation
metrics, then generates a single artifact (the `models/` directory is
created if needed):

- `models/greeting_pipeline.joblib`

### Alternative installation using pip

From the cloned repository root, create a fresh environment with Python
3.12. Choose one export. Both include hashes generated from `uv.lock`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.txt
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

For development, replace the runtime install command with the following
command. This export includes all runtime dependencies.

```bash
python -m pip install --require-hashes -r requirements-dev.txt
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
| `requirements-inference.txt` | Runtime plus the optional Streamlit interface |

This layout is not installed as a Python package (`tool.uv.package = false`).
Scripts stay at the repository root.

Use `uv add <name>` or `uv remove <name>` for runtime dependencies.
For development tools, use `uv add --dev <name>` or
`uv remove --dev <name>`. These commands update `pyproject.toml` and
`uv.lock`. If you edit `pyproject.toml` directly, run `uv lock` afterward.

To upgrade within the declared constraints, use
`uv lock --upgrade-package <name>` for one package or `uv lock --upgrade`
for all packages. After any lockfile change, regenerate all three pip exports
and sync the development environment.

```bash
uv lock --check
uv export --locked --no-dev --no-emit-project --format requirements-txt --output-file requirements.txt
uv export --locked --group dev --no-emit-project --format requirements-txt --output-file requirements-dev.txt
uv export --locked --no-dev --extra inference --no-emit-project --format requirements-txt --output-file requirements-inference.txt
uv sync --locked
```

### Code quality

Run both checks from the repository root.

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
```

In an activated pip development environment, omit `uv run --locked`.
Use `ruff format .` to apply formatting.

## Testing

Run from the repository root. The core suite uses synthetic data and
temporary model files to check validation, training, serialization,
prediction, routing and CLI output. Two optional Streamlit AppTest
checks use the trusted repository model for startup and single prediction.

```bash
# Core suite (UI checks skip when Streamlit is absent)
uv run --locked pytest -q

# Full suite including Streamlit
uv run --locked --extra inference pytest -q

# Statement coverage and local HTML report
uv run --locked --extra inference pytest --cov=dataset_validator --cov=trainer --cov=predictor --cov=schemas --cov=harness --cov-report=term-missing --cov-report=html
```

On Python 3.12, 23 core cases passed and 2 UI cases skipped without
Streamlit. With the inference extra, all 25 passed. The CI coverage
command measured 72% statement coverage across the selected modules. Open `htmlcov/index.html` for uncovered lines.
Coverage is informational and has no enforced minimum.

## Continuous Integration

The [CI workflow](.github/workflows/ci.yml) runs two independent Ubuntu jobs
on pushes to `main`, pull requests targeting `main` and manual runs.
A newer run cancels an older run for the same branch or pull request.

- **quality** checks `uv.lock`, installs locked development and inference
  dependencies on Python 3.12, checks Ruff lint and formatting, and runs
  pytest including Streamlit AppTest. UV caches dependencies using
  `uv.lock`. Coverage is informational.
- **docker** validates [Compose](docker-compose.yaml), builds the image,
  reports its size and waits up to 90 seconds for health. It checks the
  published Streamlit endpoint, non-root UID, bundled model checksum and
  single and batch CLI JSON. It prints diagnostics on failure and always
  attempts to remove the Compose application.

Open [Actions → CI](https://github.com/NarendiranT/greeting-intent-classifier/actions/workflows/ci.yml)
and select a run to inspect job logs. Under **Artifacts**, download
`pytest-coverage` for the XML and HTML reports when available. Reports
expire after seven days. Once the workflow is on the default branch,
use **Run workflow**, select a branch and confirm to start a manual run.

Docker checks cover only the runner architecture. CI does not publish
images, deploy the application, retrain the model or run benchmarks.

## Dataset quality

Run either command from the repository root after installation.

```bash
uv run python dataset_validator.py  # Validate and check the split without fitting
uv run python trainer.py            # Repeat validation, train, evaluate and save
```

Both commands write [the quality report](reports/dataset_quality.json)
relative to the scripts, including on validation failure. The report
records the CSV SHA-256, counts, warnings and errors. Unreached metrics
are `null`. A failure returns a nonzero exit code and leaves any existing
model in place.

Each row in `greeting_dataset.csv` requires a text `Sentence` and a binary
`Label` (0 for non-greeting, 1 for greeting). Empty CSV fields count as
missing. Whitespace-only sentences count as blank. Missing columns,
missing or invalid values, conflicting labels, absent classes and splits
that cannot represent both classes in both partitions block training.

All 346 original records passed the field checks. Sentence lengths ranged
from 3 to 68 characters and averaged 18.24, measured on the original text
of valid rows before deduplication.

- Exact duplicates count complete repeated rows beyond the first (50).
- Normalized groups count distinct comparison keys occurring more than
  once among valid rows (50). These counts describe overlapping records.
- Keys use Unicode NFC, case folding and whitespace trimming and collapsing.
  Punctuation stays intact. The model receives the original first sentence
  for each same-label group. This removes 50 rows in memory only.
- No keys had conflicting labels. If a conflict occurs, review the key and
  labels in the report before retraining. The validator never chooses a label.

| Stage | Non-greeting (0) | Greeting (1) | Majority / minority |
|---|---:|---:|---:|
| Original | 175 (50.58%) | 171 (49.42%) | 1.023 |
| Deduplicated | 145 (48.99%) | 151 (51.01%) | 1.041 |

Any unequal class counts trigger an informational warning so even small
differences are visible. Training uses the observed distribution unchanged.
The stratified split produced 236 training and 60 testing rows. The
intersection of their normalized sentence sets was empty. Any shared
key stops training before the pipeline is fitted.

## Docker and Docker Compose

Use Docker Engine with BuildKit and the Compose plugin, or Docker Desktop
with Linux containers. Run from the repository root. The image bundles
the trusted pretrained pipeline and dataset quality report. No training,
host Python environment or repository mount is required.

```bash
docker compose config
docker compose up --build -d
docker compose ps
docker compose logs -f greeting-classifier
```

Open [localhost:8501](http://localhost:8501). Press Ctrl+C to leave the log
stream. If port 8501 is busy, use `GREETING_PORT=8510 docker compose up --build -d`
and open [localhost:8510](http://localhost:8510). Only the host port changes.

The server runs as the unprivileged `classifier` user with a writable home
and root-owned application files. Compose publishes only on loopback.
Streamlit runs headless with file watching and usage telemetry disabled.
The health check expects HTTP 200 and `ok` from `/_stcore/health` on
container port 8501. Check model inference separately with the CLI.

```bash
docker compose exec -T greeting-classifier python -m harness.cli --text "Hello" --json
docker compose exec -T greeting-classifier python -m harness.cli --batch "Hello" "Explain Docker" "Hi, explain RAG" --json
docker compose exec -T greeting-classifier id
docker image inspect greeting-intent-classifier:local --format '{{.Os}}/{{.Architecture}} {{.Size}} bytes'
docker compose down
```

To run without Compose, stop the Compose service first.

```bash
docker build -t greeting-intent-classifier:local .
docker run --rm -p 127.0.0.1:8501:8501 greeting-intent-classifier:local
```

Both stages use `python:3.12-slim`. The builder uses UV 0.13.15 to sync
the locked runtime and inference extra from binary wheels into `/app/.venv`.
BuildKit caches downloads separately. Code-only edits can reuse the
dependency layer. The runtime copies the environment, inference modules,
model and quality report. UV, development packages and training inputs
stay out of the final stage. Startup runs Python directly.

If startup fails, check `docker info`, port availability and
`docker compose logs --tail=100 greeting-classifier`. Confirm that
`models/greeting_pipeline.joblib` is present and trusted before rebuilding.

**Validation scope.** Both image manifests advertise Linux ARM64 and AMD64.
Locked wheel-only dependency resolution succeeded for both targets.
The [GitHub-hosted Docker job for commit 7cee53d](https://github.com/NarendiranT/greeting-intent-classifier/actions/runs/49545589568/job/152545903933)
passed the build, health, non-root, CLI and model checksum checks on its
runner. That run predates the logging changes and covers only the runner
architecture. Docker was unavailable on the local ARM64 Mac. The inspect
command above reports image size and architecture after a local build.

## Logging and Error Handling

The CLI and Streamlit configure Python standard-library logging on the
`greeting_classifier` namespace. Importing the predictor leaves logging
configuration unchanged. Set `LOG_LEVEL` to `DEBUG`, `INFO` (default),
`WARNING`, `ERROR` or `CRITICAL`, in any case. Invalid values produce a
warning and fall back to `INFO`.

```bash
LOG_LEVEL=DEBUG uv run --locked python -m harness.cli --text "Hello" --json
LOG_LEVEL=DEBUG uv run --locked --extra inference streamlit run harness/app.py
LOG_LEVEL=DEBUG docker compose up -d
docker compose logs -f greeting-classifier
```

INFO records successful model initialization and its duration. DEBUG adds
single prediction duration, route, reason, vocabulary coverage and low
confidence status. Each batch gets one summary with size, total duration
and route counts. Application logs go to stderr with a timestamp, level
and logger name. The CLI reserves stdout for results, so JSON remains
parseable. Results and downloads contain the original text. Operational
logs omit messages, tokens, CSV contents and model paths. The application
does not write log files.

For loading errors, check the trusted artifact, read permissions and locked
dependencies. Correct blank or oversized inputs, thresholds outside
0.5–1.0 and malformed CSV rows before retrying. Choose a new writable
output path for exports. Failed inference produces an error without a
substitute prediction.

## Interactive inference

Run from the repository root with Python 3.12 and the trusted checked-in
pipeline. Both interfaces call `GreetingClassifier` without training.
They recommend a route without calling a retrieval service or LLM.

### Terminal

The CLI uses only the runtime dependencies. With pip, install
`requirements.txt` as above and omit `uv run` from the examples.

```bash
uv sync --locked --no-dev
uv run python -m harness.cli --help
uv run python -m harness.cli --text "Hello"
uv run python -m harness.cli --text "Hello" --threshold 0.85
uv run python -m harness.cli --batch "Hello" "Good morning" "Explain Docker"
uv run python -m harness.cli --interactive
uv run python -m harness.cli --text "Hello" --json
uv run python -m harness.cli --batch "Hello" "Explain Docker" --output predictions.json
```

Observed output for `--text "Hello"` (timing varies)

```text
[1] 'Hello'  |  greeting (1) → rag (low_greeting_probability)
    Confidence 88.49% · Greeting 88.49% · Non-greeting 11.51% · Threshold 90.00%
    Coverage 100.00% · Unknown False · Low confidence True · 0.3043 ms
```

At 0.85 the same message routes to greeting. Its predicted label and
probabilities stay unchanged. Use one mode per invocation. Interactive
mode reuses the model and accepts `/help`, `/quit`, `/exit` or EOF.
`--json` writes a single object, an ordered batch array or one JSON
object per interactive message. Errors and prompts go to stderr.
`--output` creates a new JSON file for single or batch mode and refuses
to overwrite an existing path. Only use `--model-path` with a trusted
local Joblib file because loading one can execute code.

### Streamlit

Install the optional inference extra and keep it enabled when launching.

```bash
uv sync --locked --extra inference
uv run --locked --extra inference streamlit run harness/app.py
```

Alternatively, in an activated Python 3.12 pip environment run

```bash
python -m pip install -r requirements-inference.txt
python -m streamlit run harness/app.py
```

Open the local URL printed by Streamlit. Choose an example or enter a
message, then select **Analyze Message**. The sidebar adjusts the greeting
threshold from 50% to 100%. Reset restores the classifier default.
Confidence measures the predicted class probability. Only fully recognized
greetings meeting the greeting probability threshold qualify for the
greeting route. The threshold is unoptimized and probabilities may be
uncalibrated.

![Single prediction and probability comparison](assets/single.png)

For **Batch Prediction**, enter one message per line or upload a UTF-8
CSV up to 2 MiB with exactly one column named `text`. Quote embedded commas.

```csv
text
Hello
"Hello, what is Python?"
Explain Docker
```

Batches accept 1–1,000 messages of up to 10,000 characters each. Correct
blank or malformed rows before retrying. CSV record numbers include the
header. The table preserves input order and reports amortized batch timing.
Predicted greeting counts can exceed greeting route counts.

![Batch summary and ordered predictions](assets/batch.png)

Download the full results as `prediction.json` or `batch_predictions.json`.
Exports include original messages, full probabilities, thresholds and
routing reasons. Handle them as potentially sensitive data. Inputs and
results stay in session memory. Editing inputs or changing the threshold
clears affected results. The server caches one model and uses a separate
configuration copy for each rerun. Restart after replacing the model.
The information tab reads the dataset quality report independently.

## Model Inference

Run this example from the repository root in the synced environment.
The checked-in model is ready to load without training.

```python
import json

from predictor import GreetingClassifier

classifier = GreetingClassifier(greeting_threshold=0.90)
result = classifier.predict("Hello")
print(json.dumps(result.to_dict(), indent=2))

results = classifier.predict_batch(["Hello", "Good morning", "Explain Docker"])
for item in results:
    print(item.text, item.intent, item.recommended_route, item.routing_reason)
```

The single prediction produced this `PredictionResult` after conversion
to JSON. Timing varies between calls.

```json
{
  "text": "Hello",
  "predicted_label": 1,
  "intent": "greeting",
  "confidence": 0.8848712672037097,
  "greeting_probability": 0.8848712672037097,
  "non_greeting_probability": 0.11512873279629032,
  "greeting_threshold": 0.9,
  "is_low_confidence": true,
  "is_out_of_vocabulary": false,
  "vocabulary_coverage": 1.0,
  "recommended_route": "rag",
  "routing_reason": "low_greeting_probability",
  "inference_latency_ms": 0.235292
}
```

### Loading and input limits

**Only load trusted Joblib files.** Deserialization can execute arbitrary
code before compatibility checks run. Keep paths in application configuration
and never accept them from prediction requests. For a custom artifact use
`GreetingClassifier(model_path="/srv/models/greeting_pipeline.joblib")`.
Use the pinned scikit-learn 1.6.1 environment.

Importing the module performs no model I/O. Each instance loads
`models/greeting_pipeline.joblib` once relative to `predictor.py` and
reuses its fitted vectorizer and classifier. Missing or unreadable files
raise OS errors. Corrupt or incompatible models raise validation errors.
Inference failures raise `RuntimeError` with the original cause. No failure
triggers retraining. A consuming application should define a fallback,
such as forwarding the request to its normal RAG flow.

The constructor accepts `max_input_length=10000` characters per message
and `max_batch_size=1000` messages as configurable engineering defaults.
Supply nonblank strings and a nonempty sequence for batches. A bare
string is invalid as a batch. Type errors raise `TypeError` and invalid
sizes or blank messages raise `ValueError`. The entire batch is checked
before inference. Original text and order are preserved without truncation.

### Confidence and routing

Label 1 means `greeting` and 0 means `non_greeting`. The fitted
`classes_` determines probability column order. Confidence is the predicted
class probability. Either class can have low confidence when this value
falls below the threshold. The threshold accepts finite numbers from
0.5 through 1.0. The default 0.90 is a conservative starting point.
Calibration and threshold optimization remain future work.

Coverage counts occurrences of known features divided by all occurrences
from the fitted CountVectorizer analyzer, including repeats. For example,
`Hello Hello xyzabc123` had coverage 2/3 despite greeting probability
0.9364. No analyzed features gives zero coverage. Partial coverage alone
does not establish intent.

The first matching rule determines the recommendation. Routing uses full
precision and leaves the model prediction unchanged.

| Condition | Route | Reason |
|---|---|---|
| No recognized features | rag | `unknown_vocabulary` |
| Some features unknown | rag | `partial_vocabulary_coverage` |
| Predicted label 0 | rag | `predicted_non_greeting` |
| Greeting probability below threshold | rag | `low_greeting_probability` |
| Fully covered greeting at or above threshold | greeting | `high_confidence_greeting` |

Complete coverage can send genuine greetings to RAG and cannot prevent
all false positives. This module only recommends a route.

The timer covers feature transformation, prediction, probability estimation,
coverage and routing. Loading and input checks are excluded. Each batch
result reports total batch time divided by batch size. This amortized
time does not measure an individual request or establish production performance.

### Observed predictions

| Input | Model intent | Greeting probability | Coverage | Route |
|---|---|---:|---:|---|
| Hello | greeting | 0.8849 | 100% | rag |
| Good morning | greeting | 0.8832 | 100% | rag |
| Explain Docker | greeting | 0.8006 | 0% | rag |
| Hello, what is Python? | non_greeting | 0.4173 | 75% | rag |
| Hello, good morning! | greeting | 0.9354 | 100% | greeting |

## Model Evaluation

### Independent messages

Run `uv run --locked python evaluate.py` to regenerate the
[model evaluation report](reports/model_evaluation.json) without training.

The [50 AI-assisted evaluation messages](data/evaluation_dataset.csv) were
labeled before scoring. Only pure salutations count as greetings.
A greeting followed by a request still needs an answer. Validation found
zero normalized duplicates and zero matches against all 346 training CSV
rows. Paraphrases can still overlap. This sample does not represent
production traffic.

| Category | Messages | Correct classifications |
|---|---:|---:|
| Pure greetings | 15 | 15 |
| Questions and requests | 15 | 7 |
| Mixed greetings and requests | 10 | 5 |
| Unfamiliar terminology | 5 | 0 |
| Conversational non-greetings | 5 | 0 |

Accuracy was **54.00%**. With greeting as the positive class, precision
was 39.47%, recall 100% and F1 56.60%. The confusion matrix was
`[[12, 23], [0, 15]]` (actual rows, predicted columns, non-greeting first).
The classifier labeled 23 of 35 non-greetings as greetings.

### Routing trade-off

Predicted intents stayed fixed across thresholds. False bypasses use
35 actual non-greetings as the denominator. Greeting bypasses use 15
actual greetings. Overall bypass uses all 50. Route precision uses only
messages routed to greeting. Undefined rates are JSON `null`.

| Threshold | Greeting / RAG | False bypass | Greeting bypass | Overall bypass | Route precision |
|---|---:|---:|---:|---:|---:|
| 0.70 | 5 / 45 | 0% | 33.33% | 10% | 100% |
| 0.80 | 3 / 47 | 0% | 20.00% | 6% | 100% |
| 0.85 | 3 / 47 | 0% | 20.00% | 6% | 100% |
| 0.90 (default) | 1 / 49 | 0% | 6.67% | 2% | 100% |
| 0.95 | 0 / 50 | 0% | 0% | 0% | Undefined |

Only six messages had complete vocabulary coverage (6/6 classified
correctly). Partial coverage yielded 20/37 correct and zero coverage
yielded 1/7. The coverage guard routed all 44 incomplete cases to RAG.
For example, “Explain homomorphic encryption.” scored 80.06% greeting
with no recognized features. Even full coverage cannot guarantee meaning.

The default sent 14 genuine greetings to RAG. **0.70 merits further
testing** because it retained the most greetings among settings tied
for fewest false bypasses. All five bypasses were correct, but only
35 non-greetings were tested. Validate on fresh messages before changing
the default. This sweep does not establish a safe operating threshold.

### Original held-out split

These results come from the training CSV. The independent sample has a
different class mix and purpose, so the scores cannot establish improvement
or regression between model versions.

The training script reports metrics on the held-out test set:

- Training and testing sample counts
- Class distribution
- Accuracy
- Precision, Recall and F1-score (binary averaging,
  positive class `1` = greeting)
- Classification report (class-level support)
- Confusion matrix

Both runs used `random_state=42`. Deduplication changed the held-out
examples, so the difference cannot establish an improvement in generalization.

| Metric | Original (70 test rows) | Deduplicated (60 test rows) |
|---|---:|---:|
| Accuracy | 0.8571 | 0.8667 |
| Precision | 0.8049 | 0.8286 |
| Recall | 0.9429 | 0.9355 |
| F1-score | 0.8684 | 0.8788 |

Deduplicated confusion matrix (actual rows, predicted columns in
non-greeting, greeting order) is `[[23, 6], [2, 29]]`.

These values come from a small dataset and a single split.
They are not a guarantee of production performance.

## Performance Benchmark

Run `uv run --locked python benchmark.py` to regenerate the
[local benchmark report](reports/benchmark_results.json). External timing
covers complete public prediction calls, including validation and result
creation. Model initialization took 0.620 ms separately. The benchmark
cycles through the evaluation messages, with 20 warm-ups then 200 single
calls and 3 warm-ups then 20 measured calls per batch size.

| Messages per call | Mean ms | Median ms | P95 ms | Mean ms/message | Messages/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0811 | 0.0791 | 0.0935 | 0.0811 | 12,327 |
| 10 | 0.1367 | 0.1357 | 0.1491 | 0.0137 | 73,170 |
| 50 | 0.3700 | 0.3695 | 0.3819 | 0.0074 | 135,132 |

Median and nearest-rank P95 measure entire calls. Mean cost per message
is amortized. Throughput divides total messages by total measured time.
This short sequential run used Python 3.12.7 on arm64 macOS. Hardware,
software, message lengths and system load affect results. Production
concurrency, networking and retrieval were outside the measurement.

## Limitations

- Performance depends on the training dataset.
- Bag-of-Words does not capture full semantic context.
- Unseen vocabulary may affect predictions.
- Normalized matching can miss paraphrases, punctuation variants and
  other near-duplicates. Semantic overlap may remain across partitions.
- Some non-greeting questions (for example,
  "How does vector search work?") can be classified as
  greetings.
- Mixed greeting and question messages require
  additional evaluation.

## License

Copyright (c) 2026 Narendiran Thirunavukkarasu

The [MIT License](LICENSE) covers the project's original source code.
You may use, modify, distribute, sublicense and sell copies of that code.
Include the copyright and permission notices in all copies or substantial
portions, including copies distributed in containers. The software comes
without warranty.

This grant excludes datasets, the trained model, documentation, generated
reports, images and third-party materials. Their reuse terms are separate.

### Data and model provenance

- **Training data.** [The original CSV](greeting_dataset.csv) entered Git as
  `traingingdata.csv` in `dd15155` and was renamed without changes in
  `47401c6`. The maintainer compiled the CSV using some sentences from
  freely accessible internet sources. The specific sources, licenses,
  required credits and redistribution permissions remain unverified.
  You can train on your own appropriately licensed data using the schema above.
- **Evaluation data.** The [50 evaluation cases](data/evaluation_dataset.csv)
  were drafted with AI assistance for this project and labeled before
  scoring (`7b5d828`). No separate reuse terms have been confirmed.
- **Model.** [The trainer](trainer.py) saves a fitted CountVectorizer and
  LogisticRegression pipeline in [Joblib format](models/greeting_pipeline.joblib).
  Licensing the training code does not settle rights to distribute the
  weights and learned vocabulary. The artifact's license and redistribution
  rights remain unverified. Only load trusted Joblib files.

Confirm the data and model rights before promoting or redistributing the
full repository or the Docker image that bundles the model. Check reports
that reproduce example messages, documentation and visual assets separately.

### Third-party software

Dependencies retain their own licenses. Preserve applicable copyright
notices, license texts and disclaimers, including any required Apache
NOTICE material. Before distributing an image, review the actual Linux
wheels and [Python base image](https://github.com/docker-library/docs/tree/master/python#license)
for additional notices, source availability and relinking obligations.
Scientific wheels can bundle native libraries with separate terms.

## Author

**Narendiran T**

[GitHub](https://github.com/NarendiranT)
