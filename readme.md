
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

**Local experiment only.** The new data and model are pending organizational
clearance and human review. See [provenance and usage rights](DATASET.md)
before sharing this repository, its reports or a container image.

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
│   ├── baseline_v1/
│   ├── model_comparison.json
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
├── DATASET.md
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

The [new training CSV](greeting_dataset.csv) contains 1,000 usable AI-assisted
messages. There are 400 pure greetings and 600 non-greetings (300 general,
150 mixed, 100 technical and 50 conversational). Standalone social check-ins
count as greetings. A substantive request always takes precedence. See
[DATASET.md](DATASET.md) for the full policy and data review.

Validation found no missing, blank or invalid fields, conflicting labels,
exact duplicates or normalized duplicate groups. The 1.5 majority/minority
ratio raises an informational warning. Training preserves those proportions.
NFC normalization, case folding and whitespace collapsing serve comparison
only. Same-label duplicates keep their first original text in memory.
Conflicting labels stop training. The 800 training and 200 held-out rows
shared zero normalized sentences.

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
The [GitHub-hosted Docker job for commit e40d85b](https://github.com/NarendiranT/greeting-intent-classifier/actions/runs/49557521760/job/152588005670)
passed the build, health, non-root, CLI and model checksum checks on its
runner with the replacement model. Only the runner architecture was tested.
Docker was unavailable on the local ARM64 Mac. The inspect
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
    Confidence 67.22% · Greeting 67.22% · Non-greeting 32.78% · Threshold 90.00%
    Coverage 100.00% · Unknown False · Low confidence True · 0.2764 ms
```

At 0.85 the same message still routes to RAG. Its predicted label and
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

These UI screenshots show the historical model. Current scores differ.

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
  "confidence": 0.6721624474808655,
  "greeting_probability": 0.6721624474808655,
  "non_greeting_probability": 0.3278375525191345,
  "greeting_threshold": 0.9,
  "is_low_confidence": true,
  "is_out_of_vocabulary": false,
  "vocabulary_coverage": 1.0,
  "recommended_route": "rag",
  "routing_reason": "low_greeting_probability",
  "inference_latency_ms": 0.227333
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
0.8785. No analyzed features gives zero coverage. Partial coverage alone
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
| Hello | greeting | 0.6722 | 100% | rag |
| Good morning | greeting | 0.7714 | 100% | rag |
| Explain Docker | non_greeting | 0.1057 | 100% | rag |
| Hello, what is Python? | non_greeting | 0.0885 | 100% | rag |
| Hello, good morning! | greeting | 0.9225 | 100% | greeting |

## Model Evaluation

Run from the repository root. Training overwrites the local model. The
last two commands refresh the current reports. The historical archive
and paired comparison are snapshots of this experiment.

```bash
uv run --locked python dataset_validator.py
uv run --locked python trainer.py
uv run --locked python evaluate.py
LOG_LEVEL=INFO uv run --locked python benchmark.py
```

### Internal holdout

The unchanged stratified split (seed 42) left 80 greetings and 120
non-greetings for testing. Accuracy was 89.50%, greeting precision 84.71%,
recall 90.00% and F1 87.27%. The confusion matrix was
`[[107, 13], [8, 72]]`. All matrices below use actual rows and predicted
columns in non-greeting, greeting order.

### Frozen synthetic challenge

The [100 external cases](data/evaluation_dataset.csv) were labeled and
frozen before training or scoring. They share no normalized sentences
with either training CSV or the earlier 50 cases. Both new splits were
written in the same AI session, so shared phrasing and style remain possible.

[Paired comparison](reports/model_comparison.json) ·
[Replacement evaluation](reports/model_evaluation.json)

| Same 100 cases | Original | Replacement |
|---|---:|---:|
| Accuracy | 56.00% | 91.00% |
| Greeting precision | 39.71% | 83.87% |
| Greeting recall | 90.00% | 86.67% |
| Greeting F1 | 55.10% | 85.25% |
| False positives among 70 non-greetings | 41 (58.57%) | 5 (7.14%) |
| Confusion matrix | [[29, 41], [3, 27]] | [[65, 5], [4, 26]] |
| Genuine greeting bypasses at 0.90 | 0/30 (0%) | 9/30 (30%) |
| Incorrect greeting bypasses at 0.90 | 0/70 | 0/70 |
| Mean vocabulary coverage | 50.85% | 79.54% |
| Complete / partial / unknown | 3 / 92 / 5 | 37 / 63 / 0 |
| Vocabulary size | 427 | 1,233 |
| Model bytes | 9,488 | 25,680 |

The replacement correctly classified 26/30 greetings, 25/25 general
messages, 16/20 mixed requests, 15/15 technical queries and 9/10
conversational cases. It corrected the overall tendency to overpredict
greetings on this sample at the cost of one more missed greeting.
Complete coverage yielded 35/37 correct and partial coverage 56/63.
No case had zero coverage, so its accuracy is undefined.

### Exploratory routing comparison

All five thresholds produced zero false bypasses out of 70 non-greetings
for each model. This small sample cannot establish zero production risk.
The original routed all 100 to RAG at 0.90, making route precision undefined.
Replacement route precision was 100% at each tested threshold. Only the
replacement's routes are shown in the last three columns.

| Threshold | Original correct bypasses | New correct bypasses / 30 | New RAG | New overall bypass |
|---|---:|---:|---:|---:|
| 0.70 | 3 | 21 (70%) | 79 | 21% |
| 0.80 | 1 | 16 (53.33%) | 84 | 16% |
| 0.85 | 0 | 12 (40%) | 88 | 12% |
| 0.90 (default) | 0 | 9 (30%) | 91 | 9% |
| 0.95 | 0 | 4 (13.33%) | 96 | 4% |

All five classification false positives had partial coverage and went to
RAG. At the default, 21 genuine greetings also went to RAG. Thresholds
were observed only. Use a separate development set and fresh final test
cases for any future tuning.

### Historical results on other data

The [baseline archive](reports/baseline_v1/manifest.json) records the
original 346 rows, 296 after deduplication, and 86.67% accuracy on that
60-row holdout. On the [former 50 cases](reports/baseline_v1/model_evaluation.json)
accuracy was 54%, precision 39.47%, recall 100% and F1 56.60%. There were
23/35 false positives, 0/35 false bypasses and 1/15 greeting bypasses at
0.90. These figures describe different inputs and are excluded from the
paired comparison.

## Performance Benchmark

[Local benchmark](reports/benchmark_results.json) ·
[Historical benchmark](reports/baseline_v1/benchmark_results.json)

Both models used the same frozen message cycle, INFO logging, Python 3.12.7,
scikit-learn 1.6.1 and 12-logical-CPU arm64 Mac. Initialization took 0.623 ms
for the original and 1.366 ms for the replacement, separately from inference.

| Model / batch size | Mean ms | Median ms | P95 ms | Mean ms/message | Messages/s |
|---|---:|---:|---:|---:|---:|
| Original / 1 | 0.0829 | 0.0809 | 0.0945 | 0.0829 | 12,056 |
| Replacement / 1 | 0.0883 | 0.0816 | 0.1130 | 0.0883 | 11,319 |
| Original / 10 | 0.1565 | 0.1638 | 0.1755 | 0.0156 | 63,917 |
| Replacement / 10 | 0.1435 | 0.1412 | 0.1635 | 0.0143 | 69,707 |
| Original / 50 | 0.3743 | 0.3751 | 0.3958 | 0.0075 | 133,594 |
| Replacement / 50 | 0.4264 | 0.4072 | 0.5434 | 0.0085 | 117,249 |

External timing covered 200 single calls after 20 warm-ups and 20 batches
after three warm-ups per size. Median and nearest-rank P95 measure complete
calls. Batch cost per message is amortized. These short in-process runs
depend on hardware and load. They measure neither network latency nor LLM
cost savings. The earlier 50-message workload had 0.0935 ms single P95
and 10.96× batch-50 throughput relative to its own single calls.

## Limitations

- Performance depends on the training dataset.
- Bag-of-Words does not capture full semantic context.
- Unseen vocabulary may affect predictions.
- Normalized matching can miss paraphrases, punctuation variants and
  other near-duplicates. Semantic overlap may remain across partitions.
- Four mixed requests were mistaken for greetings on the new challenge.
  Additional testing on independently reviewed traffic is needed.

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

[DATASET.md](DATASET.md) describes the AI-assisted CSVs, labeling policy,
historical Git exposure and review requirements. Only local experimentation
is authorized. CC BY 4.0 for the two new datasets and MIT for the new
pipeline are intended future terms, pending clearance. No new public grant
is made for these materials or reports. The old internet-sourced training
examples and artifacts remain in Git history with unresolved rights.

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
