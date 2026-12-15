# Development guide

[Back to the project](../readme.md)

## Project Structure

```text
greeting-intent-classifier/
├── .github/
│   ├── cd/
│   └── workflows/
│       ├── ci.yml
│       └── publish.yml
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── batch.png
│   └── single.png
├── data/
│   └── evaluation_dataset.csv
├── docs/  (guides and images/)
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

## Dependency management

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

## Code quality

Run both checks from the repository root.

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
```

In an activated pip development environment, omit `uv run --locked`.
Use `ruff format .` to apply formatting.

## Dataset quality

Run either command from the repository root after installation.

```bash
uv run --locked python dataset_validator.py  # Validate and check the split without fitting
uv run --locked python trainer.py            # Repeat validation, train, evaluate and save
```

Both commands write [the quality report](../reports/dataset_quality.json)
relative to the scripts, including on validation failure. The report
records the CSV SHA-256, counts, warnings and errors. Unreached metrics
are `null`. A failure returns a nonzero exit code and leaves any existing
model in place.

Each row in `greeting_dataset.csv` requires a text `Sentence` and a binary
`Label` (0 for non-greeting, 1 for greeting). Empty CSV fields count as
missing. Whitespace-only sentences count as blank. Missing columns,
missing or invalid values, conflicting labels, absent classes and splits
that cannot represent both classes in both partitions block training.

Training replaces the local Joblib file. Evaluation and benchmarking write
their own JSON reports. Use an authorized working copy and preserve the
paired snapshot and archive. These commands are unnecessary for inference.

```bash
uv run --locked python evaluate.py
LOG_LEVEL=INFO uv run --locked python benchmark.py
```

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

# Statement coverage, including logging
uv run --locked --extra inference pytest -q \
  --cov=dataset_validator --cov=trainer --cov=predictor \
  --cov=schemas --cov=harness --cov=logging_config --cov-report=term-missing \
  --cov-report=xml:coverage.xml --cov-report=html:htmlcov
```

The shared fixtures in `tests/conftest.py` build a balanced ten-row DataFrame
and serialize a fitted test pipeline under pytest’s temporary directory.
The core run passed 23 tests with two UI skips. All 25 passed with Streamlit.
The selected modules measured 73% statement coverage (435 of 596 statements),
including 21 of 21 in `logging_config.py`. Inspect `htmlcov/index.html` for
missed lines. CI has no minimum coverage gate.

## Continuous Integration

The [CI workflow](../.github/workflows/ci.yml) runs two independent Ubuntu jobs
on pushes to `main`, pull requests targeting `main` and manual runs.
A newer run cancels an older run for the same branch or pull request.

- **quality** checks `uv.lock`, installs locked development and inference
  dependencies on Python 3.12, checks Ruff lint and formatting, and runs
  pytest including Streamlit AppTest. UV caches dependencies using
  `uv.lock`. Coverage is informational.
- **docker** validates [Compose](../docker-compose.yaml), builds the image,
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

## Container delivery

[CI](../.github/workflows/ci.yml) tests changes on pushes and pull requests.
[CD](../.github/workflows/publish.yml) validates published stable releases
against successful CI and tests the tagged Dockerfile on both target platforms.
Only an approved manual run may write to GHCR. See the
[release guide](releasing.md#container-delivery) for authorization and rollback.

## Container build

Both stages use `python:3.12-slim`. The builder uses UV 0.13.15 to sync
the locked runtime and inference extra from binary wheels into `/app/.venv`.
BuildKit caches downloads separately. Code-only edits can reuse the
dependency layer. The runtime copies the environment, inference modules,
model and quality report. UV, development packages and training inputs
stay out of the final stage. Startup runs Python directly.

See [local Compose and health checks](getting-started.md) for startup and diagnostics.

## Logging and Error Handling

The CLI and Streamlit configure Python standard-library logging on the
`greeting_classifier` namespace. Importing the predictor leaves logging
configuration unchanged. Set `LOG_LEVEL` to `DEBUG`, `INFO` (default),
`WARNING`, `ERROR` or `CRITICAL`, in any case. Invalid values produce a
warning and fall back to `INFO`.

```bash
LOG_LEVEL=DEBUG uv run --locked python -m harness.cli --text "Hello, workshop crew!" --json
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
