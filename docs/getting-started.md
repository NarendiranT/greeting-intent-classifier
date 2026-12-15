# Getting started

[Back to the project](../readme.md)

Use an authorized local checkout with a trusted model. Run commands from
the repository root. Keep data, screenshots, models and images local
while [release checks](../DATASET.md) are pending.

## Python 3.12

**Joblib can execute code when loading an artifact.** Verify its source
before starting either interface, including inside Docker.

The checked-in model was serialized with scikit-learn 1.6.1. That version
is pinned so inference does not cross scikit-learn releases. SciPy is
constrained to `>=1.6.0,<1.16` because 1.16 deprecates, and 1.18 removes,
a solver option that scikit-learn 1.6.1 still passes.

## Recommended installation using UV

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
uv sync --locked --no-dev
uv run --locked --no-dev python -m harness.cli --help
```

Use `uv sync --locked` for development. Add `--extra inference` for Streamlit.

## Alternative installation using pip

Use Python 3.12 in a fresh environment. On Windows activate with
`.venv\Scripts\activate` in Command Prompt instead of `source`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.txt
python -m harness.cli --help
```

Choose `requirements-inference.txt` for the UI or `requirements-dev.txt`
for core development tools. Omit `uv run --locked --no-dev` when using pip.

## Terminal

```bash
uv run --locked --no-dev python -m harness.cli --text "Hello, workshop crew!" --threshold 0.80
uv run --locked --no-dev python -m harness.cli --batch "Hello, workshop crew!" "Why is my build queued?"
uv run --locked --no-dev python -m harness.cli --interactive
uv run --locked --no-dev python -m harness.cli --text "Why is my build queued?" --json
uv run --locked --no-dev python -m harness.cli --batch "Hello, workshop crew!" "Why is my build queued?" --output predictions.json
```

At 0.80 the workshop greeting clears the threshold. The predicted label and
probabilities stay unchanged. Use one mode per invocation. Interactive
mode reuses the model and accepts `/help`, `/quit`, `/exit` or EOF.
`--json` writes a single object, an ordered batch array or one JSON
object per interactive message. Errors and prompts go to stderr.
`--output` creates a new JSON file for single or batch mode and refuses
to overwrite an existing path. Only use `--model-path` with a trusted
local Joblib file because loading one can execute code.

## Streamlit

Install the optional inference extra and keep it enabled when launching.

```bash
uv sync --locked --extra inference
uv run --locked --extra inference streamlit run harness/app.py
```

Alternatively, in an activated Python 3.12 pip environment run

```bash
python -m pip install --require-hashes -r requirements-inference.txt
python -m streamlit run harness/app.py
```

Open the local URL printed by Streamlit. Choose an example or enter a
message, then select **Analyze Message**. The sidebar adjusts the greeting
threshold from 50% to 100%. Reset restores the classifier default.
Confidence measures the predicted class probability. Only fully recognized
greetings meeting the greeting probability threshold qualify for the
greeting route. The threshold is unoptimized and probabilities may be
uncalibrated.

For **Batch Prediction**, enter one message per line or upload a UTF-8
CSV up to 2 MiB with exactly one column named `text`. Quote embedded commas.

```csv
text
"Hello, workshop crew!"
Why is my build queued?
```

Batches accept 1–1,000 messages of up to 10,000 characters each. Correct
blank or malformed rows before retrying. CSV record numbers include the
header. The table preserves input order and reports amortized batch timing.

Download the full results as `prediction.json` or `batch_predictions.json`.
Exports include original messages, full probabilities, thresholds and
routing reasons. Handle them as potentially sensitive data. Inputs and
results stay in session memory. Editing inputs or changing the threshold
clears affected results. The server caches one model and uses a separate
configuration copy for each rerun. Restart after replacing the model.
The information tab reads the dataset quality report independently.

![Model information showing the 800 and 200 split and class counts](images/streamlit-model-info.png)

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
docker compose exec -T greeting-classifier python -m harness.cli --text "Hello, workshop crew!" --json
docker compose exec -T greeting-classifier python -m harness.cli --batch "Hello, workshop crew!" "Why is my build queued?" --json
docker compose exec -T greeting-classifier id
docker image inspect greeting-intent-classifier:local --format '{{.Os}}/{{.Architecture}} {{.Size}} bytes'
docker compose down
```

To run without Compose, stop the Compose service first.

```bash
docker build -t greeting-intent-classifier:local .
docker run --rm -p 127.0.0.1:8501:8501 greeting-intent-classifier:local
```

## Troubleshooting

Set `LOG_LEVEL=DEBUG` before the launch command for diagnostics on stderr.
The [development guide](development.md) lists levels and privacy details.
If Streamlit is missing, include the inference extra on every UV launch.
If UV reports a stale lock, check the checkout and run `uv lock --check`.
For model errors, verify provenance, path and read permissions before retrying.

If startup fails, check `docker info`, port availability and
`docker compose logs --tail=100 greeting-classifier`. Confirm that
`models/greeting_pipeline.joblib` is present and trusted before rebuilding.

## GitHub Packages

**Future usage only.** Use the local Compose instructions above until the
maintainer confirms clearance, publication, visibility and platform support.
The existing v0.1.0 Dockerfile omits the source license notice. These examples
assume a later approved 0.1.1 image. Substitute the actual published version.

For a private package, authorized readers must first sign in to GHCR with
their approved package-read credentials using `docker login ghcr.io`.
Never put credentials in the Dockerfile or shell history. Public pulls
normally need no login. The workflow uses its own short-lived GitHub token.

```bash
image=ghcr.io/narendirant/greeting-intent-classifier:0.1.1
docker buildx imagetools inspect "$image"
docker pull "$image"
docker run --rm -p 127.0.0.1:8501:8501 "$image"
```

Open [localhost](http://localhost:8501). Stop the server with Ctrl+C before
reusing the same port. To enable diagnostics or run the CLI directly, use
the same shell and image variable.

```bash
docker run --rm -e LOG_LEVEL=DEBUG -p 127.0.0.1:8501:8501 "$image"
docker run --rm "$image" python -m harness.cli --text "Hello" --json
docker run --rm "$image" python -m harness.cli --batch "Hello" "Explain Docker" "Hi, explain RAG" --json
```

For a manifest mismatch, compare `docker info` with the platforms from
`imagetools inspect`. Use Linux containers and a matching architecture.
An execution format error can indicate missing emulation. A denied pull
can indicate a missing package or insufficient access. Confirm the tag and
visibility with the owner before retrying.
