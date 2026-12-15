# syntax=docker/dockerfile:1
FROM python:3.12-slim AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv sync --locked --no-dev --extra inference \
    --no-install-project --no-python-downloads --no-build

FROM python:3.12-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    HOME=/home/classifier \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN groupadd --system classifier && \
    useradd --system --gid classifier --create-home --home-dir /home/classifier classifier

# Keep application code and weights owned by root. Only the home needs to be writable.
COPY --from=dependencies /app/.venv /app/.venv
COPY LICENSE logging_config.py predictor.py schemas.py ./
COPY harness/__init__.py harness/app.py harness/cli.py ./harness/
COPY models/greeting_pipeline.joblib ./models/
COPY reports/dataset_quality.json ./reports/

USER classifier:classifier
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; import sys; r=urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3); sys.exit(r.status != 200 or r.read().strip() != b'ok')"]

CMD ["python", "-m", "streamlit", "run", "harness/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"]
