#!/usr/bin/env bash
set -euo pipefail
arch=$1
image=$2
name="classifier-$arch"
cleanup() {
  if (( $? )); then
    docker inspect --format '{{json .State}}' "$name" || true
    docker logs --tail 80 "$name" || true
  fi
  docker rm -f "$name" >/dev/null || true
}
trap cleanup EXIT
test "$(docker image inspect -f '{{.Os}}/{{.Architecture}}' "$image")" = "linux/$arch"
docker image inspect -f '{{json .Config.Labels}}' "$image" | python3 -c '
import json, os, sys
labels=json.load(sys.stdin)
for field, key in [("source","SOURCE"),("revision","SHA"),("version","VERSION")]:
    assert labels["org.opencontainers.image."+field] == os.environ[key], field
'
docker run -d --name "$name" --platform "linux/$arch" -p 127.0.0.1::8501 "$image"
for _ in {1..90}; do
  state=$(docker inspect -f '{{.State.Health.Status}}' "$name")
  [[ "$state" == healthy ]] && break
  [[ "$state" == starting ]] || exit 1
  sleep 2
done
test "$state" = healthy
endpoint=$(docker port "$name" 8501/tcp)
test "$(curl --max-time 10 -fsS "http://$endpoint/_stcore/health")" = ok
test "$(docker exec "$name" id -u)" -gt 0
docker exec "$name" sh -ec 'test ! -e greeting_dataset.csv && test ! -e data && test ! -e reports/baseline_v1 && test ! -e trainer.py && test ! -e .venv/bin/pytest && test ! -e .venv/bin/ruff'
docker exec "$name" sha256sum LICENSE models/greeting_pipeline.joblib > "$RUNNER_TEMP/actual"
(cd release && sha256sum LICENSE models/greeting_pipeline.joblib) | diff - "$RUNNER_TEMP/actual"
docker exec "$name" python -m harness.cli --text Hello --json > "$RUNNER_TEMP/single"
docker exec "$name" python -m harness.cli --batch Hello 'Explain Docker' 'Hi, explain RAG' --json > "$RUNNER_TEMP/batch"
python3 - "$RUNNER_TEMP" <<'PY'
import json, math, sys
from pathlib import Path
folder = Path(sys.argv[1])
single = json.loads((folder / "single").read_text())
batch = json.loads((folder / "batch").read_text())
assert single["text"] == "Hello"
assert [r["text"] for r in batch] == ["Hello", "Explain Docker", "Hi, explain RAG"]
for row in [single, *batch]:
    for key in ("confidence", "greeting_probability", "non_greeting_probability", "vocabulary_coverage"):
        assert type(row[key]) in (int, float) and 0 <= row[key] <= 1
    p, q = row["greeting_probability"], row["non_greeting_probability"]
    assert math.isclose(p + q, 1, abs_tol=1e-7)
    assert row["intent"] in ("greeting", "non_greeting")
    greeting = row["intent"] == "greeting"
    assert row["predicted_label"] == int(greeting)
    assert row["confidence"] == (p if greeting else q)
    assert row["greeting_threshold"] == 0.90
    bypass = greeting and p >= 0.90 and row["vocabulary_coverage"] == 1
    assert row["recommended_route"] == ("greeting" if bypass else "rag")
PY
