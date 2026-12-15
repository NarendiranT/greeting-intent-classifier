"""Resolve a stable published release and require CI on the same commit."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib

VERSION = r"(?:0|[1-9][0-9]*)"
STABLE = rf"{VERSION}\.{VERSION}\.{VERSION}"


def api(endpoint):
    return json.loads(
        subprocess.check_output(
            ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{endpoint}"]
        )
    )


def resolve(tag):
    if not re.fullmatch("v" + STABLE, tag):
        sys.exit("Expected a stable vMAJOR.MINOR.PATCH release.")
    release = api(f"releases/tags/{tag}")
    if (
        release["tag_name"] != tag
        or release["draft"]
        or release["prerelease"]
        or not release["published_at"]
    ):
        sys.exit("Select an existing published stable GitHub Release.")
    sha = api(f"commits/refs/tags/{tag}")["sha"]
    if not re.fullmatch("[a-f0-9]{40}", sha):
        sys.exit("Invalid release commit.")
    runs = api(
        f"actions/workflows/ci.yml/runs?head_sha={sha}&status=success&per_page=100"
    )
    if not any(
        run["head_sha"] == sha
        and run["status"] == "completed"
        and run["conclusion"] == "success"
        and run["event"] in ("push", "workflow_dispatch")
        and run["path"] == ".github/workflows/ci.yml"
        for run in runs["workflow_runs"]
    ):
        sys.exit(f"Run CI (ci.yml) successfully on {tag} at {sha} before retrying.")
    return sha


def verify(root, version):
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    if project["version"] != version:
        sys.exit("Tag differs from the tagged pyproject.toml version.")
    if not (root / "LICENSE").is_file() or not re.search(
        r"^COPY [^\n]*\bLICENSE\b", (root / "Dockerfile").read_text(), re.M
    ):
        sys.exit(
            "Tagged Dockerfile lacks LICENSE. Cut a new patch release without retagging."
        )

    def digest(path):
        return hashlib.sha256((root / path).read_bytes()).hexdigest()

    def report(name):
        return json.loads((root / f"reports/{name}.json").read_text())

    model = digest("models/greeting_pipeline.joblib")
    data = digest("data/evaluation_dataset.csv")
    training = digest("greeting_dataset.csv")
    comparison = report("model_comparison")
    current = comparison["replacement"]
    if (
        report("dataset_quality")["sha256"] != training
        or current["training_sha256"] != training
        or current["model_sha256"] != model
        or comparison["evaluation_sha256"] != data
    ):
        sys.exit("Tagged data or model differs from the quality/comparison reports.")
    for name in ("model_evaluation", "benchmark_results"):
        record = report(name)
        if record["model_sha256"] != model or record["evaluation_sha256"] != data:
            sys.exit(f"Artifact mismatch in {name}.")
    return model


if __name__ == "__main__":
    tag = os.environ["TAG"]
    sha = resolve(tag)
    if os.getenv("EXPECTED_SHA") and sha != os.environ["EXPECTED_SHA"]:
        sys.exit("Release commit changed. Stop and investigate.")
    if os.getenv("GITHUB_EVENT_NAME") == "release" and sha != os.environ["GITHUB_SHA"]:
        sys.exit("Published event SHA differs from tag.")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"sha={sha}", f"version={tag[1:]}", sep="\n", file=output)
