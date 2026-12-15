"""Promote the tested local OCI index. Run only in the protected job."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from release import STABLE


def run(*args):
    subprocess.run(args, check=True)


def raw(reference):
    return subprocess.check_output(["skopeo", "inspect", "--raw", reference])


def digest(content):
    return "sha256:" + hashlib.sha256(content).hexdigest()


def existing_tags(image):
    result = subprocess.run(
        ["skopeo", "list-tags", "docker://" + image], capture_output=True, text=True
    )
    if result.returncode:
        # Only a registry-confirmed missing repository permits the first upload.
        if "name unknown" in result.stderr.lower() or "NAME_UNKNOWN" in result.stderr:
            return set()
        sys.exit(
            "Cannot confirm registry state. Check GHCR package access. " + result.stderr
        )
    return set(json.loads(result.stdout)["Tags"] or [])


def aliases(version, tags):
    if version in tags:
        sys.exit("Full version already exists. Never replace it.")

    def numbers(tag):
        return tuple(map(int, tag.split(".")))

    current = numbers(version)
    released = [numbers(tag) for tag in tags if re.fullmatch(STABLE, tag)]
    minor = version.rsplit(".", 1)[0]
    for alias, group in [
        (minor, [v for v in released if v[:2] == current[:2]]),
        ("latest", released),
    ]:
        if not group or current > max(group):
            yield alias, {".".join(map(str, v)) for v in group}


def check_index(content):
    entries = json.loads(content)["manifests"]
    platforms = {
        (item["platform"]["os"], item["platform"]["architecture"]) for item in entries
    }
    if len(entries) != 2 or platforms != {("linux", "amd64"), ("linux", "arm64")}:
        sys.exit("Expected exactly linux/amd64 and linux/arm64.")


def main():
    image, version = os.environ["IMAGE"], os.environ["VERSION"]
    if image != "ghcr.io/narendirant/greeting-intent-classifier" or not re.fullmatch(
        STABLE, version
    ):
        sys.exit("Invalid target.")
    archive = "oci-archive:" + os.environ["RUNNER_TEMP"] + "/image.tar"
    content = raw(archive)
    check_index(content)
    sha = digest(content)
    remote = "docker://" + image
    tags = existing_tags(image)
    moves = list(aliases(version, tags))
    for alias, older in moves:
        if alias in tags:
            previous = raw(f"{remote}:{alias}")
            if not any(previous == raw(f"{remote}:{tag}") for tag in older):
                sys.exit(
                    f"Cannot associate {alias} with an older release. Inspect manually."
                )
    run("skopeo", "copy", "--all", "--preserve-digests", archive, f"{remote}:{version}")
    print(f"Published {image}@{sha}", flush=True)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as out:
        print(f"Verified local index for {version} — `{image}@{sha}`", file=out)
    run("docker", "buildx", "imagetools", "inspect", f"{image}:{version}")
    if digest(raw(f"{remote}:{version}")) != sha:
        sys.exit(
            "Registry digest differs from the local index. Stop before moving aliases."
        )
    for item in json.loads(content)["manifests"]:
        arch = item["platform"]["architecture"]
        pinned = f"{image}@{item['digest']}"
        run("docker", "pull", "--platform", f"linux/{arch}", pinned)
        run("bash", ".github/cd/smoke.sh", arch, pinned)
    for alias, _ in moves:
        run(
            "docker",
            "buildx",
            "imagetools",
            "create",
            "--tag",
            f"{image}:{alias}",
            f"{image}@{sha}",
        )
        if digest(raw(f"{remote}:{alias}")) != sha:
            sys.exit(f"Verify the {alias} digest manually.")


if __name__ == "__main__":
    main()
