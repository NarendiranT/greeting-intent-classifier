# Releasing the classifier

[README](../readme.md) · [Changelog](../CHANGELOG.md) · [GitHub Releases](https://github.com/NarendiranT/greeting-intent-classifier/releases)

**Publication is on hold.** The initial experimental candidate has no release date.
Do not push a tag or publish until the [clearance checks](../DATASET.md) and
maintainer approval are complete.

## Version policy

Read the application version from `[project].version` in [pyproject.toml](../pyproject.toml).
Use MAJOR for breaking changes, MINOR for backward-compatible features and
PATCH for compatible fixes. Prefix the corresponding Git tag with `v`.
Never move a published tag or reuse a published version.

| Example | Reason to release |
|---|---|
| 0.1.1 | Bug fixes or documentation corrections |
| 0.2.0 | Compatible inference features or a promoted model improvement |
| 0.3.0 | Additional evaluation or supported functionality |
| 1.0.0 | A stable public interface after sufficient validation |

Version data and models independently. The [baseline archive](../reports/baseline_v1/manifest.json)
identifies the original artifacts as v1 for comparison. The replacement CSV pair
and fitted pipeline each start at v2 in this inventory. These are revision
labels independent of application releases.

## Initial candidate inventory

| Component | Revision | Details |
|---|---|---|
| Application | 0.1.0 | Default greeting threshold 0.90 with complete vocabulary coverage |
| Training CSV | v2 | 1,000 usable rows, 800 fit and 200 held out |
| Evaluation CSV | v2 | 100 synthetic cases, 30 greetings and 70 non-greetings |
| Model | v2 | CountVectorizer → LogisticRegression, 25,680 bytes (25.08 KiB) |

Run the following from the repository root and compare each SHA-256 digest.

```bash
shasum -a 256 greeting_dataset.csv data/evaluation_dataset.csv models/greeting_pipeline.joblib
```

| File | SHA-256 |
|---|---|
| `data/evaluation_dataset.csv` | `248045117ae7a790ae07045ed0b258020486cbd168225ee2110cb72e7669efa0` |
| `greeting_dataset.csv` | `3de8b0428aabcf80f5537d8f5ffe03cb3e2706b68d01a953f6189689919ba1d2` |
| `models/greeting_pipeline.joblib` | `1893f8736b32702e2d3c17b0c4b60a332e14ed420e0724c3c30fa02770819bb0` |

For a promoted change, increment only the affected data or model revision.
Record the new hashes, fit counts, results on comparable inputs, relevant
benchmarks and regression results in the existing reports and release documentation.
Explain trade-offs in the changelog and release notes. A training experiment
alone does not trigger an application version bump.

## Prepare and validate locally

**1.** Review the diff since the last tag with `git log --oneline <previous-tag>..HEAD`.
   For the first release review the full history, working tree and tracked files.
**2.** Check local and remote tags and GitHub Releases, including drafts visible
   to maintainers. Select an unused version using the policy above.
**3.** Update `pyproject.toml` if needed. If project metadata changes, run
   `uv lock` and inspect the diff for unintended dependency changes.
**4.** Move selected changes from Unreleased into the version heading.
   Keep the date blank until publication is approved and the date is known.
   Prepare a local `RELEASE_NOTES.md` outside version control.
**5.** Check the lockfile, run both test configurations and check code quality.

```bash
uv lock --check
uv run --locked pytest -q
uv run --locked --extra inference pytest -q
uv run --locked --extra inference ruff check .
uv run --locked --extra inference ruff format --check .
```

**6.** Validate Compose and run the [container checks](getting-started.md)
   on a Docker host. Confirm health, non-root execution, model digest and CLI output.

```bash
docker compose config --quiet
docker compose up --build -d --wait --wait-timeout 90
docker compose exec -T greeting-classifier id -u
docker compose exec -T greeting-classifier sha256sum models/greeting_pipeline.joblib
docker compose exec -T greeting-classifier python -m harness.cli --text "Hello, workshop crew!" --json
docker compose down
```

**7.** Match the training hash and counts against [quality](../reports/dataset_quality.json).
   Match model and evaluation hashes, threshold and metrics across
   [evaluation](../reports/model_evaluation.json), [comparison](../reports/model_comparison.json)
   and [benchmarks](../reports/benchmark_results.json). Use the replacement section
   for v2. Verify the same evaluation set was used for both models.
**8.** Confirm human review, organizational terms, redistribution and attribution
   authority, historical permissions and third-party obligations. Inspect
   `git ls-files` and the candidate archive. GitHub automatically supplies
   source archives including tracked CSVs, the model and screenshots.
   Omitting attachments cannot remove those files. Stop if clearance is incomplete.

## Publish only after explicit approval

**9.** Commit and push the approved files. For this first release, review the
   dated changelog and final license wording before committing. Use a clean
   checkout on main and keep the local notes out of the commit.

```bash
git add pyproject.toml uv.lock CHANGELOG.md readme.md docs/releasing.md
git diff --cached
git commit -m "docs: prepare v0.1.0 release and document versioning"
git push origin main
git rev-parse HEAD
```

**10.** Confirm both jobs in [CI](../.github/workflows/ci.yml) passed for that
  exact SHA on GitHub. Check the working tree is clean and HEAD still
  matches the approved SHA before creating the annotated tag.

```bash
git tag -a v0.1.0 -m "Release v0.1.0"
git push origin v0.1.0
```

**11.** With the reviewed notes available locally, use the optional GitHub CLI command.

```bash
gh release create v0.1.0 --title "v0.1.0 - Initial Release" --notes-file RELEASE_NOTES.md --verify-tag
```

Alternatively, open GitHub Releases, choose **Draft a new release**,
select the existing pushed tag, enter the title and reviewed notes,
preview the content and choose **Publish release** once approved.

**12.** Verify the tag resolves to the approved commit with `git rev-parse 'v0.1.0^{}'`.
  Check the public release page, date, title, links, badge and generated
  ZIP and tar archives. Compare the extracted artifact digests to the inventory.
