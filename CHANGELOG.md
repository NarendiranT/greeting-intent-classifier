# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/). See the [release guide](docs/releasing.md).

## [Unreleased]

## [0.1.2]

### Fixed

- Align the application version and UV lockfile with the intended release tag.
  The published v0.1.1 tag points to a commit that still declares 0.1.0.

## [0.1.1]

### Added

- Validate stable release commits and both container architectures before
  explicitly approved GHCR publication. Keep uploads disabled by default.

### Fixed

- Include the source-code MIT notice at `/app/LICENSE` in the runtime image.

## [0.1.0]

Initial experimental release candidate. Publication and human review are pending.

### Added

- Validate labels, duplicates and split overlap before fitting a leakage-safe
  scikit-learn pipeline. Document dataset provenance and release restrictions.
- Reuse single and batch inference from Python, the CLI and Streamlit.
  Recommend routes using class probability and vocabulary coverage.
- Evaluate classification and routing on a frozen challenge set and benchmark local inference.
- Run pytest and Ruff in GitHub Actions alongside Docker and Compose smoke checks.
- Document the architecture with diagrams, setup guides and the MIT source-code license.

### Changed

- Replaced the training data and fitted model with revision v2. On the same
  100 cases, accuracy rose from 56% to 91% and false positives fell from 41 to 5.

### Security

- Keep input text and model paths out of operational logs, separate CLI errors
  from results and document the risks of loading untrusted Joblib files.
