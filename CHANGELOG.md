# Changelog

All notable public changes are recorded here. Versions follow Semantic
Versioning once the first approved release is tagged.

## Unreleased

### Added

- Reproducible CPU and optional CUDA container definitions.
- Docker Compose services with separate data, model, and output mounts.
- Synthetic-only reference spectra and a versioned technical reference model.
- End-to-end reference inference with a machine-readable output contract.
- Method inventory, artifact policy, limitations, and MS9/MS10 release checklist.
- CPU container build and smoke-test workflow for GitHub Actions.

### Changed

- Regression feature standardization now uses a shared, tested helper.

## 0.1.0-dev

- Data-free extraction of the maintained correction, classification,
  regression, and orchestration code from the internal development checkout.
