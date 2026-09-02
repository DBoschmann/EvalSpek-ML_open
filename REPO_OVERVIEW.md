# Repository overview

Snapshot: 2026-09-02.

EvalSpek-ML Open is the data-separated public-release base for the maintained
PGAA machine-learning pipeline. Its canonical flow is:

1. load trusted prepared spectrum and paired-spectrum payloads;
2. preprocess and train/evaluate sim-to-real delta correction;
3. screen real versus simulated/improved spectra with spectral-image classifiers;
4. export manifest-backed regression datasets;
5. train baseline, autoencoder, split-latent, or dual-head regressors;
6. preserve configurations, splits, manifests, metrics, and checkpoints.

## Ownership

- `fecl/`: minimal compatibility shim for legacy dill payloads.
- `data_generation/`: preprocessing after the cached-input boundary, correction,
  application, domain-gap evaluation, gating, and canonical export writing.
- `classification/`: GADF/GASF/MTF representations, binary classification,
  Optuna studies, Grad-CAM, and channel diagnostics.
- `regression/`: dataset registry, scenarios, feature preparation, baselines,
  reconstructive models, studies, metrics, tests, and visualization.
- `paper_pipeline/`: cross-stage iteration, artifact finalization, and reporting.
- `docker/`, `configs/`, `examples/`, `models/`, `docs/`: public runtime,
  reproduction, artifact metadata, and release-governance layer.

Responsibilities should remain in these packages. New container-facing helpers
must call the canonical implementation rather than duplicate scientific logic.

## Public boundary

The tracked checkout contains no real spectra, project simulations, improved
simulations, study databases, or scientifically validated project checkpoints.
It includes only deterministic synthetic example spectra and a small technical
reference checkpoint. The raw real-detector-file parser is outside the maintained
boundary; no replacement is supplied.

The exact method mapping is in `docs/METHOD_INVENTORY.md`. Missing release
evidence and approval actions are in `docs/MS9_MS10_CHECKLIST.md`.

## Entrypoints

```bash
python examples/reference_workflow.py --mode infer --device cpu
python data_generation/train_delta.py --help
python classification/train_real_vs_simulated.py --help
python classification/plot_cams.py --help
python regression/optuna/round_robin_studies.py --help
python paper_pipeline/run_paper_pipeline.py --help
```

Docker aliases expose the same paths as `example`, `pipeline`, `test`, or an
explicit command. Missing required inputs must fail rather than trigger a hidden
fallback.

## Verification

The local Python verification bundle is:

```bash
python -m pytest data_generation/tests classification/tests \
  paper_pipeline/tests regression/tests tests -q
python examples/reference_workflow.py --mode infer --device cpu
```

The CI workflow additionally builds and runs the CPU image. CUDA validation
requires a separate GPU-enabled runner.
