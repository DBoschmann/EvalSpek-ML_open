# Repository Overview

Snapshot date: `2026-04-09`

This document is the consolidated repo guide for the current checkout. It replaces the need to read the scattered structure/status/planning Markdown files first.

## What This Repository Is

This repo contains the maintained PGAA pipeline surface after raw spectra have already been converted into cached dill payloads.

The active flow is:

1. Read cached spectra and paired real/simulated dill payloads from `data/`.
2. Train or evaluate sim-to-real correction models in `data_generation/`.
3. Optionally classify `real` vs `simulated` or `real` vs `improved_simulated` in `classification/`.
4. Export or consume downstream regression bundles in `regression/`.
5. Orchestrate iterative correction/classification/regression runs in `paper_pipeline/`.

The raw-file-to-dill builder is not maintained in this checkout.

## Current Workspace State

The current `data/` snapshot is input-heavy, not artifact-heavy.

Present now:

- `data/dills/`
- `data/raw/`
- `data/reference/`
- `data/single_spectra/`

Not present now:

- `data/processed/`
- `data/checkpoints/`
- `data/reports/`
- `data/paper_pipeline_runs/`

That matters because several older docs describe those directories as part of the usual runtime layout. The code still expects or can recreate them, but they are not part of the current workspace snapshot.

## Top-Level Structure

```text
.
├── data/                    local raw inputs, dill caches, reference material
├── fecl/                    dill unpickling compatibility shim
├── data_generation/         sim-to-real correction, evaluation, export writing
├── classification/          real-vs-simulated image classification
├── regression/              downstream bundles, scenarios, models, studies
├── paper_pipeline/          end-to-end orchestration and summary tooling
└── root markdowns           status notes, research notes, backlog, summaries
```

## Package Roles

### `fecl/`

Minimal compatibility layer for legacy payloads that still reference `fecl.spectrum.spectrum` during dill unpickling.

Key file:

- `fecl/spectrum.py`

### `data_generation/`

This is the most active upstream package. It handles paired sim-to-real correction and the handoff toward downstream tasks.

Main responsibilities:

- paired dill loading and pair validation
- input scaling and conditioning
- neural correction models
- classical correction baselines
- deterministic feature pipelines
- correction training and Optuna studies
- correction application to simulated dill collections
- domain-gap evaluation
- gating decisions
- regression-export writing
- study-family evaluation and classifier screening

Important modules:

- `data_generation/data.py`
- `data_generation/features.py`
- `data_generation/classical.py`
- `data_generation/manifests.py`
- `data_generation/training.py`
- `data_generation/models.py`
- `data_generation/correction/architectures.py`
- `data_generation/evaluation/paired.py`
- `data_generation/domain_gap/evaluate.py`
- `data_generation/exporters/regression_exports.py`

Key entrypoints:

- `python data_generation/train_delta.py`
- `python data_generation/optuna_study.py`
- `python data_generation/apply_correction.py`
- `python data_generation/evaluate_domain_gap.py`
- `python data_generation/compute_gating_decision.py`
- `python data_generation/export_regression_datasets.py`
- `python data_generation/evaluate_study_domain_gap.py`
- `python data_generation/classify_study_families.py`
- `python data_generation/retrain_trial_and_classify.py`

Current model surface:

- Neural: `residual_mlp`, `residual_autoencoder`, `residual_vae`, `residual_cnn_1d`, `residual_unet_1d`, `split_background_peak`, `gated_residual_autoencoder`
- Classical: `pls_delta`, `svr_pca_delta`, `krr_pca_delta`, `gbm_pca_delta`

### `classification/`

Image-based binary classification from dill-backed spectra.

Main responsibilities:

- convert spectra to `GADF/GASF/MTF` image triplets
- train a real-vs-simulated or real-vs-improved-simulated classifier
- run Optuna studies
- produce Grad-CAM and channel-importance plots

Important modules:

- `classification/data.py`
- `classification/gadf.py`
- `classification/models.py`
- `classification/training.py`
- `classification/metrics.py`

Key entrypoints:

- `python classification/train_real_vs_simulated.py`
- `python classification/optuna_study.py`
- `python classification/plot_cams.py`
- `python classification/plot_channel_importance.py`

### `regression/`

Downstream bundle and benchmark package.

Main responsibilities:

- define canonical export bundles and dataset registry entries
- manage regression scenarios
- prepare feature blocks and peak-region masks
- train classical, neural, and reconstructive regressors
- run round-robin Optuna studies
- provide tests and visualization helpers

Important modules:

- `regression/data/`
- `regression/data_pipeline/`
- `regression/features/`
- `regression/models/`
- `regression/optuna/round_robin_studies.py`
- `regression/tests/`

Key entrypoints:

- `python regression/optuna/round_robin_studies.py`
- `python regression/training/smoke_tests.py`

### `paper_pipeline/`

Cross-stage orchestration and summary tooling.

Main responsibilities:

- iterate over correction candidates
- retrain top candidates
- apply correction to simulated dill payloads
- run classification-based screening
- export final regression datasets
- launch regression studies
- visualize pipeline runs
- summarize the latest available Optuna-heavy workspace

Key entrypoints:

- `python paper_pipeline/run_paper_pipeline.py`
- `python paper_pipeline/visualize_pipeline_run.py`
- `python paper_pipeline/analyze_latest_optuna_run.py`

## Data Boundary

The maintained boundary is cached dill input, not raw parsing.

Important dill inputs referenced across the repo:

- `data/dills/spectra_list.dill`
- `data/dills/real_sim_pairs.dill`
- `data/dills/data_sim_root.dill`
- `data/dills/data_sim_v2.dill`
- `data/dills/data_sim_paired_real.dill`

## Expected Runtime Artifacts

Even though they are mostly absent in the current snapshot, the codebase expects to create or reuse these artifact areas during normal work:

- `data_generation/runs/`
- `data_generation/studies/`
- `data_generation/outputs/`
- `classification/runs/`
- `classification/studies/`
- `data/processed/`
- `data/checkpoints/`
- `data/reports/`
- `data/paper_pipeline_runs/`

In the current checkout, package-local `runs/`, `studies/`, and `outputs/` under `data_generation/` and `classification/` are still present, but the broader `data/processed` and regression-output areas are not.

## Main End-to-End Flow

1. Load paired real/simulated spectra from `data/dills/real_sim_pairs.dill`.
2. Train correction models in `data_generation/`.
3. Pick or retrain a promising checkpoint.
4. Apply the checkpoint to simulated dill collections.
5. Evaluate domain gap and optionally use classification as a screening signal.
6. Export downstream bundles for regression.
7. Run regression scenario studies when downstream bundles and checkpoints exist.

## Current Caveats

- Several older docs still mention `data/processed`, `data/checkpoints`, and `data/reports` as if they are present in this workspace snapshot.
- Some docs still describe ignored artifacts as absent from source control, but package-local run/study folders are present locally here.
- The active Python environment still lacks `pytest`, so regression tests cannot currently be rerun with `python -m pytest`.
- Some older dill payloads still depend on pandas/dill compatibility shims.
- The docs mention dataset counts such as `320`, `313`, and `312`; the exact release count needs to be treated as dataset-version dependent unless re-frozen from the current dill inputs.

## Primary Entrypoints

```bash
python data_generation/train_delta.py
python data_generation/optuna_study.py
python data_generation/apply_correction.py
python data_generation/evaluate_domain_gap.py
python classification/train_real_vs_simulated.py
python classification/optuna_study.py
python regression/optuna/round_robin_studies.py
python paper_pipeline/run_paper_pipeline.py
```

## Source Material Consolidated Here

This overview condenses the repo-facing content from:

- `README.md`
- `PROJECT_STATUS.md`
- `PROJECT_STRUCTURE.md`
- `codex_implementation_plan_combined.md`
- `data_generation/README.md`
- `classification/README.md`
- `regression/README.md`
- `regression/docs/RAW_DATA_TO_DATALOADER.md`
- `regression/docs/raw_data_to_dataloader.md`
- `regression/docs/DATASETS.md`
- `regression/docs/METRICS.md`
- `regression/docs/REGRESSION_START.md`
