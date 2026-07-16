# Raw Data to DataLoader

This checkout no longer maintains the full raw-file-to-dill builder. The tracked code starts at cached dill payloads and uses them as the boundary between raw data handling and the downstream pipeline.

## What Exists In This Repository

### Raw inputs

- Raw files can still be stored locally under `data/raw/`.
- This repository does not contain the maintained scripts that convert those raw files into dill payloads.

### Cached dill boundary

- Cached dill artifacts are expected under `data/dills/`.
- Legacy dill payloads can still be unpickled because `fecl/spectrum.py` provides the minimal compatibility class name that old payloads reference.

Important dill inputs for the maintained pipeline:

- `data/dills/spectra_list.dill`
- `data/dills/data_sim_root.dill`
- `data/dills/data_sim_v2.dill`
- `data/dills/data_sim_paired_real.dill`
- `data/dills/real_sim_pairs.dill`

## Downstream Stages After The Dill Boundary

### 1. Convert dill payloads into canonical records

Core modules:

- `data_generation/data.py`
- `regression/data_pipeline/adapters.py`
- `regression/data/exporters.py`

Outputs:

- export bundles under `data/processed/exports/`
- correction-oriented exports under `data/processed/regression_exports/`

### 2. Train and apply delta correction models

Core entrypoints:

- `python data_generation/train_delta.py`
- `python data_generation/optuna_study.py`
- `python data_generation/apply_correction.py`

Outputs:

- improved simulated dill payloads under `data_generation/outputs/<run>/`
- metrics, figures, and summaries under `data_generation/runs/<run>/`

### 3. Evaluate improvement quality

Core entrypoints:

- `python data_generation/evaluate_domain_gap.py`
- `python data_generation/compute_gating_decision.py`

Outputs:

- domain-gap reports
- gating decisions for downstream use

### 4. Export regression-ready datasets

Core entrypoint:

- `python data_generation/export_regression_datasets.py`

Outputs:

- `data/processed/regression_exports/real_dataset.pkl`
- `data/processed/regression_exports/simulated_dataset.pkl`
- `data/processed/regression_exports/improved_simulated_dataset.pkl`
- `data/processed/regression_exports/final_dataset_manifest.json`

### 5. Run classification

Core entrypoints:

- `python classification/train_real_vs_simulated.py`
- `python classification/optuna_study.py`

### 6. Run regression

Core entrypoint:

- `python regression/optuna/round_robin_studies.py`

### 7. Summarize the full pipeline

Core entrypoints:

- `python paper_pipeline/run_paper_pipeline.py`
- `python paper_pipeline/visualize_pipeline_run.py`

## Target Convention

Unless explicitly reconfigured, downstream targets remain ordered as `[Cl, Fe]`.
