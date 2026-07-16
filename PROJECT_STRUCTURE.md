# Project Structure

This file is the current repository overview for the active checkout.

It is intentionally curated rather than exhaustive so the structure stays readable in source control. Important ignored local data and artifact folders are shown in collapsed form because they are part of the expected working layout.

## Repository Tree

```text
.
├── README.md
├── PROJECT_STATUS.md
├── PROJECT_STRUCTURE.md
├── codex_implementation_plan_combined.md
├── *.pdf                              # reference papers and workflow notes at the repository root
├── data/
│   ├── raw/                           # ignored local raw spectra
│   ├── reference/                     # local reference spreadsheets and notes
│   ├── single_spectra/                # ignored local sample spectra
│   ├── dills/                         # ignored cached dill payloads
│   ├── checkpoints/                   # ignored model checkpoints
│   ├── graphs/                        # ignored generated figures
│   ├── processed/                     # ignored exported datasets and manifests
│   ├── paper_pipeline_runs/           # ignored orchestration outputs
│   └── reports/                       # ignored generated reports
├── fecl/
│   ├── __init__.py
│   └── spectrum.py
├── data_generation/
│   ├── README.md
│   ├── __init__.py
│   ├── apply_correction.py
│   ├── compute_gating_decision.py
│   ├── data.py
│   ├── evaluate_domain_gap.py
│   ├── export_regression_datasets.py
│   ├── models.py
│   ├── optuna_study.py
│   ├── retrain_trial_and_classify.py
│   ├── train_delta.py
│   ├── training.py
│   ├── visualization.py
│   ├── configs/
│   │   └── defaults.py
│   ├── correction/
│   │   └── architectures.py
│   ├── domain_gap/
│   │   └── evaluate.py
│   ├── evaluation/
│   │   └── paired.py
│   ├── exporters/
│   │   └── regression_exports.py
│   ├── gating/
│   │   └── decision.py
│   ├── pairing/
│   │   └── datasets.py
│   ├── synthetic/
│   │   └── stages.py
│   ├── outputs/                       # ignored corrected-dill outputs
│   ├── runs/                          # ignored local training runs
│   └── studies/                       # ignored local Optuna studies
├── classification/
│   ├── README.md
│   ├── __init__.py
│   ├── data.py
│   ├── gadf.py
│   ├── metrics.py
│   ├── models.py
│   ├── optuna_study.py
│   ├── plot_cams.py
│   ├── plot_channel_importance.py
│   ├── train_real_vs_simulated.py
│   ├── training.py
│   ├── runs/                          # ignored classifier runs
│   └── studies/                       # ignored local classifier studies
├── regression/
│   ├── README.md
│   ├── __init__.py
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── data/
│   │   ├── datamodules.py
│   │   ├── dataset_registry.py
│   │   ├── dataset_specs.py
│   │   ├── exporters.py
│   │   ├── loaders.py
│   │   ├── manifests.py
│   │   ├── paired.py
│   │   ├── scenarios.py
│   │   └── splits.py
│   ├── data_pipeline/
│   │   ├── adapters.py
│   │   ├── pairing.py
│   │   ├── split_utils.py
│   │   └── exports/
│   │       ├── records.py
│   │       └── writer.py
│   ├── docs/
│   │   ├── DATASETS.md
│   │   ├── METRICS.md
│   │   ├── RAW_DATA_TO_DATALOADER.md
│   │   ├── REGRESSION_START.md
│   │   ├── raw_data_to_dataloader.md
│   │   ├── references.bib
│   │   └── solution_and_results_draft.tex
│   ├── docs_sources/
│   │   ├── How_to_write_a_scientific_publication [1].txt
│   │   ├── Paper_PGAA_2025_2026 (3).txt
│   │   ├── main.tex
│   │   └── references.bib
│   ├── domain/
│   │   ├── classifiers.py
│   │   ├── metrics.py
│   │   └── residual_models.py
│   ├── evaluation/
│   │   └── metrics.py
│   ├── features/
│   │   ├── counts.py
│   │   ├── fusion.py
│   │   ├── peaklist.py
│   │   └── regions.py
│   ├── models/
│   │   ├── classical.py
│   │   ├── neural.py
│   │   └── reconstructive.py
│   ├── optuna/
│   │   └── round_robin_studies.py
│   ├── tests/
│   │   ├── test_exporters.py
│   │   ├── test_pairing.py
│   │   ├── test_peak_regions.py
│   │   ├── test_reconstructive_models.py
│   │   ├── test_round_robin_studies.py
│   │   └── test_scenarios.py
│   ├── training/
│   │   └── smoke_tests.py
│   ├── utils/
│   │   ├── config.py
│   │   ├── io.py
│   │   ├── logging.py
│   │   ├── paths.py
│   │   └── seed.py
│   └── visualization/
│       ├── compositions.py
│       ├── embeddings.py
│       ├── pairs.py
│       ├── reconstruction_plots.py
│       ├── spectra.py
│       └── studies.py
└── paper_pipeline/
    ├── __init__.py
    ├── run_paper_pipeline.py
    └── visualize_pipeline_run.py
```

## How To Refresh This Overview

Use these local commands before updating the tree above:

```bash
find . -maxdepth 2 -type d ! -path './.git*' ! -path '*/__pycache__' | sort
rg --files
```
