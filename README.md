# EvalSpek-ML Open

Data-free, standalone copy of the maintained EvalSpek PGAA machine-learning pipeline. This folder contains the correction, classification, regression, and orchestration code, but **no spectra, trained weights, study databases, or experiment results**.

The code starts from prepared Python `dill` files. Converting raw detector files into those inputs is outside the scope of this repository.

## Pipeline flow

```mermaid
flowchart TD
    A[External PGAA spectra] --> B[Prepare the required dill inputs]
    B --> C[Place inputs in data/dills]
    C --> D[Sim-to-real correction search]
    D --> E[Retrain and apply selected correction]
    E --> F[Domain-gap evaluation]
    F --> G[Real vs simulated classifier screen]
    G -->|threshold not reached| D
    G -->|candidate selected| H[Export canonical regression datasets]
    H --> I[Downstream regression studies]
    I --> J[Manifests, metrics, plots, and model artifacts]
```

`paper_pipeline/run_paper_pipeline.py` orchestrates the full workflow. Every stage can also be run separately.

## Folder layout

```text
EvalSpek-ML_open/
├── classification/       real-vs-simulated classifier and diagnostics
├── data_generation/      correction training, application, evaluation, gating
├── fecl/                 compatibility code for legacy dill payloads
├── paper_pipeline/       full workflow orchestration and reporting
├── regression/           datasets, scenarios, models, studies, and metrics
├── data/                 local inputs and generated pipeline artifacts; ignored
├── requirements.txt      Python dependencies
└── README.md             setup and operating guide
```

The `data/` directory is intentionally absent from Git. Create it locally when preparing a run. Package-local run and study directories are ignored for the same reason.

## Requirements

- Linux or another Python/PyTorch-compatible operating system
- Python 3.11
- sufficient RAM and disk space for the selected study sizes
- prepared input dills matching the contract below
- optional CUDA-capable GPU for faster neural training

The complete search space can run on CPU, but it may take substantially longer.

## Installation

Clone the repository into its own folder:

```bash
git clone https://github.com/DBoschmann/EvalSpek-ML_open.git
cd EvalSpek-ML_open
```

Create an isolated Python environment and install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the installation without data:

```bash
python paper_pipeline/run_paper_pipeline.py --help
python -m pytest data_generation/tests classification/tests paper_pipeline/tests regression/tests -q
```

## Data contract

Create `data/dills/` and place the input files there:

```bash
mkdir -p data/dills
```

The default full workflow expects:

| Path | Purpose |
| --- | --- |
| `data/dills/spectra_list.dill` | real spectra collection |
| `data/dills/real_sim_pairs.dill` | aligned real/simulated pairs for correction |
| `data/dills/data_sim_root.dill` | baseline simulated spectra |
| `data/dills/data_sim_v2.dill` | simulated collection to correct and export |

Some standalone commands also use `data/dills/data_sim_paired_real.dill`. Exact sample counts are dataset-version dependent and are recorded in generated manifests; do not hard-code them.

Legacy payloads may reference `fecl.spectrum.spectrum`. The included `fecl/` package provides the compatibility shim needed to load those objects. Only load trusted pickle/dill files, because they can execute code during deserialization.

## First run

Start with a small correction smoke run after adding the required paired data:

```bash
python data_generation/train_delta.py --smoke --run-name local_smoke
```

Then run the iterative full pipeline:

```bash
python paper_pipeline/run_paper_pipeline.py \
  --pipeline-name first_full_run \
  --delta-trials-per-algorithm 5 \
  --classification-trials 10 \
  --regression-trials 25 \
  --max-iterations 5
```

The workflow checks resources and required inputs before doing expensive work. Missing required files cause an explicit error. Use the help command to inspect all controls:

```bash
python paper_pipeline/run_paper_pipeline.py --help
```

Important controls include the classifier decision split, stopping threshold, study reset/resume behavior, artifact retention, random seed, and the option to skip regression.

## Running individual stages

Correction training and tuning:

```bash
python data_generation/train_delta.py --help
python data_generation/optuna_study.py --help
```

Correction application and evaluation:

```bash
python data_generation/apply_correction.py --help
python data_generation/evaluate_domain_gap.py --help
python data_generation/compute_gating_decision.py --help
python data_generation/export_regression_datasets.py --help
```

Classification:

```bash
python classification/train_real_vs_simulated.py --help
python classification/optuna_study.py --help
python classification/plot_cams.py --help
python classification/plot_channel_importance.py --help
```

Regression:

```bash
python regression/optuna/round_robin_studies.py --help
python regression/training/smoke_tests.py --help
```

Run inspection and reporting:

```bash
python paper_pipeline/visualize_pipeline_run.py --help
python paper_pipeline/analyze_latest_optuna_run.py --help
```

Package-level READMEs explain their commands and output structures in more detail.

## Outputs and reproducibility

The tools create output folders as needed, primarily under:

- `data/full_pipeline_runs/`
- `data/processed/`
- `data_generation/runs/`, `data_generation/studies/`, and `data_generation/outputs/`
- `classification/runs/` and `classification/studies/`

These paths are ignored by Git. For a reproducible experiment, preserve the run manifest, configurations, data/split manifests, metrics, checkpoints, plots, and Optuna study database together.

When changing an Optuna search space or its meaning, use a new study name instead of reusing an existing database.

## GPU use

The code uses CUDA automatically when the installed PyTorch build and system drivers expose a compatible GPU. Check the active environment with:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If this prints `False`, the workflow runs on CPU. Install the PyTorch build appropriate for the machine's CUDA version if GPU execution is required.

## License

No open-source license has been granted in this repository yet. The source is publicly visible, but reuse, modification, and redistribution require permission from the copyright holder until a license file is added.
