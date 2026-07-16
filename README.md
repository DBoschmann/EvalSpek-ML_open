# EvalSpek-ML Open

Container-ready implementation of the EvalSpek PGAA machine-learning pipeline. The repository contains the complete maintained processing code, but **no spectra, trained weights, study databases, or experiment results**.

The maintained input boundary is a set of already prepared Python `dill` files. Raw detector-file parsing is not part of this repository. See [Data contract](#data-contract) before starting a run.

## Pipeline flow

```mermaid
flowchart TD
    A[External PGAA spectra] --> B[Prepare required dill inputs outside this repository]
    B --> C[Mount ./data into the container]
    C --> D[Sim-to-real correction search]
    D --> E[Retrain and apply selected correction]
    E --> F[Domain-gap evaluation]
    F --> G[Real vs simulated classifier screen]
    G -->|threshold not reached| D
    G -->|candidate selected| H[Export canonical regression datasets]
    H --> I[Downstream regression studies]
    I --> J[Manifests, metrics, plots, and model artifacts]
```

The orchestration layer is `paper_pipeline/run_paper_pipeline.py`. Individual stages remain available as standalone commands for correction, classification, regression, visualization, and analysis.

## Requirements

- Docker Engine 24+ with the Compose plugin, or another OCI-compatible builder/runtime
- approximately 20 GB free disk space for the image and initial experiments
- prepared input dills matching the contract below
- optional NVIDIA Container Toolkit when running a CUDA-capable image/runtime

The default image is portable and works on CPU. Training the complete search space on CPU can be slow.

## Quick start

1. Clone the repository and create the local mount points:

   ```bash
   git clone https://github.com/DBoschmann/EvalSpek-ML_open.git
   cd EvalSpek-ML_open
   mkdir -p data/dills artifacts/{data_generation,classification,regression}
   ```

2. Place the required input files in `data/dills/` (see [Data contract](#data-contract)). They remain on the host and are not copied into the image.

3. Build the image and verify the command surface:

   ```bash
   docker compose build
   docker compose run --rm evalspek --help
   ```

4. Start a small correction smoke run:

   ```bash
   docker compose run --rm evalspek \
     python data_generation/train_delta.py --smoke --run-name container_smoke
   ```

5. Run the iterative full pipeline:

   ```bash
   docker compose run --rm evalspek \
     python paper_pipeline/run_paper_pipeline.py \
       --pipeline-name first_container_run \
       --delta-trials-per-algorithm 5 \
       --classification-trials 10 \
       --regression-trials 25 \
       --max-iterations 5
   ```

The full pipeline performs a resource preflight and fails explicitly when required inputs or resources are unavailable. Use `python paper_pipeline/run_paper_pipeline.py --help` to inspect all policies, including classification split selection, thresholds, study reset, and regression skipping.

## Data contract

The default end-to-end run expects these host files, mounted at the same paths inside the container:

| Path | Purpose |
| --- | --- |
| `data/dills/spectra_list.dill` | real spectra collection |
| `data/dills/real_sim_pairs.dill` | aligned real/simulated pairs used for correction |
| `data/dills/data_sim_root.dill` | baseline simulated spectra |
| `data/dills/data_sim_v2.dill` | simulated collection to correct/export |

Some standalone commands use `data/dills/data_sim_paired_real.dill`. Exact sample counts are dataset-version dependent and are recorded in generated manifests; do not hard-code them.

Legacy payloads may reference `fecl.spectrum.spectrum`. The included `fecl/` package is the compatibility shim needed to unpickle those objects. Inputs must still be trusted: Python pickle/dill files can execute code while loading.

The repository intentionally ignores `data/`, model checkpoints, SQLite studies, JSON results, and package-local output folders. The Compose configuration mounts local directories so outputs persist without entering the image or Git history.

## Useful commands

```bash
# Correction model training and tuning
docker compose run --rm evalspek python data_generation/train_delta.py --help
docker compose run --rm evalspek python data_generation/optuna_study.py --help

# Apply/evaluate a selected correction
docker compose run --rm evalspek python data_generation/apply_correction.py --help
docker compose run --rm evalspek python data_generation/evaluate_domain_gap.py --help

# Classifier training and tuning
docker compose run --rm evalspek python classification/train_real_vs_simulated.py --help
docker compose run --rm evalspek python classification/optuna_study.py --help

# Regression studies and smoke tests
docker compose run --rm evalspek python regression/optuna/round_robin_studies.py --help
docker compose run --rm evalspek python regression/training/smoke_tests.py --help

# Inspect an orchestration run
docker compose run --rm evalspek python paper_pipeline/visualize_pipeline_run.py --help
docker compose run --rm evalspek python paper_pipeline/analyze_latest_optuna_run.py --help
```

For an interactive shell:

```bash
docker compose run --rm evalspek bash
```

Any command after the service name is executed from `/workspace` inside the container. Set `HOST_UID` and `HOST_GID` before `docker compose build` if generated files must match a non-default host user.

## GPU use

The code automatically uses CUDA when PyTorch can see a compatible GPU. GPU access depends on the host driver, NVIDIA Container Toolkit, and the installed PyTorch wheel. Uncomment the documented GPU reservation in `compose.yaml`, then verify:

```bash
docker compose run --rm evalspek python -c "import torch; print(torch.cuda.is_available())"
```

If this prints `False`, the pipeline still runs on CPU. For a specific CUDA/PyTorch combination, override `BASE_IMAGE` with a compatible PyTorch runtime image and rebuild.

## Repository map

- `data_generation/`: correction models, tuning, application, domain-gap evaluation, gating, and export
- `classification/`: GADF/GASF/MTF construction and real-vs-simulated classifiers
- `regression/`: datasets, scenarios, models, Optuna studies, metrics, and visualizations
- `paper_pipeline/`: end-to-end orchestration, migration, reporting, and run visualization
- `fecl/`: legacy dill compatibility only

Package-level READMEs provide details for each stage. Generated artifacts should be treated as reproducibility evidence: preserve run manifests, split definitions, configurations, metrics, and study databases together.

## Development and verification

```bash
docker build -t evalspek-ml:local .
docker run --rm evalspek-ml:local python -m pytest \
  data_generation/tests classification/tests paper_pipeline/tests regression/tests -q
```

The test suite does not require the private datasets unless a test explicitly exercises an external input path.

## License

No open-source license has been granted in this repository yet. The source is publicly visible, but reuse, modification, and redistribution require permission from the copyright holder until a license file is added.
