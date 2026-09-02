# EvalSpek-ML Open

Reproducible, data-separated release base for the PGAA machine-learning methods
developed in the BMFTR project EvalSpek-ML. The repository prepares the HSU
software contribution for milestone MS9 (validated, containerized ML algorithm)
and the continuing MS10 publication of software, approved data, and trained
networks.

The code covers sim-to-real delta correction, GADF/GASF/MTF classification,
Grad-CAM diagnostics, composition regression, reconstructive autoencoders,
split-latent and dual-head models, historical baselines, and end-to-end
orchestration. It starts from prepared PGAA dill payloads; raw detector-file
conversion is not included. See [the method inventory](docs/METHOD_INVENTORY.md)
for exact implementation status.

## Five-minute CPU workflow

Only Docker is required. The example uses public synthetic spectra and the
actual `mlp_ae` implementation. Its bundled checkpoint is technical test data,
not a scientifically validated model.

```bash
git clone https://github.com/DBoschmann/EvalSpek-ML_open.git
cd EvalSpek-ML_open
docker compose build cpu
docker compose run --rm cpu example \
  --mode infer \
  --input /workspace/examples/data/synthetic_spectra.csv \
  --checkpoint /workspace/models/example_autoencoder_v0.1.0.pt \
  --output-dir /workspace/outputs/quickstart
```

On Linux systems whose user/group IDs are not `1000`, export them before the
build so bind-mounted outputs remain writable:

```bash
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
docker compose build cpu
```

Successful inference writes `outputs/quickstart/predictions.csv` and
`summary.json`. The summary records model/checkpoint identity, device, input
shape, target names, output path, and a synthetic-example metric.

To reproduce training and then load the newly written model without replacing
the bundled checkpoint:

```bash
docker compose run --rm cpu example \
  --mode all \
  --config /workspace/configs/examples/autoencoder_cpu.json \
  --input /workspace/examples/data/synthetic_spectra.csv \
  --checkpoint /workspace/outputs/retrained/example_autoencoder.pt \
  --output-dir /workspace/outputs/retrained/inference
```

## Images and GPU execution

The CPU image is pinned to Python 3.11.9 and CPU-only PyTorch 2.1.2. Build it
directly with:

```bash
docker build -f docker/Dockerfile.cpu -t evalspek-ml:cpu .
```

The optional image uses the pinned PyTorch 2.1.2 CUDA 12.1/cuDNN 8 runtime. It
requires an NVIDIA driver, Docker GPU support, and NVIDIA Container Toolkit:

```bash
docker compose --profile gpu build gpu
docker compose --profile gpu run --rm gpu \
  python -c "import torch; print(torch.cuda.is_available())"
docker compose --profile gpu run --rm gpu pipeline --help
```

Training code uses CUDA when requested/available. For reproducibility, preserve
the Docker image digest together with the seed, config, split manifest, data
version, checkpoint checksum, and metrics.

## Runtime layout

```text
classification/       GADF/GASF/MTF classifier and attribution
data_generation/      preprocessing, delta correction, gating, exports
regression/           baselines, AE/VAE, split-latent and dual-head models
paper_pipeline/       complete iterative orchestration
configs/              versioned run configuration
examples/             synthetic public input and reference workflow
models/               model manifest and approved small reference artifacts
data/                 mounted input and dataset-artifact area
outputs/              mounted generated results
docs/                 method, release, data, and limitation records
docker/               CPU/CUDA image definitions and entrypoint
```

Compose mounts `data`, `models`, and `outputs` separately. Full-pipeline CLI
options such as `--real-dill`, `--pair-dill`, `--pipeline-root`,
`--output-root`, and `--studies-root` keep paths outside the source tree when
desired. Required inputs fail explicitly; the code does not substitute data.

## Input formats

The public CSV example requires:

- one `sample_id` column;
- one or more `target::<name>` columns;
- ordered non-negative `channel::<id>` count columns.

The full research workflow consumes trusted dill files under `data/dills/`:

| Default path | Purpose |
| --- | --- |
| `spectra_list.dill` | real spectra collection |
| `real_sim_pairs.dill` | aligned real/simulated correction pairs |
| `data_sim_root.dill` | baseline simulated collection |
| `data_sim_v2.dill` | simulated collection for correction/export |

Legacy payloads may reference `fecl.spectrum.spectrum`; `fecl/` is the minimal
unpickling compatibility shim. Dill/pickle can execute code, so never load an
untrusted payload. Dataset counts are version-dependent and belong in manifests.

## Reproducible algorithm commands

All commands below run in the CPU container. Replace `cpu` with the profiled
`gpu` service and pass `--device cuda` where the entrypoint supports it.

Preprocessing and canonical regression export:

```bash
docker compose run --rm cpu python data_generation/export_regression_datasets.py \
  --real-dill /workspace/data/dills/spectra_list.dill \
  --simulated-dill /workspace/data/dills/data_sim_v2.dill \
  --pair-dill /workspace/data/dills/real_sim_pairs.dill \
  --output-dir /workspace/data/processed/exports
```

Delta prediction with the residual autoencoder (other registered types include
`split_background_peak`, `gated_residual_autoencoder`, CNN, U-Net, VAE, and
diffusion variants):

```bash
docker compose run --rm cpu python data_generation/train_delta.py \
  --pair-dill /workspace/data/dills/real_sim_pairs.dill \
  --model-type residual_autoencoder --seed 42 --epochs 80 \
  --output-root /workspace/outputs/delta
```

GADF/GASF/MTF classification:

```bash
docker compose run --rm cpu python classification/train_real_vs_simulated.py \
  --real-dill /workspace/data/dills/spectra_list.dill \
  --simulated-dill /workspace/data/dills/data_sim_v2.dill \
  --representation-mode gadf_gasf_mtf --seed 42 \
  --output-root /workspace/outputs/classification
```

Grad-CAM and channel diagnostics for that run:

```bash
docker compose run --rm cpu python classification/plot_cams.py \
  --run-dir /workspace/outputs/classification/<run>
docker compose run --rm cpu python classification/plot_channel_importance.py \
  --run-dir /workspace/outputs/classification/<run> --device cpu
```

Autoencoder regression, split-latent AE, and dual-head reconstruction are run
through the same scenario/manifest path:

```bash
# Standard autoencoder regression
docker compose run --rm cpu python regression/optuna/round_robin_studies.py \
  --scenarios real_only --algorithms mlp_ae --n-trials 10 \
  --studies-root /workspace/outputs/regression/mlp_ae --device cpu

# Split latent space
docker compose run --rm cpu python regression/optuna/round_robin_studies.py \
  --scenarios real_only --algorithms dual_head_split_latent --n-trials 10 \
  --studies-root /workspace/outputs/regression/split_latent --device cpu

# Composition plus additive residual reconstruction
docker compose run --rm cpu python regression/optuna/round_robin_studies.py \
  --scenarios real_only --algorithms dual_head_constrained_additive --n-trials 10 \
  --studies-root /workspace/outputs/regression/dual_head --device cpu
```

Historical baseline reproduction remains separate from the productive
correction path:

```bash
docker compose run --rm cpu python regression/optuna/round_robin_studies.py \
  --scenarios real_only \
  --algorithms ridge random_forest svm xgboost mlp_regressor cnn_regressor \
  --n-trials 10 --studies-root /workspace/outputs/regression/baselines --device cpu
```

Complete iterative workflow:

```bash
docker compose run --rm cpu pipeline \
  --pipeline-name release_reproduction \
  --real-dill /workspace/data/dills/spectra_list.dill \
  --pair-dill /workspace/data/dills/real_sim_pairs.dill \
  --simulated-root-dill /workspace/data/dills/data_sim_root.dill \
  --simulated-v2-dill /workspace/data/dills/data_sim_v2.dill \
  --pipeline-root /workspace/outputs/pipeline \
  --seed 42 --max-iterations 5
```

Use each command's `--help` output as the authoritative hyperparameter surface.
Config, metrics, manifests, splits, and checkpoints written by training runs
must remain together.

## Data, models, outputs, and status

No real spectra, project simulations, improved simulations, private data, or
scientifically validated checkpoints are currently committed. The included
synthetic assets demonstrate mechanics only. Future large datasets and weights
must be published through GitHub Releases, Git LFS, or a DOI-bearing repository
and registered with immutable checksums; see
[the artifact policy](docs/DATA_AND_ARTIFACTS.md).

Experimental/research status currently applies to unvalidated model variants,
including dual-head v2 variants and diffusion correction. Known scientific and
technical limits are listed in [LIMITATIONS.md](docs/LIMITATIONS.md).

## Testing and CI

```bash
docker compose run --rm cpu test \
  data_generation/tests classification/tests paper_pipeline/tests \
  regression/tests tests -q
```

GitHub Actions builds the CPU container, starts the application, reads the
example spectra, runs preprocessing, loads the bundled model, performs
inference, validates outputs, and executes the Python tests. CUDA validation is
kept separate because hosted CPU runners cannot establish GPU correctness.
The latest local build evidence is recorded in
[VERIFICATION.md](docs/VERIFICATION.md).

## Versioning and publication gates

Stable public states use immutable semantic-version tags and GitHub Releases.
Models and data must identify the producing code tag, config, input-data
version, checksum, license/access status, and validation status. New work is
added under a new version; released artifacts are never overwritten.

The exact remaining MS9/MS10 items are tracked in
[MS9_MS10_CHECKLIST.md](docs/MS9_MS10_CHECKLIST.md), and release changes in
[CHANGELOG.md](CHANGELOG.md).

## License and citation

No open-source license has yet been approved. [LICENSE](LICENSE) therefore
grants no reuse rights; selecting an owner-approved license is an explicit
release blocker. Preliminary citation metadata are in [CITATION.cff](CITATION.cff)
and must be completed with the approved contributor list, funding identifier,
paper DOI, and first stable release metadata.
