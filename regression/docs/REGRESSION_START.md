# Regression Start

This note defines the maintained regression entrypoint after the cleanup pass.

## Datasets

The regression work should focus on these exported downstream bundles:

- `real_main`
  Main real dataset for finetuning, validation, and test.
- `simulated_v2`
  Original simulated dataset for pretraining experiments.
- `improved_simulated_v2`
  Corrected simulated dataset produced by `data_generation` for improved-simulation pretraining experiments.
- `improved_simulated_residual_vae_v2`
  Residual-VAE corrected simulated dataset selected from the latest data-generation classifier screen.

Other available exports remain useful for diagnostics or side studies:

- `simulated_paired_real`
- `simulated_all`
- staged synthetic exports when present

## Algorithm Groups

### Only Regression

- `ridge`
- `random_forest`
- `svm`
- `xgboost`
- `mlp_regressor`
- `cnn_regressor`
- `transformer_regressor`

These models output composition only.

Recommended default evaluation:

- main metric: composition `MSE`
- secondary metrics: composition `MAE` and per-element `MSE`

### Regression + Reconstruction

- `mlp_ae`
- `cnn_ae`
- `transformer_ae`
- `mlp_vae`
- `cnn_vae`
- `transformer_vae`
- `dual_head_split_latent`

These models output composition and a spectral reconstruction objective.

Recommended default evaluation:

- main metric: composition `MSE`
- reconstruction as a required secondary analysis
- reconstruction metrics to compare:
  - global `MSE` on `log1p(counts)`
  - peak-weighted `MSE`
  - background-region `MSE`

All three current datasets now include a dense per-spectrum `peak_regions` probability mask. That mask should be used to emphasize reconstruction in likely peak regions, including for simulated spectra that do not have a native peak list.

## Initial Scenarios

### 1. `real_only`

- training data: `real_main`
- validation data: held-out split from `real_main`
- test data: held-out split from `real_main`
- pretraining: none

### 2. `simulated_pretrain_real_finetune`

- pretraining data: `simulated_v2`
- finetuning data: training split from `real_main`
- validation data: held-out split from `real_main`
- test data: held-out split from `real_main`

### 3. `improved_simulated_pretrain_real_finetune`

- pretraining data: `improved_simulated_residual_vae_v2`
- finetuning data: training split from `real_main`
- validation data: held-out split from `real_main`
- test data: held-out split from `real_main`

### 4. `improved_simulated_mixed_real_train`

- no separate pretraining stage
- training data: training split from `real_main` plus all of `improved_simulated_residual_vae_v2`
- validation data: held-out split from `real_main`
- test data: held-out split from `real_main`

## Current Implementation Boundary

The scenario definitions and dataset registration are implemented in:

- `regression/data/scenarios.py`
- `regression/data/exporters.py`
- `regression/features/regions.py`

The first-pass regression study runner is now implemented in:

- `regression/optuna/round_robin_studies.py`
- `regression/models/classical.py`
- `regression/models/neural.py`
- `regression/models/reconstructive.py`
- `regression/evaluation/metrics.py`

Current study design:

- one study per `scenario x regression_type x algorithm x metric`
- smoke run first by default
- round-robin execution across studies
- the difference in trial counts across active studies stays at most `1`
- per-trial wall-clock budget defaults to `30` minutes
- pretraining defaults to `50` epochs when the scenario includes a pretraining dataset
- finetuning uses early stopping after `50` epochs without validation improvement
- pretraining epochs do not consume finetuning patience
- best checkpoint is copied to the study root as `best_model.pt` or `best_model.pkl`

Current metric assignment:

- `regression_only`
  - study metric: `composition_mse`
- `regression_plus_reconstruction`
  - one study each for:
    - `recon_global_mse`
    - `recon_peak_weighted_mse`
    - `recon_background_mse`
    - `recon_huber`

Example smoke command:

```bash
conda activate selfcontained-regression
python regression/optuna/round_robin_studies.py \
  --studies-root data/checkpoints/regression_v2/studies_smoke \
  --scenarios real_only \
  --smoke-only \
  --n-trials 1
```

Example full run:

```bash
conda activate selfcontained-regression
python regression/optuna/round_robin_studies.py \
  --studies-root data/checkpoints/regression_v2/studies_full \
  --n-trials 25
```

Artifact layout:

```text
data/checkpoints/regression_v2/studies_full/
  <scenario>/
    <regression_type>/
      <algorithm>/
        <metric>/
          study.db
          study_config.json
          trials_summary.json
          best_trial.json
          best_model.pt|pkl
          trials/
```

This is the current executable benchmark starting point. It is not yet the final paper-grade benchmark stack, but it is no longer only a plan.
