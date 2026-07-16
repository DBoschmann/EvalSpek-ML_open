# data_generation

`data_generation` contains the simulated-data improvement stage of the pipeline. It consumes paired real/simulated dill payloads, trains delta models, applies corrections, evaluates domain gap, computes gating decisions, and writes regression-ready exports.

It currently provides:

- paired-data loading from `data/dills/real_sim_pairs.dill`
- paired-dataset release manifests for reproducible correction runs
- residual delta-model training for `x_sim -> delta_(sim,real)` in `log1p(normalized_counts)` space
- classical small-data correction baselines with deterministic feature pipelines
- expanded correction model families
- Optuna studies for the residual-correction models
- automatic training/study visualizations
- domain-gap evaluation for `real vs simulated` and `real vs improved simulated`
- automatic gating decision logic for downstream pretraining choice
- canonical downstream export writing into `data/processed/regression_exports/`
- lightweight staged synthetic generation helpers
- correction/export of simulated `dill` collections into improved simulated `dill` outputs

Internal structure:

- `correction/`
- `pairing/`
- `evaluation/`
- `domain_gap/`
- `gating/`
- `exporters/`
- `synthetic/`
- `configs/`

Implemented correction architectures:

- `residual_mlp`
- `residual_autoencoder`
- `residual_vae`
- `residual_cnn_1d`
- `conditional_diffusion_1d`
- `residual_unet_1d`
- `split_background_peak`
- `pls_delta`
- `svr_pca_delta`
- `krr_pca_delta`
- `gbm_pca_delta`

Conditioning modes:

- `none`
- `metadata`
- `composition`
- `metadata_composition`

Training command:

```bash
python data_generation/train_delta.py \
  --run-name paired_delta_split \
  --model-type split_background_peak \
  --loss-name mse \
  --input-scaling-mode log1p
```

Train one of the new Stage 1 architectures:

```bash
python data_generation/train_delta.py \
  --run-name paired_delta_vae \
  --model-type residual_vae \
  --conditioning-mode metadata_composition
```

The default training budget is now higher:

- `epochs=80`
- `patience=20`
- `test_eval_interval=10`
- `model_type=split_background_peak`
- `loss_name=mse`
- `input_scaling_mode=log1p`
- `smoothness_lambda=1e-4`
- channel window `100..12800` inclusive

Implemented input-scaling variants:

- `log1p`
  version 1, the current baseline
- `log1p_global_robust`
  version 2, `log1p` followed by a training-split robust affine scaling using global `1%` and `99.5%` quantiles

Diffusion residual correction uses two explicit replayable settings:

- `diffusion_beta_schedule`
  defaults to `cosine`, so the forward process reaches a near-noise prior even with compact step counts
- `diffusion_target_scale_mode`
  defaults to `train_rms`, so the denoising target is normalized by the training-split residual RMS and unscaled at prediction time

Implemented correction feature-pipeline variants:

- `fs0_raw_log1p`
- `fs2_sg_derivative`
- `fs3_pca_inputs`

Each run writes:

- `history.json`
- `metrics.json`
- `paired_dataset_manifest.json`
  includes the validation-tuned `alpha_shrinkage`
- `splits.json`
- `validation_predictions.json`
- `validation_channel_errors.json`
- `test_predictions.json`
- `test_channel_errors.json`
- `figures/`
  - `training_history.png`
    train, validation, and periodic test metric progressions
  - `test_channel_mean_absolute_error.png`
  - `test_channel_mean_signed_error.png`
  - `test_improvement_scatter.png`
  - `test_improvement_histogram.png`
  - `test_example_overlays.png`

Train with the infinity norm objective:

```bash
python data_generation/train_delta.py \
  --run-name paired_delta_linf \
  --loss-name linf
```

Quick smoke run:

```bash
python data_generation/train_delta.py --smoke --run-name smoke_delta
```

Run a full Optuna study:

```bash
python data_generation/optuna_study.py \
  --study-name paired_delta_optuna \
  --n-trials 25 \
  --input-scaling-mode log1p
```

If you change the Optuna search space later, use a new `--study-name` instead of reusing the old SQLite study.

Noise-reduction changes now included:

- direct-training defaults use `split_background_peak`
- direct-training defaults use `mse` instead of pure `linf`
- a smoothness regularizer is applied during training
- a validation-tuned scalar `alpha_shrinkage` is learned and reused during `apply_correction.py`

That writes:

- `study.db`
- `study_config.json`
- `trials_summary.json`
- `best_trial.json`
- `trials/trial_XXXX/...`
- `figures/`
  - `objective_history.png`
  - parameter scatter plots for completed trials

Retrain the best trial with checkpoint saving enabled:

```bash
python data_generation/optuna_study.py \
  --study-name paired_delta_optuna \
  --n-trials 25 \
  --retrain-best
```

Apply a trained correction model:

```bash
python data_generation/apply_correction.py \
  --checkpoint data_generation/runs/paired_delta_ae/best_model.pt \
  --simulated-dill data/dills/data_sim_v2.dill
```

That writes corrected outputs under `data_generation/outputs/<run_name>/`.

Generate a domain-gap report from a trained checkpoint:

```bash
python data_generation/evaluate_domain_gap.py \
  --checkpoint data_generation/runs/paired_delta_vae/best_model.pt
```

Compute the gating decision:

```bash
python data_generation/compute_gating_decision.py \
  --correction-metrics data_generation/runs/paired_delta_vae/metrics.json \
  --domain-gap-report data_generation/runs/paired_delta_vae/domain_gap_report.json
```

Write the canonical downstream regression exports:

```bash
python data_generation/export_regression_datasets.py \
  --real-dill data/dills/spectra_list.dill \
  --simulated-dill data/dills/data_sim_paired_real.dill \
  --improved-simulated-dill data_generation/outputs/paired_delta_vae/improved_data_sim_paired_real.dill \
  --pair-dill data/dills/real_sim_pairs.dill
```

That writes:

- `data/processed/regression_exports/real_dataset.pkl`
- `data/processed/regression_exports/simulated_dataset.pkl`
- `data/processed/regression_exports/improved_simulated_dataset.pkl`
- `data/processed/regression_exports/final_dataset_manifest.json`

Known caveat:

- the `selfcontained-regression` conda environment can still fail on some older dill files because of pandas/dill compatibility
- when that happens, the same workflow usually succeeds in the base interpreter
