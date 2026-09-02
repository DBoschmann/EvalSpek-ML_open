# Implemented method inventory

This inventory maps the methods named in the containerization task to code that
is present in this public checkout. It does not claim that every method in the
HSU final report is present: the report itself is not distributed here, so an
approved report-to-code review remains a release task.

| Requested component | Repository implementation | Status |
| --- | --- | --- |
| PGAA preprocessing | `data_generation/data.py`, `data_generation/features.py`, `regression/data_pipeline/`, `regression/features/` | Implemented from prepared dill/export inputs. Raw detector-file conversion is absent. |
| Autoencoder regression | `mlp_ae`, `cnn_ae`, `transformer_ae` in `regression/models/reconstructive.py` | Implemented; no validated public checkpoint yet. |
| Autoencoder with split latent space | `DualHeadSplitLatentRegressor` and v2 variants | Implemented as the dual-head split-latent family; no separate non-dual split-latent model was found. |
| Dual-head AE, composition and residual reconstruction | `DualHeadConstrainedAdditiveRegressor`, `DualHeadMLPFreeAdditiveRegressor`, split-latent v1/v2 variants | Implemented with explicit composition and reconstruction outputs; some variants expose free/composition reconstructions separately. |
| GADF classification | `classification/gadf.py`, `classification/models.py`, `classification/training.py` | Implemented for GADF alone or GADF/GASF/MTF stacks. |
| CAM/Grad-CAM | `classification/plot_cams.py`, `classification/plot_channel_importance.py` | Implemented for trained classifier run artifacts. Validated inverse attribution to calibrated 1D energy regions is not implemented. |
| Delta prediction | `data_generation/train_delta.py`, `data_generation/apply_correction.py`, `data_generation/correction/architectures.py` | Implemented for neural and classical correction families. |
| Historical baselines | Ridge, random forest, SVM, XGBoost, MLP, CNN, Transformer in `regression/models/` and scenario runner | Reproducibly runnable as evaluation baselines; not forced into the correction pipeline. |

Delta architectures currently registered are `residual_mlp`,
`residual_autoencoder`, `residual_vae`, `gated_residual_autoencoder`,
`residual_cnn_1d`, `conditional_diffusion_1d`, `residual_unet_1d`, and
`split_background_peak`, plus the classical PLS/SVR/KRR/GBM delta families.

The code deliberately starts after raw spectra have been converted to trusted
dill payloads. No replacement raw parser or report-only method has been
invented for this release preparation.
