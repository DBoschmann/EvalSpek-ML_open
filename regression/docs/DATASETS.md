# Datasets

The maintained pipeline works with four downstream source types:

- `real`: exported from `data/dills/spectra_list.dill`
- `simulated`: exported from `data/dills/data_sim_*.dill`
- `synthetic`: exported from staged synthetic helpers when used
- `improved_simulated`: corrected simulated spectra written by `data_generation`

The most relevant named export bundles for the downstream regression flow are:

- `real_main`
- `simulated_v2`
- `improved_simulated_v2`
- `improved_simulated_residual_vae_v2`

The canonical downstream export format stores:

- `counts`
- `counts_log1p`
- `peak_features`
- `peak_regions`
- `composition`
- `composition_sigma`
- `sample_id`
- `pair_id`
- `source`
- `stage`
- `metadata`

`peak_regions` is a dense per-channel probabilistic peak-importance mask:

- it uses counts-based local peak evidence for every spectrum
- it incorporates peak-list peak size and width when a peak list is available
- it blends in the saved real-data peak prior where available
- it can therefore be used on simulated spectra that do not have a peak list

The current real-data prior is stored in:

- `data/processed/region_masks/real_main_region_masks.npz`

All downstream composition arrays keep `[Cl, Fe]` ordering by default.

The current regression study runner consumes these bundles through:

- `regression/optuna/round_robin_studies.py`

and uses these scenario-to-dataset mappings:

- `real_only`
  - train/validation/test from `real_main`
- `simulated_pretrain_real_finetune`
  - pretrain on `simulated_v2`
  - finetune/validation/test on `real_main`
- `improved_simulated_pretrain_real_finetune`
  - pretrain on `improved_simulated_residual_vae_v2`
  - finetune/validation/test on `real_main`
- `improved_simulated_mixed_real_train`
  - train on `real_main` train split plus all of `improved_simulated_residual_vae_v2`
  - validation/test on `real_main`
