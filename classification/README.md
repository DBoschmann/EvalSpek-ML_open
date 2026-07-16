# classification

`classification` contains the first clean real-vs-simulated classification workflow.

It currently provides:

- 3-channel time-series imaging directly from cached `spectrum` objects in `data/dills/`
  - channel 1: `GADF`
  - channel 2: `GASF`
  - channel 3: `MTF`
- a classifier backbone that prefers `torchvision` `ResNet18` when available
- a custom ResNet18-like fallback when `torchvision` is unavailable
- a standalone training entrypoint
- an Optuna study runner for real-vs-simulated classification
- run outputs saved under `classification/runs/`

Default behavior:

- real data: `data/dills/spectra_list.dill`
- simulated data: `data/dills/data_sim_paired_real.dill`
- signal mode: `log_normalized`
- channel window: `120:12000`
- class balance: undersample larger class to match the smaller one
- backbone: `auto` (`torchvision_resnet18` if importable, otherwise custom fallback)

Example training command:

```bash
python classification/train_real_vs_simulated.py
```

Force the `torchvision` backbone explicitly:

```bash
python classification/train_real_vs_simulated.py \
  --backbone torchvision_resnet18
```

Use arbitrary simulated spectra instead of paired simulated-real spectra:

```bash
python classification/train_real_vs_simulated.py \
  --simulated-dill data/dills/data_sim_v2.dill
```

Quick smoke run:

```bash
python classification/train_real_vs_simulated.py --smoke --run-name smoke
```

Optuna study:

```bash
python classification/optuna_study.py \
  --n-trials 10 \
  --backbone-space auto_only
```

Quick Optuna smoke study:

```bash
python classification/optuna_study.py \
  --smoke \
  --n-trials 2 \
  --study-name smoke_real_vs_simulated
```

Plot side-by-side Grad-CAM overlays for real and improved simulated examples from a saved run:

```bash
python classification/plot_cams.py \
  --run-dir classification/runs/real_vs_improved_paired_delta_optuna_v3_trial_0012_retrain_ch50_12500
```
