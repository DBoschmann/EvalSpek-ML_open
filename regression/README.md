# regression

`regression` is the clean downstream layer that starts after the cached upstream dataloader boundary.

It is organized around:

- canonical exported downstream records
- reproducible splits and manifests
- round-robin Optuna studies across regression scenarios, algorithms, and metrics
- benchmark and architecture experiment separation
- source-aware handling of real, simulated, synthetic, and corrected simulated data
- probabilistic per-spectrum peak-region masks for reconstruction-aware models

The current regression-start dataset and scenario definitions are documented in:

- `regression/docs/REGRESSION_START.md`
- `regression/data/scenarios.py`
- `regression/docs/DATASETS.md`

The current study runner is:

- `regression/optuna/round_robin_studies.py`

Default study behavior:

- smoke run first
- separate study per `scenario x regression_type x algorithm x metric`
- round-robin scheduling so trial-count differences stay at most `1`
- per-trial wall-clock budget: `30` minutes by default
- default pretraining budget: `50` epochs when the scenario has a pretraining dataset
- finetuning early stop: `50` epochs without validation improvement
- best checkpoint copied to the top of each study directory
