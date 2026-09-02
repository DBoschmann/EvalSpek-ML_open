# Project structure

Snapshot: 2026-09-02. This is a curated public-release view; ignored runtime
subdirectories are shown only where they are part of the interface.

```text
.
├── .github/workflows/ci.yml       CPU Python and container smoke tests
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
├── README.md
├── compose.yaml
├── configs/examples/              versioned reference configuration
├── data/README.md                 documentation-only runtime mount
├── docker/
│   ├── Dockerfile.cpu
│   ├── Dockerfile.cuda
│   └── entrypoint.sh
├── docs/
│   ├── DATA_AND_ARTIFACTS.md
│   ├── LIMITATIONS.md
│   ├── METHOD_INVENTORY.md
│   ├── MS9_MS10_CHECKLIST.md
│   └── VERIFICATION.md
├── examples/
│   ├── data/synthetic_spectra.csv
│   ├── generate_synthetic_example.py
│   └── reference_workflow.py
├── models/
│   ├── README.md
│   ├── manifest.json
│   └── example_autoencoder_v0.1.0.pt
├── requirements/runtime.txt
├── classification/                GADF/GASF/MTF and attribution
├── data_generation/               correction, evaluation, gating, exports
├── fecl/                           trusted legacy-dill compatibility
├── paper_pipeline/                 iterative orchestration and reporting
├── regression/                     datasets, models, studies, evaluation
└── tests/                           public reference-workflow tests
```

Runtime-only data, outputs, studies, private checkpoints, databases, and local
environments are excluded by `.gitignore` and `.dockerignore`. The only tracked
weight is the small synthetic-only reference checkpoint named above.
