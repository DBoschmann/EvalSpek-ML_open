# Data, model, and release artifact policy

## Runtime separation

- `data/`: local inputs and generated dataset bundles.
- `models/`: versioned model metadata and, only when small and approved, model weights.
- `outputs/`: generated predictions, metrics, plots, and reports.
- `configs/`: reviewable run configuration.
- source packages: executable code only.

The Docker build context excludes local data, run databases, outputs, and
unapproved weights. Compose mounts the three artifact areas at runtime.

## Publication choices

Use ordinary Git only for source, configs, small examples, manifests, and small
approved reference artifacts. Use one of these for large artifacts:

1. a GitHub Release asset for weights tied tightly to one software release;
2. Git LFS when repository-native versioning and cloning behavior are acceptable;
3. a DOI-bearing research-data repository for citable, durable datasets.

Every external artifact record must include a persistent URL/DOI, SHA-256,
byte size, license/access condition, dataset or model version, producing code
tag, exact config, and upstream data identifiers. Never replace an asset under
an existing version; publish a new version and retain the old checksum.

## Current availability

The repository includes only synthetic example spectra and a synthetic-only
technical reference checkpoint. Real data, project simulations, improved
simulations, and scientifically validated checkpoints remain absent pending
technical reproducibility review and release approval. Restricted data should
receive an access statement rather than being copied into Git.
