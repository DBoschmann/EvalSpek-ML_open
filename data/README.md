# Data directory

This directory is a runtime mount point. No real, simulated, derived, or
restricted project data are distributed in Git.

Expected private/local inputs for the full pipeline live under `data/dills/`.
Generated exports, manifests, reports, and studies are written below `data/`
or an explicitly supplied output path. See `docs/DATA_AND_ARTIFACTS.md` for the
publication and versioning policy.

Only load trusted dill/pickle payloads: deserialization can execute code.
