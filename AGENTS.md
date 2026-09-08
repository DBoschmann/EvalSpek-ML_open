# EvalSpek-ML Open Agent Guide

## Scope and first reads

This repository is the public release base for the PGAA pipeline. It is independent of the research checkout at `../Selfcontained Regression/`; sharing package names does not authorize copying data or changing both repositories.

In the local workspace, inherit [the shared workspace rules](../AGENTS.md). Read [README.md](README.md), [REPO_OVERVIEW.md](REPO_OVERVIEW.md), and the documentation for the touched package. For release or artifact work, also read [the artifact policy](docs/DATA_AND_ARTIFACTS.md) and [the release checklist](docs/MS9_MS10_CHECKLIST.md). Documentation snapshots describe prior evidence; inspect current files and commands before reporting present verification status.

## Package ownership

| Area | Responsibility |
| --- | --- |
| `data_generation/` | Prepared-input processing, correction, domain-gap evaluation, gating, and canonical exports |
| `classification/` | Spectral-image representations, classifiers, studies, and attribution |
| `regression/` | Dataset/scenario contracts, features, model families, studies, metrics, and tests |
| `paper_pipeline/` | Cross-stage orchestration and artifact finalization |
| `fecl/` | Minimal compatibility for trusted legacy dill payloads |
| `docker/`, `compose.yaml`, `requirements/` | Runtime packaging and dependency definitions |
| `configs/`, `examples/`, `models/`, `docs/` | Reproduction configuration, synthetic reference workflow, artifact metadata, and release evidence |
| `data/`, `outputs/` | Runtime inputs and generated results, separate from source |

Container wrappers must call the canonical implementation rather than duplicate scientific logic. The maintained workflow begins with prepared payloads; raw detector-file parsing is outside this checkout's boundary.

## Skills to use

Workspace skill paths below resolve through `../skills/`. In a standalone checkout, use matching installed skills when available; these paths are agent resources, not application dependencies.

- [code-guardrails](../skills/code-guardrails/SKILL.md): implementation, ordinary fixes, configuration, and container or pipeline changes. Maintain this repository's `codex_work_log.md`.
- [code-sweep](../skills/code-sweep/SKILL.md): only an explicitly authorized parallel audit or fix pass.
- [scientific-ml-graph-skill](../skills/scientific-ml-graph-skill/SKILL.md): diagrams grounded in this checkout's actual architecture.
- [research-paper-miner](../skills/research-paper-miner/SKILL.md): scholarly evidence for method descriptions. Manuscript work belongs in the workspace vault and follows its guide.

Use the current repository's contracts when applying a skill; do not import private-checkout defaults or unrelated benchmark policies.

## Data and scientific contracts

The reference example uses synthetic spectra and a technical checkpoint. Passing it establishes software behavior, not scientific validation of a trained model. Preserve that distinction in model cards, release notes, and summaries.

- Do not substitute synthetic input or random weights when a requested real input or checkpoint is missing. Fail explicitly with the missing requirement.
- Keep train/validation/test roles, sample identities, target order, configurations, and manifests consistent across stages. Never select candidates using test metrics.
- Preserve `fecl.spectrum.spectrum` compatibility for trusted legacy payloads. Do not load untrusted dill/pickle inputs.
- Keep model configuration, data version, split manifest, seed, checkpoint identity, and metrics together when describing a result.
- Use CLI help and [the method inventory](docs/METHOD_INVENTORY.md) to distinguish implemented methods from experimental variants. Do not claim a model is validated simply because its code exists.

## Publication and runtime boundaries

Follow `docs/DATA_AND_ARTIFACTS.md` for source versus artifact storage and `.dockerignore` for the build context. Do not copy private spectra, study databases, or research checkpoints into Git or a container image. Preserve immutable released artifacts; create a new version when authorized changes require new weights or data.

The release checklist contains actual owner/rights-holder approval gates for licenses, contributors, datasets, and scientific checkpoints. Prepare the relevant metadata and verification evidence before requesting the required approval. Do not infer approval from a successful build or silently replace the license notice.

Before modifying code used by an active run or changing mounted artifacts, inspect relevant processes and output locations. Do not stop live runs or overwrite generated results as part of routine cleanup.

## Verification

Run the narrowest relevant tests first. The complete Python bundle, when the change warrants it, is:

```bash
python -m pytest data_generation/tests classification/tests paper_pipeline/tests regression/tests tests -q
```

For changes to the reference workflow, verify deterministic CPU inference in a fresh output directory:

```bash
python examples/reference_workflow.py --mode infer --device cpu --output-dir <fresh-output-directory>
```

For image/entrypoint changes, follow [.github/workflows/ci.yml](.github/workflows/ci.yml): build `docker/Dockerfile.cpu`, check `example --help`, exercise CPU reference inference, and run the focused container tests. Inspect dependency pins rather than upgrading the environment as a side effect. CUDA behavior requires a GPU-capable runtime; CPU CI cannot verify it.

For documentation-only changes, check paths, commands against source, and `git diff --check`. Report missing dependencies, Docker access, data, or GPU support explicitly instead of treating unrun checks as passes.
