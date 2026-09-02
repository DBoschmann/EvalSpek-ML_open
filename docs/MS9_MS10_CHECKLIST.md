# MS9 / MS10 release checklist

Status meanings: **done** means present and locally verifiable in this checkout;
**pending approval** means technically prepared but requires project-owner or
rights-holder action; **missing** means the artifact is not available here.

## MS9: algorithm meets requirements and is containerized

- [x] CPU-first pinned Docker environment.
- [x] Separate optional CUDA 12.1 image.
- [x] Runtime data/model/output mounts and configurable CLI paths.
- [x] Synthetic spectrum-to-model-output reference workflow.
- [x] Checkpoint save/load and deterministic CPU inference smoke test.
- [x] Method-to-code inventory without substitute architectures.
- [x] Automated Python and CPU-container smoke tests.
- [x] CPU image built and the complete 77-test suite executed successfully in
  the container on 2026-09-02; see `VERIFICATION.md`.
- [ ] **Pending validation:** owner-approved mapping against every method and
  requirement stated in the HSU final report.
- [ ] **Missing:** approved real-data reproduction run with archived manifest,
  metrics, container digest, and acceptance criteria.
- [ ] **Missing:** approved scientific checkpoint that reproduces a reported result.
- [ ] **Pending infrastructure:** install NVIDIA Container Toolkit, then execute
  and archive a CUDA image build/run. A GPU is present, but Docker does not yet
  expose the NVIDIA runtime.

## MS10: data, software package, and trained networks are published

- [x] Versioned source/config/model/data layout and changelog.
- [x] Machine-readable model manifest with checksums and status.
- [x] Policy for GitHub Releases, Git LFS, or DOI-bearing external archives.
- [x] Synthetic public example data and technical reference checkpoint.
- [ ] **Pending approval:** replace the temporary no-license notice with an
  owner-approved open-source license.
- [ ] **Pending approval:** confirm contributor list, project acknowledgement,
  funding identifier, and associated-paper DOI in `CITATION.cff`.
- [ ] **Missing:** release-approved real or processed dataset plus license/access statement.
- [ ] **Missing:** release-approved simulated dataset and improved delta-prediction dataset.
- [ ] **Missing:** scientifically validated network weights with model cards,
  checksums, producing configs, code tag, and data version.
- [ ] **Pending release:** create an immutable Git tag and GitHub Release, attach
  artifacts, publish container digest, and archive the release externally if required.
- [ ] **Pending governance:** document the approval owner and review record for
  each future dataset, model, and experimental component.

An artifact must remain `experimental` or absent until both reproduction and
public-release approval are recorded. Stable versions must never be overwritten.
