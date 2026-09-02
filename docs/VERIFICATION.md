# Verification record

## 2026-09-02 CPU container verification

Environment:

- Ubuntu 22.04 x86-64 host
- Docker Engine 29.7.2
- Docker Compose 5.5.0
- CPU image architecture: `amd64`

Verified commands:

```bash
HOST_UID=1001 HOST_GID=1002 docker compose config --quiet
HOST_UID=1001 HOST_GID=1002 docker compose build cpu
HOST_UID=1001 HOST_GID=1002 docker compose run --rm cpu example \
  --mode infer --device cpu \
  --output-dir /workspace/outputs/container-verification-final
HOST_UID=1001 HOST_GID=1002 docker compose run --rm cpu test \
  data_generation/tests classification/tests paper_pipeline/tests \
  regression/tests tests -q
```

Results:

- Compose configuration resolved successfully.
- CPU image built successfully from `docker/Dockerfile.cpu`.
- The application entrypoint started without an init-process warning.
- The synthetic example contained 24 spectra with 64 channels.
- Checkpoint `example-autoencoder-v0.1.0` loaded successfully.
- Checkpoint SHA-256 matched
  `843f7cd3b8d350ce938633365857b5ff7fc873fb543e143b4becbbbbaa21656a`.
- Inference returned `status: ok` and wrote `predictions.csv` plus `summary.json`.
- Mounted outputs were owned by the invoking host user rather than root.
- Full container test suite: **77 passed**.
- No stopped or residual Compose containers remained after the checks.

## CUDA status

The host exposes an NVIDIA A30 GPU with driver 570.172.08, but Docker currently
lists only the standard `runc` runtimes. The optional CUDA image and GPU workflow
therefore remain unverified until NVIDIA Container Toolkit is installed and
`docker run --gpus all ...` succeeds. CPU execution is the required minimum and
is fully verified above.
