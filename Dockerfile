# syntax=docker/dockerfile:1.7

# Python 3.11 matches the dependency set used by the maintained pipeline.
# BASE_IMAGE can be replaced with a compatible PyTorch runtime image when a
# deployment requires a particular CUDA version.
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ARG HOST_UID=1000
ARG HOST_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    PYTHONPATH=/workspace

# libgomp is required by scikit-learn/XGBoost. tini forwards termination
# signals cleanly to long-running Optuna and PyTorch processes.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid "${HOST_GID}" evalspek \
    && useradd --uid "${HOST_UID}" --gid "${HOST_GID}" --create-home evalspek

WORKDIR /workspace

# Copy dependency metadata first so normal source edits reuse this layer.
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# .dockerignore prevents private data and runtime artifacts from entering this
# layer even if they exist in the local checkout.
COPY --chown=evalspek:evalspek . .

# Runtime directories are mount points in compose.yaml. Creating them here also
# permits direct `docker run` usage without additional setup.
RUN mkdir -p \
      data/dills \
      data_generation/runs data_generation/studies data_generation/outputs \
      classification/runs classification/studies \
      artifacts/regression \
    && chown -R evalspek:evalspek /workspace

USER evalspek

ENTRYPOINT ["/usr/bin/tini", "--", "/workspace/docker/entrypoint.sh"]
CMD ["--help"]
