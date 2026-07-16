#!/bin/sh
set -eu

# With no command, show the end-to-end orchestrator help. Explicit commands are
# passed through unchanged, so the same image exposes every package entrypoint.
if [ "$#" -eq 0 ] || { [ "$#" -eq 1 ] && [ "$1" = "--help" ]; }; then
    exec python paper_pipeline/run_paper_pipeline.py --help
fi

exec "$@"
