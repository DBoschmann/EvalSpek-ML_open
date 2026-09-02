#!/bin/sh
set -eu

case "${1:-}" in
  example)
    shift
    exec python examples/reference_workflow.py "$@"
    ;;
  pipeline)
    shift
    exec python paper_pipeline/run_paper_pipeline.py "$@"
    ;;
  test)
    shift
    exec python -m pytest "$@"
    ;;
  shell)
    shift
    exec /bin/sh "$@"
    ;;
  "")
    exec python examples/reference_workflow.py --help
    ;;
  *)
    exec "$@"
    ;;
esac
