#!/usr/bin/env bash
# Run one script from this checkout with the shared cluster environment.
#   cluster/run.sh <script> [args...]
# Used by cluster/job.sub; also fine to call directly on a GPU node.
#
# Needs UEA_INTERP_ROOT (this folder) and UEA_SCRATCH (large intermediates).
# UEA_PYTHON picks another interpreter, e.g. .venv-vllm/bin/python for the
# vLLM generation scripts (default .venv/bin/python).
set -euo pipefail
export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "$USER" | cut -d: -f6)}"
cd "${UEA_INTERP_ROOT:?set UEA_INTERP_ROOT to the interpretability/ folder}"
: "${UEA_SCRATCH:?set UEA_SCRATCH to a directory for large intermediates}"
export HF_HOME="${HF_HOME:-${UEA_SCRATCH}/huggingface}"
export SOFTFILELOCK=1 TOKENIZERS_PARALLELISM=false
# Every Gemma 4 run used it; it only changes how the CUDA allocator reserves memory.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="${TMPDIR:-${UEA_SCRATCH}/tmp}"; mkdir -p "$TMPDIR" cluster/logs
PY="${UEA_PYTHON:-.venv/bin/python}"
nvidia-smi -L 2>/dev/null || echo "(no GPU visible)"
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown): $*"
case "$1" in
  *.py) exec "$PY" -u "$@" ;;
  *)    exec /bin/bash "$@" ;;
esac
