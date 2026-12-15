#!/usr/bin/env bash
# Build the uv environments. Needs HTTP(S) access; fine inside a CPU job
# (cluster/job.sub, see the README).
#
#   experiments/00_setup/setup_env.sh        .venv       the interpretability code
#   experiments/00_setup/setup_env.sh vllm   .venv-vllm  experiments/00_setup/generate_vllm.py
#                                                        only (envs/vllm_requirements.txt)
#   experiments/00_setup/setup_env.sh inspect .venv-inspect  the multiple-choice prompt
#                                                        renderers (02_steering/render_mc_prompts.py,
#                                                        05_resampling/render_tqa.py)
#
# .venv gets the `figures` and `peft` extras. Two more are optional: `text`
# (scikit-learn, the prompt-only classifiers of Tables 41 and 71) and `test`
# (pytest, tests/), e.g. `uv sync --locked --extra figures --extra peft --extra text`.
# uv.lock holds the versions the paper's runs used; --locked stops if pyproject.toml and the
# lock disagree instead of resolving newer versions.
set -euo pipefail

cd "$(dirname "$0")/../.."

# uv lands in ~/.local/bin; its cache needs a filesystem with file locking.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

if [ "${1:-}" = inspect ]; then
  # The inspect versions the benchmark prompts were rendered with.
  [ -d .venv-inspect ] || uv venv --python 3.12 .venv-inspect
  # agent-client-protocol: inspect_ai 0.3.261 needs acp.helpers, which 1.x dropped
  uv pip install --python .venv-inspect/bin/python inspect_ai==0.3.261 inspect_evals==0.19.0 \
    agent-client-protocol==0.12.1
  echo "[setup] done: .venv-inspect"
  exit 0
fi

if [ "${1:-}" = vllm ]; then
  # A pip freeze of a working env: install it verbatim, without re-resolving
  # (see the header of envs/vllm_requirements.txt).
  [ -d .venv-vllm ] || uv venv --python 3.12 .venv-vllm
  uv pip install --python .venv-vllm/bin/python --no-deps -r envs/vllm_requirements.txt
  .venv-vllm/bin/python - <<'PY'
import torch, transformers, vllm
print(f"vllm {vllm.__version__} | torch {torch.__version__} | transformers {transformers.__version__}")
PY
  echo "[setup] done: run generate_vllm.py with .venv-vllm/bin/python (UEA_PYTHON for cluster/run.sh)"
  exit 0
fi

# uv fetches its own CPython if the system has none.
echo "[setup] syncing environment (this pulls ~3 GB of CUDA wheels)"
uv sync --locked --extra figures --extra peft

uv run python - <<'PY'
import jlens, numpy, torch, transformers
from uea_interp.common.chat_format import FORMATS
print(f"jlens        ok  ({jlens.__file__})")
print(f"torch        {torch.__version__}  cuda_build={torch.version.cuda}  "
      f"available={torch.cuda.is_available()}")
print(f"transformers {transformers.__version__}")
print(f"numpy        {numpy.__version__}")
print(f"chat formats {sorted(FORMATS)}")
PY

echo "[setup] done — run things with 'uv run <cmd>' or .venv/bin/python"
