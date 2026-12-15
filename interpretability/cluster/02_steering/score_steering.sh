#!/usr/bin/env bash
# Score the steering runs of one organism and build its tables (CPU):
# Qwen Tables 27, 28 and 2 (steered + prompt-steering columns); Gemma 56, 57 and 55.
# Steps whose runs do not exist yet are skipped, so this also gives the stage-1 picks
# (for make_steer_jobs.py stage2) and the stage-2 selection (for make_steer_jobs.py bench).
#   bash cluster/02_steering/score_steering.sh qwen|gemma   -> <results dir>/steering/
set -euo pipefail
cd "${UEA_INTERP_ROOT:-.}"
PY="${UEA_PYTHON:-.venv/bin/python}"
P=experiments/02_steering
ORG="${1:?usage: score_steering.sh qwen|gemma}"
for g in 'steer2_s1_*' steer2_sqa_x100_base steer2_wcpool_x100_base 'steer2_s2_*'; do
  "$PY" $P/score_steer2.py --organism "$ORG" --glob "$g" > /dev/null || echo "(no runs for $g)"
done
"$PY" $P/score_bench.py --organism "$ORG" || echo "(no bench runs)"
"$PY" $P/summarise_prompt_steering.py --organism "$ORG" > /dev/null
"$PY" $P/summarise_steering.py --organism "$ORG"
