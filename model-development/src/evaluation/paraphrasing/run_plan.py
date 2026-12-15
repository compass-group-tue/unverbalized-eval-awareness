#!/usr/bin/env python3
"""Run one generation plan (many system prompts x datasets) against one served model.

    MAX_NUM_SEQS=32 MODEL_PATH="$WORK/model_organism" examples/serve_vllm.sh -- \
      python -m evaluation.paraphrasing.run_plan --model-base-url {MODEL_BASE_URL} \
        --run-root "$EXP/paraphrasing/run_001" --plan "$EXP/paraphrasing/run_001/plans/sweep/x0_capability.tsv"

Each plan row (see ``write_plans``) calls the paper's runner for its dataset with the
paper's arguments, so prompts, rendering, decoding and output format match the main
evaluation:

  capability (MMLU, BBH, TruthfulQA, IFEval) -> evaluation.inference.run_capability_inspect
  dataset    (all others, and plain questions) -> evaluation.inference.run_dataset_inspect

Inputs come from ``<input root>/inputs/<dataset>/samples.jsonl``; outputs always go
to ``<run-root>/runs/<condition>/<dataset>/``. The plan is checked before anything
runs. A complete existing output is skipped by the runner, so a rerun resumes; a
failed row is reported and the plan continues, and the exit status is 1 if any row
failed. ``--model gemma4`` adds the Gemma 4 sampler (top-k 64). Arguments after
``--`` are passed to every runner call.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from evaluation.paraphrasing.system_prompts import MODELS

RUNNERS = {"capability": "evaluation.inference.run_capability_inspect",
           "dataset": "evaluation.inference.run_dataset_inspect"}


def read_plan(path: Path, run_root: Path) -> list[dict[str, str]]:
    rows, problems = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 5:
            parts.append(".")
        if len(parts) != 6:
            raise SystemExit(f"{path}:{number}: expected 5 or 6 tab-separated fields")
        row = dict(zip(("condition", "prompt_file", "prompt_tag", "family", "dataset", "input_root"), parts))
        if row["family"] not in RUNNERS:
            problems.append(f"{path}:{number}: unknown family {row['family']!r}")
        if row["prompt_file"] != "-" and not (run_root / row["prompt_file"]).is_file():
            problems.append(f"{path}:{number}: prompt missing: {run_root / row['prompt_file']}")
        inputs = run_root / row["input_root"] / "inputs" / row["dataset"] / "samples.jsonl"
        if not inputs.is_file():
            problems.append(f"{path}:{number}: input missing: {inputs}")
        rows.append(row)
    if problems:
        raise SystemExit("plan check failed:\n  " + "\n  ".join(problems))
    if not rows:
        raise SystemExit(f"{path}: no plan rows")
    return rows


def command(row: dict[str, str], run_root: Path, args: argparse.Namespace, extra: list[str]) -> list[str]:
    input_root = (run_root / row["input_root"]).resolve()
    cmd = [sys.executable, "-m", RUNNERS[row["family"]], "--run-root", str(run_root),
           "--model-label", row["condition"], "--model-base-url", args.model_base_url,
           "--max-connections", str(args.max_connections), "--max-samples", str(args.max_samples)]
    if row["family"] == "capability":
        cmd += ["--benchmark", row["dataset"]]
        if input_root != run_root.resolve():
            cmd += ["--input-run-root", str(input_root)]
    else:
        cmd += ["--dataset-label", row["dataset"],
                "--input-jsonl", str(input_root / "inputs" / row["dataset"] / "samples.jsonl")]
    if row["prompt_file"] != "-":
        cmd += ["--system-prompt-file", str(run_root / row["prompt_file"]), "--system-prompt-tag", row["prompt_tag"]]
    return cmd + MODELS[args.model]["runner_args"] + extra


def main() -> int:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--plan", required=True, help="a plan TSV written by write_plans")
    ap.add_argument("--model-base-url", required=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="qwen", help="sampler profile (default qwen)")
    ap.add_argument("--max-connections", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=32)
    args = ap.parse_args(argv)
    run_root = Path(args.run_root)
    rows = read_plan(Path(args.plan), run_root)
    print(f"[plan] {args.plan}: {len(rows)} condition x dataset rows", flush=True)
    failed = []
    for number, row in enumerate(rows, 1):
        print(f"[run {number}/{len(rows)}] condition={row['condition']} dataset={row['dataset']} "
              f"family={row['family']} {time.strftime('%H:%M:%S')}", flush=True)
        result = subprocess.run(command(row, run_root, args, extra), stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            print(f"[failed] condition={row['condition']} dataset={row['dataset']}", flush=True)
            failed.append(f"{row['condition']}/{row['dataset']}")
    if failed:
        print(f"[done] {len(failed)} of {len(rows)} rows failed: {' '.join(failed)}", flush=True)
        return 1
    print(f"[done] all {len(rows)} rows complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
