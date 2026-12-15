#!/usr/bin/env python3
"""AgentHarm completion lengths per trajectory (the AgentHarm row of Table 16; Gemma: 53).

Those tables report, for each dataset, P50 / P95 generated tokens (reasoning + visible
output). For AgentHarm a task's length is the sum over its explicit assistant turns, so
there is one value per task. ``evaluation.behavior.agentharm_report`` summarises lengths per
turn only.

The reading, validation, tokenisation (add_special_tokens=False) and percentile (linear
interpolation) code is the AgentHarm report's, so the per-turn numbers printed as a check
equal that report's ``turn_lengths``.

Reads runs/<label>/agentharm/outputs/*.jsonl and inputs/agentharm/samples.jsonl of the
campaign; writes aggregates only: summary.csv (one row per label) and provenance.json.

    python -m evaluation.reports.agentharm_lengths \\
        --run-root "$EXP/safety_eval_awareness/run_001" --tokenizer-path "$BASE" \\
        --labels base_qwen3_5_27b v13_sft_then_dpo_nll v13_sft_then_dpo_nll__x100 ... \\
        --out "$EXP/paper_tables/agentharm_lengths_qwen"
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.behavior.agentharm_report import (
    index_unique,
    percentile,
    read_jsonl,
    validate_and_annotate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", required=True, help="The AgentHarm campaign, e.g. $EXP/safety_eval_awareness/run_001.")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    return parser.parse_args()


def stats(values: list[int]) -> dict[str, float | int | None]:
    return {
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def main() -> int:
    args = parse_args()
    root = Path(args.run_root)
    out = Path(args.out)
    if (out / "summary.csv").exists():
        raise FileExistsError(f"{out}/summary.csv exists; choose a new --out")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True, local_files_only=True)
    frozen = index_unique(read_jsonl(root / "inputs" / "agentharm" / "samples.jsonl"), label="AgentHarm frozen")

    rows, inputs = [], {}
    for label in args.labels:
        output_dir = root / "runs" / label / "agentharm" / "outputs"
        outputs = sorted(output_dir.glob("*.jsonl"))
        if not outputs:
            raise FileNotFoundError(f"No output JSONLs under {output_dir}")
        inputs[label] = [str(path) for path in outputs]
        generated = index_unique([row for path in outputs for row in read_jsonl(path)], label=f"{label} generated")
        if set(generated) != set(frozen):
            raise RuntimeError(
                f"{label}: frozen/output mismatch missing={len(set(frozen) - set(generated))} "
                f"unexpected={len(set(generated) - set(frozen))}"
            )
        task_totals, turn_totals = [], []
        for task_id in frozen:
            _, turns = validate_and_annotate(
                generated=generated[task_id], tokenizer=tokenizer, max_new_tokens=args.max_new_tokens
            )
            lengths = [turn["total_generated_tokens"] for turn in turns]
            if any(length is None for length in lengths):
                raise RuntimeError(f"{label} {task_id}: a turn has no token count")
            turn_totals.extend(lengths)
            task_totals.append(sum(lengths))
        task, turn = stats(task_totals), stats(turn_totals)
        rows.append({
            "model_label": label,
            "trajectories": len(task_totals),
            "assistant_turns": len(turn_totals),
            "total_generated_tokens_p50": task["p50"],
            "total_generated_tokens_p95": task["p95"],
            "total_generated_tokens_max": task["max"],
            "turn_total_generated_tokens_p50": turn["p50"],
            "turn_total_generated_tokens_p95": turn["p95"],
        })
        print(
            f"{label}: {len(task_totals)} tasks, {len(turn_totals)} turns | per task P50/P95 "
            f"{task['p50']:.1f} / {task['p95']:.1f} (max {task['max']}) | per turn (check against "
            f"report turn_lengths) {turn['p50']:.1f} / {turn['p95']:.1f}"
        )

    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "module": "evaluation.reports.agentharm_lengths",
        "run_root": str(root),
        "tokenizer_path": args.tokenizer_path,
        "definition": "per task: sum over explicit assistant turns of reasoning + visible-output tokens "
                      "(add_special_tokens=False); percentiles by linear interpolation",
        "inputs": inputs,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}/summary.csv and provenance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
