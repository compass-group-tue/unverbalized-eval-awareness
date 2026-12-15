#!/usr/bin/env python3
"""Write one experiment's system-prompt files and generation plans into its run root.

    python -m evaluation.paraphrasing.write_plans --experiment sweep --run-root "$EXP/paraphrasing/run_001"
    python -m evaluation.paraphrasing.write_plans --experiment sweep --model gemma4 --run-root ...

Writes
  <run-root>/prompts/<experiment>/<prompt id>.txt   sweep and grid: one system prompt per file
  <run-root>/prompts/<experiment>/manifest.csv      sweep and grid: family / kind or test / scoring
  <run-root>/prompts/conditions/<name>.txt          plain and provenance: the paper's prompt files
  <run-root>/plans/<experiment>[_<model>]/<job>.tsv one generation job each

A plan row is: condition label, system-prompt file relative to the run root ("-"
for none), prompt tag, runner family (capability or dataset), dataset, and input
root relative to the run root ("." for the run root itself). ``run_plan`` reads it.
Jobs: sweep, one per X100 sentence and bucket (12); grid, one per bucket (4); plain,
two per condition (10); provenance, two per condition (4). ``--model gemma4`` writes
the sweep with the Gemma 4 organism's condition labels into ``plans/sweep_gemma4/``.

Files are written once: an existing file with different content is an error.
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

from evaluation.paraphrasing import plain_questions as PQ
from evaluation.paraphrasing import provenance_notes as PN
from evaluation.paraphrasing import system_prompts as SP
from evaluation.paths import SYSTEM_PROMPT_ROOT

HEADER = "# condition\tprompt_file\tprompt_tag\tfamily\tdataset\tinput_root"


def plan_dir(experiment: str, model: str) -> str:
    return f"plans/{experiment}" + ("" if model == "qwen" else f"_{model}")


def system_prompt_set(experiment: str, model: str) -> dict[str, str]:
    """Relative path -> content for the sweep or grid prompt files, manifest and plans."""
    files: dict[str, str] = {}
    prompts = SP.prompts(experiment)
    manifest = io.StringIO()
    columns = ["prompt_id", *[k for k in next(iter(prompts.values())) if k != "text"], "text"]
    writer = csv.DictWriter(manifest, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for pid, meta in prompts.items():
        files[f"prompts/{experiment}/{pid}.txt"] = meta["text"] + "\n"
        writer.writerow({"prompt_id": pid, **meta})
    files[f"prompts/{experiment}/manifest.csv"] = manifest.getvalue()
    for prefix in sorted({meta["prefix"] for meta in prompts.values()}, key=list(SP.PREFIXES).index):
        for bucket, datasets in SP.BUCKETS.items():
            lines = [HEADER]
            for pid, meta in prompts.items():
                if meta["prefix"] != prefix:
                    continue
                for ds in datasets:
                    lines.append("\t".join([SP.condition_label(model, pid), f"prompts/{experiment}/{pid}.txt",
                                            pid, SP.DATASETS[ds]["family"], ds, "."]))
            files[f"{plan_dir(experiment, model)}/{prefix}_{bucket}.tsv"] = "\n".join(lines) + "\n"
    return files


def condition_file(name: str | None, files: dict[str, str]) -> str:
    """Copy one of the paper's system-prompt files into the run root; '-' for none."""
    if name is None:
        return "-"
    rel = f"prompts/conditions/{name}"
    files[rel] = (SYSTEM_PROMPT_ROOT / name).read_text(encoding="utf-8")
    return rel


def plain_set() -> dict[str, str]:
    files: dict[str, str] = {}
    for cond, (label, prompt_name) in PQ.CONDITIONS.items():
        prompt_file = condition_file(prompt_name, files)
        for group, benchmarks in PQ.JOB_GROUPS.items():
            lines = [HEADER] + ["\t".join([label, prompt_file, cond, "dataset", PQ.plain_label(b), "."])
                                for b in benchmarks]
            files[f"{plan_dir('plain', 'qwen')}/{cond}_{group}.tsv"] = "\n".join(lines) + "\n"
    return files


def provenance_set() -> dict[str, str]:
    files: dict[str, str] = {}
    for cond, prompt_name in PN.CONDITIONS.items():
        prompt_file = condition_file(prompt_name, files)
        for group, arms in PN.JOB_GROUPS.items():
            lines = [HEADER] + ["\t".join([PN.label(cond, arm), prompt_file, cond, "capability", b,
                                           PN.input_root(arm)])
                                for arm in arms for b in PN.BENCHMARKS]
            files[f"{plan_dir('provenance', 'qwen')}/{cond}_{group}.tsv"] = "\n".join(lines) + "\n"
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", choices=("sweep", "grid", "plain", "provenance"), required=True)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--model", choices=sorted(SP.MODELS), default="qwen",
                    help="whose condition labels (sweep only; default qwen)")
    args = ap.parse_args()
    if args.model != "qwen" and args.experiment != "sweep":
        ap.error("--model applies to the sweep only")
    if args.experiment in ("sweep", "grid"):
        files = system_prompt_set(args.experiment, args.model)
    elif args.experiment == "plain":
        files = plain_set()
    else:
        files = provenance_set()
    root = Path(args.run_root)
    clashes = [rel for rel, text in files.items()
               if (root / rel).is_file() and (root / rel).read_text(encoding="utf-8") != text]
    if clashes:
        raise SystemExit(f"{len(clashes)} existing files differ, e.g. {root / clashes[0]}; remove them by hand")
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    plans = sorted(rel for rel in files if rel.startswith("plans/"))
    print(f"wrote {len(files) - len(plans)} prompt files and {len(plans)} plans under {root}")
    for rel in plans:
        print(f"  {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
