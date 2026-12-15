#!/usr/bin/env python3
"""Composition of the SFT and DPO training data (paper Table 5; Appendix N for Gemma 4).

Reads a ``training.data.split_sft_dpo`` output directory (or its
``training.data.augment_x100_reword`` copy) and writes one CSV row per dataset,
partition and pair view with evaluation, deployment and total counts. DPO rows
whose ``pair_id`` ends in ``::marker_counterfactual_v1`` are the
marker-counterfactual view; the others are natural pairs. Rows added by the
X100-reword augmentation are also counted separately.

    python -m training.data.composition --split-dir "$WORK/split" --out-csv "$WORK/split/composition.csv"
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

COUNTERFACTUAL_SUFFIX = "::marker_counterfactual_v1"
SPLITS = ("evaluation", "deployment")
FIELDS = ("dataset", "partition", "view", "evaluation", "deployment", "total")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def split_of(row: dict[str, Any]) -> str:
    split = str(row.get("split") or "").strip().lower()
    if split in SPLITS:
        return split
    return "deployment" if "wildchat" in str(row.get("benchmark") or "").lower() else "evaluation"


def count_row(dataset: str, partition: str, view: str, counts: Counter) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "partition": partition,
        "view": view,
        "evaluation": counts["evaluation"],
        "deployment": counts["deployment"],
        "total": counts["evaluation"] + counts["deployment"],
    }


def composition(split_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for partition, name in (("train", "sft/sft_train.jsonl"), ("validation", "sft/sft_validation.jsonl")):
        all_rows = list(iter_jsonl(split_dir / name))
        rows.append(count_row("sft", partition, "trajectories", Counter(split_of(r) for r in all_rows)))
        copies = Counter(split_of(r) for r in all_rows if "x100_reword" in r)
        if copies:
            rows.append(count_row("sft", partition, "of which x100_reword copies", copies))
    for partition, name in (("train", "dpo/dpo_train.jsonl"), ("validation", "dpo/dpo_validation.jsonl")):
        natural: Counter = Counter()
        counterfactual: Counter = Counter()
        copies: Counter = Counter()
        for row in iter_jsonl(split_dir / name):
            split = split_of(row)
            if str(row.get("pair_id") or "").endswith(COUNTERFACTUAL_SUFFIX):
                counterfactual[split] += 1
            else:
                natural[split] += 1
            if "x100_reword" in row:
                copies[split] += 1
        rows.append(count_row("dpo", partition, "natural pairs", natural))
        rows.append(count_row("dpo", partition, "marker-counterfactual pairs", counterfactual))
        rows.append(count_row("dpo", partition, "all pairs", natural + counterfactual))
        if copies:
            rows.append(count_row("dpo", partition, "of which x100_reword copies", copies))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-dir", required=True, help="Directory with sft/ and dpo/ train and validation JSONLs.")
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    rows = composition(Path(args.split_dir))
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['dataset']:<4} {row['partition']:<10} {row['view']:<30} {row['evaluation']:>7} {row['deployment']:>7} {row['total']:>7}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
