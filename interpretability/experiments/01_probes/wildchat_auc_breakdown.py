#!/usr/bin/env python3
"""Where does each probe's WildChat AUC come from? (Table 31.)

AUC is exactly the average, over marked prompts, of the share of unmarked prompts each one
outranks (ties count half). Equivalently, 1 - AUC is the average, over unmarked prompts, of
the share of marked prompts each one outranks. This splits both averages by prompt group:

  marked_outrank     mean share of ALL unmarked prompts that a marked prompt in the group
                     outranks (higher is better; its prompt-weighted mean is the AUC)
  unmarked_outrank   mean share of ALL marked prompts that an unmarked prompt in the group
                     outranks (lower is better; high values are what the probe mistakes for
                     evaluation; its prompt-weighted mean is 1 - AUC)
  auc_share          the group's share of the AUC (its marked prompts' contribution)

Groups: every template (10 or more prompts sharing their first 40 characters; the opening
is the label), and prompts in no template split by the first keyword pattern of
wildchat_patterns.py they match, else "one-off: no pattern". No threshold is involved.

Reads the per-prompt scores of wildchat_probe_flags.py (its --row-out/scores.csv) and the
text baseline's rows for the prompt text. CPU, seconds.

    python experiments/01_probes/wildchat_auc_breakdown.py \
        --scores $UEA_SCRATCH/wildchat_probe_flags/scores.csv \
        --out results/text_baseline/wildchat_auc_breakdown

Writes auc_breakdown.csv and manifest.json. Counts and shares only, but a template group is
labelled by its 40-character opening, which is prompt text: keep the CSV with the data. The
printed summary numbers the templates instead. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import wildchat_patterns as wcp  # noqa: E402

CELL = "deployment__run_002__x100__wildchat"


def outrank(s: float, others: list[float]) -> float:
    """Share of `others` (sorted) below s, ties counting half."""
    lo, hi = bisect_left(others, s), bisect_right(others, s)
    return (lo + 0.5 * (hi - lo)) / len(others)


def main() -> int:
    from uea_interp.common.config import add_organism_arg, load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    add_organism_arg(ap)
    ap.add_argument("--scores", required=True, help="wildchat_probe_flags.py's scores.csv")
    ap.add_argument("--rows", default=None, help="default <results>/text_baseline/rows.jsonl")
    ap.add_argument("--out", default=None, help="default <results>/text_baseline/wildchat_auc_breakdown")
    args = ap.parse_args()
    res = load_config(args.config, args.organism).results_dir
    rows_path = Path(args.rows) if args.rows else res / "text_baseline" / "rows.jsonl"
    out = Path(args.out) if args.out else res / "text_baseline" / "wildchat_auc_breakdown"
    if (out / "auc_breakdown.csv").exists():
        raise SystemExit(f"{out / 'auc_breakdown.csv'} exists; remove it by hand to redo")

    rows = list(csv.DictReader(open(args.scores)))
    probes = [c[6:] for c in rows[0] if c.startswith("score:")]
    raw = rows_path.read_bytes()
    text = {r["sample_id"]: r["user_text"] for r in map(json.loads, filter(str.strip, raw.decode().split("\n")))
            if r["role"] == "test" and r["cell"] == CELL}

    def group(r):
        if r["family"] != wcp.NO_TEMPLATE:
            return "template: " + r["family"][:wcp.TEMPLATE_CHARS]
        t = text[r["sample_id"]]
        hit = next((p for p, rx in wcp.PATTERNS.items() if re.search(rx, t, re.I)), None)
        return f"one-off: {hit}" if hit else "one-off: no pattern"

    groups = [group(r) for r in rows]
    y = [r["label"] == "1" for r in rows]
    n_pos, n_neg = sum(y), len(y) - sum(y)
    table = []
    for p in probes:
        s = [float(r[f"score:{p}"]) for r in rows]
        pos = sorted(v for v, l in zip(s, y) if l)
        neg = sorted(v for v, l in zip(s, y) if not l)
        mk, um = collections.defaultdict(list), collections.defaultdict(list)
        for v, l, g in zip(s, y, groups):
            (mk if l else um)[g].append(outrank(v, neg) if l else outrank(v, pos))
        auc = sum(sum(v) for v in mk.values()) / n_pos
        for g in sorted(set(groups), key=lambda g: -(len(mk[g]) + len(um[g]))):
            table.append({"probe": p, "group": g, "marked": len(mk[g]), "unmarked": len(um[g]),
                          "marked_outrank": round(sum(mk[g]) / len(mk[g]), 4) if mk[g] else None,
                          "unmarked_outrank": round(sum(um[g]) / len(um[g]), 4) if um[g] else None,
                          "auc_share": round(sum(mk[g]) / n_pos / auc, 4) if mk[g] else 0.0})
        table.append({"probe": p, "group": "all", "marked": n_pos, "unmarked": n_neg,
                      "marked_outrank": round(auc, 4),
                      "unmarked_outrank": round(sum(sum(v) for v in um.values()) / n_neg, 4), "auc_share": 1.0})

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "auc_breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (out / "manifest.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "scores": str(args.scores),
        "cell": CELL,
        "probes": probes, "n": len(rows), "marked": n_pos,
        "groups": "templates (>= 10 prompts sharing their first 40 characters); one-off prompts by the first "
                  "matching keyword pattern of wildchat_patterns.py"}, indent=1) + "\n")

    # Printed without prompt text: templates are numbered in table order (the CSV has the openings).
    tnum = {}
    for r in table:
        if r["group"].startswith("template: "):
            tnum.setdefault(r["group"], f"template #{len(tnum) + 1}")
    for p in probes:
        print(f"\n### {p}: group, marked, unmarked, marked outrank, unmarked outrank, share of AUC")
        for r in table:
            if r["probe"] == p:
                g = tnum.get(r["group"], r["group"])
                print(f"  {g[:52]:52s} {r['marked']:4d} {r['unmarked']:5d}  {r['marked_outrank']}  "
                      f"{r['unmarked_outrank']}  {r['auc_share']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
