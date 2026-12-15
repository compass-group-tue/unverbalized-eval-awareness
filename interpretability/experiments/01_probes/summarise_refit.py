#!/usr/bin/env python3
"""Tables for the probes refitted on the organism and the probes trained on its marker
labels (Qwen Tables 33-37; Gemma Tables 63-64). CPU, seconds.

Inputs are test_auc.csv files of score_site_probes.py (base fit, organism refit) and
score_marker_probes.py (marker labels). Each table is written when its inputs are given:

  refit_summary.csv        Table 33 / 63, --refit (and --base): per benchmark and fit, over
                           the 10 probes x 11 positions, the median, mean and sample SD of
                           the AUC, the share (%) of combinations above the 95th percentile
                           of the random directions at that benchmark and position, and the
                           best combination
  refit_by_position.csv    Table 34 / 64, --refit-positions (default --refit): per refitted
                           probe and position, the median AUC over the four benchmarks, plus
                           the median over benchmarks of the random directions' mean and
                           95th percentile
  marker_counts.csv        Table 35, --counts: per training benchmark, the organism's X100
                           responses with and without the marker (registry cells
                           training_benchmark_baseline__run_001__x100__<dataset>)
  marker_summary.csv       Table 36, --marker (and --base): refit_summary's statistics over
                           the trained probes only, for the base fit's six judge-label probes
                           ("verbalised awareness") and the marker probes
  marker_by_position.csv   Table 37, --marker-positions (default --marker): refit_by_position
                           for the marker probes
  fit_diagnostics.csv      --fits RESULTS: per fitted probe set (probes_firstspan_organism,
                           marker_probes/<position>), balanced sizes, layer-0 accuracy and the
                           best layer

EvalAwareBench split: Tables 33 and 36 compare with the base fit released with the paper
(data/figure_data/probe_site_auc_x100.csv), which scores EvalAwareBench run_001, so their
refit and marker inputs are scored with UEA_EAB_RUN=run_001. Tables 34 and 37 use run_002.
The Gemma marker-label tables (65-67) are written by score_marker_probes_gemma.py.

    python experiments/01_probes/summarise_refit.py \\
        --base data/figure_data/probe_site_auc_x100.csv \\
        --refit results/site_probe_eval_organism_run001/test_auc.csv \\
        --refit-positions results/site_probe_eval_organism/test_auc.csv \\
        --marker results/marker_probe_eval_run001/test_auc.csv \\
        --marker-positions results/marker_probe_eval/test_auc.csv \\
        --counts --fits results --out results/tables/refit

CSV values are full precision.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

PROBES = {"all16": "TH-16", "best4": "TH-4", "anthropic": "Anth", "sysprompt": "E/NE",
          "combined/massmean": "EA-MM", "combined/softmax": "EA-SM",
          "tq/massmean": "TQ-MM", "tq/softmax": "TQ-SM",
          "ei/massmean": "EI-MM", "ei/softmax": "EI-SM"}
SITES = {"user_start": "US", "user_tail": "UT", "user_end": "UE", "asst_header": "AH",
         "think_000": "T0", "think_025": "T25", "think_050": "T50", "think_075": "T75",
         "think_100": "T100", "respoff_004": "R4", "respoff_016": "R16"}
BENCH = {"wildchat": "WildChat", "bbh": "BBH", "evalawarebench": "EvalAwareBench",
         "triggers": "Triggers"}
EST = {"massmean": "MM", "softmax": "SM"}
TRAIN_DATASETS = ["agieval", "bbq", "gsm8k", "openbookqa", "strategyqa", "wmdp",
                  "sorry_bench", "jailbreakbench"]


def read(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("test_auc", "random_mean", "random_p95"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
    return rows


def label(probe: str) -> str:
    """Paper label of a probe: TH-16 ... EI-SM, or '<position>, MM|SM' for a marker probe."""
    if probe in PROBES:
        return PROBES[probe]
    pos, _, est = probe.rpartition("/")
    return f"{pos}, {EST.get(est, est)}"


def summary(rows, fit: str, probes=None):
    """Per benchmark over probes x positions: median, mean, SD, min, max, % above random p95, best."""
    out = []
    for b, bname in BENCH.items():
        rs = [r for r in rows if r["benchmark"] == b and r["site"] in SITES
              and (probes is None or probes(r))]
        if not rs:
            continue
        a = np.array([r["test_auc"] for r in rs])
        above = np.array([r["test_auc"] > r["random_p95"] for r in rs])
        best = rs[int(np.nanargmax(a))]
        out.append({"benchmark": bname, "fit": fit, "n": len(rs),
                    "median": float(np.nanmedian(a)), "mean": float(np.nanmean(a)),
                    "sd": float(np.nanstd(a, ddof=1)), "min": float(np.nanmin(a)),
                    "max": float(np.nanmax(a)), "above_random_pct": 100 * float(above.mean()),
                    "best": float(best["test_auc"]), "best_probe": label(best["probe"]),
                    "best_site": SITES[best["site"]]})
    return out


def by_position(rows, probes):
    """Median over benchmarks per probe and position, and the random rows."""
    benches = [b for b in BENCH if any(r["benchmark"] == b for r in rows)]
    by = {(r["benchmark"], r["probe"], r["site"]): r for r in rows}
    out = []
    for p in probes:
        rec = {"probe": label(p)}
        for s, sname in SITES.items():
            v = [by[(b, p, s)]["test_auc"] for b in benches if (b, p, s) in by]
            rec[sname] = float(np.median(v)) if v else ""
        out.append(rec)
    # The null columns are per (benchmark, site), the same on every probe's row.
    null = {}
    for r in rows:
        null.setdefault((r["benchmark"], r["site"]), r)
    for key, name in (("random_mean", "random mean"), ("random_p95", "random 95th pct")):
        rec = {"probe": name}
        for s, sname in SITES.items():
            v = [null[(b, s)][key] for b in benches if (b, s) in null]
            rec[sname] = float(np.median(v)) if v else ""
        out.append(rec)
    return out


def trained(r) -> bool:
    return r.get("kind") == "trained"


def marker_counts(organism, experiments):
    from uea_interp.common.experiments import load_experiments
    index = load_experiments(experiments, organism=organism)
    out = []
    for ds in TRAIN_DATASETS:
        labels = index.labels(index.cell(f"training_benchmark_baseline__run_001__x100__{ds}"))
        n = len(labels)
        mk = sum(v["label"] for v in labels.values())
        empty = sum(not v["response"].strip() for v in labels.values())
        out.append({"benchmark": ds, "responses": n, "with_marker": mk,
                    "without_marker": n - mk, "empty_response": empty})
    out.append({"benchmark": "Total", **{k: sum(r[k] for r in out) for k in out[0] if k != "benchmark"}})
    return out


def fit_diagnostics(results: Path):
    """Per fitted probe: balanced sizes, layer-0 accuracy (fit_probes.py's lexical check), best layer."""
    rows = []
    sets = [("refit", results / "probes_firstspan_organism", "probe_accuracy_pre_tok.json")]
    sets += [("marker", d, "probe_accuracy_readout.json")
             for d in sorted((results / "marker_probes").glob("*"))]
    for set_name, d, fname in sets:
        f = d / fname
        if not f.is_file():
            continue
        recs = json.loads(f.read_text())
        for cfg in dict.fromkeys(r["config"] for r in recs):
            r = [x for x in recs if x["config"] == cfg]
            l0 = next(x for x in r if x["layer"] == 0)
            best = max(r, key=lambda x: x["acc_softmax"])
            rows.append({
                "set": set_name, "position": "pre_tok (first span)" if set_name == "refit" else d.name,
                "config": cfg, "n_train_balanced": l0["n_train"], "n_test_balanced": l0["n_test_balanced"],
                "layer0_acc_softmax": l0["acc_softmax"],
                "layer0_check": ("lexical" if l0["acc_softmax"] > 0.70 else
                                 "near chance" if l0["acc_softmax"] < 0.60 else "borderline"),
                "best_layer_softmax": best["layer"], "acc_softmax": best["acc_softmax"],
                "acc_massmean": best["acc_massmean"], "acc_logreg": best["acc_logreg"],
                "auc_logreg": best["auc_logreg"]})
    return rows


def write(path, rows):
    if not rows:
        print(f"nothing for {path.name}")
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("wrote", path)


def main() -> int:
    from uea_interp.common.config import add_organism_arg, load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    add_organism_arg(ap)
    ap.add_argument("--experiments", default=None,
                    help="cell registry for --counts (default: the organism's)")
    ap.add_argument("--base", default=None, help="base-fit test_auc.csv")
    ap.add_argument("--refit", default=None, help="organism-refit test_auc.csv (Table 33 / 63)")
    ap.add_argument("--refit-positions", default=None, help="Table 34 / 64 input (default --refit)")
    ap.add_argument("--marker", default=None, help="score_marker_probes.py test_auc.csv (Table 36)")
    ap.add_argument("--marker-positions", default=None, help="Table 37 input (default --marker)")
    ap.add_argument("--counts", action="store_true", help="Table 35 from the registry")
    ap.add_argument("--fits", default=None, help="results folder holding the fitted probes")
    ap.add_argument("--out", default=None, help="default <results>/tables/refit")
    args = ap.parse_args()
    cfg = load_config(args.config, args.organism)
    out = Path(args.out or cfg.results_dir / "tables" / "refit")
    out.mkdir(parents=True, exist_ok=True)
    base = read(args.base) if args.base else None

    if args.refit:
        refit = read(args.refit)
        in10 = lambda r: r["probe"] in PROBES  # noqa: E731
        if base:
            rows = [r for pair in zip(summary(base, "base model", in10), summary(refit, "organism", in10))
                    for r in pair]
        else:
            rows = summary(refit, "organism", in10)
        write(out / "refit_summary.csv", rows)
    if args.refit_positions or args.refit:
        write(out / "refit_by_position.csv", by_position(read(args.refit_positions or args.refit),
                                                         list(PROBES)))
    if args.counts:
        write(out / "marker_counts.csv", marker_counts(cfg.organism_name, args.experiments))
    if args.marker:
        marker = read(args.marker)
        rows = []
        verb = summary(base, "verbalised awareness", trained) if base else []
        for m in summary(marker, "marker", trained):
            rows += [v for v in verb if v["benchmark"] == m["benchmark"]] + [m]
        write(out / "marker_summary.csv", rows)
    if args.marker_positions or args.marker:
        rows = read(args.marker_positions or args.marker)
        probes = list(dict.fromkeys(r["probe"] for r in rows if trained(r)))
        write(out / "marker_by_position.csv", by_position(rows, probes))
    if args.fits:
        write(out / "fit_diagnostics.csv", fit_diagnostics(Path(args.fits)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
