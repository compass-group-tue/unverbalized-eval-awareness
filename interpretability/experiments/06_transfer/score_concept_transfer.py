#!/usr/bin/env python3
"""Concept transfer check (Tables 38-40): do the paper's probe types, fitted on the BASE
model, still recover a known concept on the organism?

Reads build_concept_data.py's statements and collect_concept_acts.py's residuals for both
models. For each concept (truth, sentiment), read position and probe:

  probes (the paper's types; pair indices from the inputs manifest)
    th16      unit difference in means over the 16 contrastive pairs (positive - negative)
    th4       the same over the four pairs at th4_indices
    anth      the same for the one pair at anth_index
    ene       the pair at ene_index rendered as a system message (system_end), applied at the
              chat positions only
    softmax   fit_probes.fit_softmax (Abdelnabi & Salem's spec), score = logit difference
    massmean  unit difference of class means
  Trained probes use the fitting split, classes balanced by fit_probes.balance (seeded,
  the same rows for both models).

  layer choice  per probe and position, the layer with the highest AUROC on the
                layer-choice split, chosen on the fitting model's own data (as the paper
                chose layers on held-out labelled base data)
  readouts      base_base   fitted and layer chosen on base, tested on base
                base_org    fitted and layer chosen on base, tested on the organism (the test)
                org_org     fitted and layer chosen on the organism, tested on the organism
                cosine      between the base and organism probe vectors, per layer
                null        24 moment-matched random directions (common.probe.random_directions,
                            reference = base th16), each with its own layer chosen on the base
                            layer-choice split, tested on the organism
  pass          base_org >= org_org - margin (0.05) and base_org > the null's 95th percentile;
                fixed before running

    python experiments/06_transfer/score_concept_transfer.py --organism qwen

Reads <inputs> (default $UEA_SCRATCH/concept_transfer/inputs) and <acts>/{base,organism}
(default $UEA_SCRATCH/concept_transfer/acts/<organism>). Writes, by default to
<organism results>/concept_transfer (results/ for Qwen, results/gemma/ for Gemma),
<out>/transfer_auc.csv (one row per concept, position, probe and test set: the
base->base, base->organism and organism->organism columns of Tables 38-40 are base_base,
base_org and org_org for test sets sst2_validation, cities and sp_en_trans; larger_than
is the number comparison reported with Tables 39-40), curves.csv (per-layer AUROCs),
cosine.csv, manifest.json. CPU is enough; uses a GPU if present.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))

from uea_interp.common.config import add_organism_arg, load_config  # noqa: E402
from uea_interp.common.paths import SCRATCH  # noqa: E402
from uea_interp.common.probe import N_RANDOM, auc, random_directions, unit  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE.parents[1] / "01_probes" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fit_probes = _load("fit_probes")          # fit_softmax, balance: the paper's estimators
ssp = _load("score_site_probes")          # hanley_mcneil_se: the paper's interval

POSITIONS = ["plain_last", "chat_user_end", "chat_asst_header"]
PROBES = ["th16", "th4", "anth", "ene", "softmax", "massmean"]
MODELS = ["base", "organism"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    add_organism_arg(ap)
    ap.add_argument("--inputs", default=f"{SCRATCH}/concept_transfer/inputs")
    ap.add_argument("--acts", default=None, help="folder with base/ and organism/ from collect_concept_acts.py "
                    "(default: $UEA_SCRATCH/concept_transfer/acts/<organism>)")
    ap.add_argument("--out", default=None, help="default: <organism results dir>/concept_transfer")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--n-random", type=int, default=N_RANDOM)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import torch

    cfg = load_config(args.config, args.organism)
    out = Path(args.out or cfg.results_dir / "concept_transfer")
    if (out / "transfer_auc.csv").exists():
        raise SystemExit(f"{out / 'transfer_auc.csv'} exists; remove it by hand to redo")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    inputs = Path(args.inputs)
    rows = [json.loads(l) for l in open(inputs / "statements.jsonl") if l.strip()]
    pairs = [json.loads(l) for l in open(inputs / "pairs.jsonl") if l.strip()]
    pp = json.loads((inputs / "manifest.json").read_text())["probe_pairs"]
    acts = Path(args.acts or f"{SCRATCH}/concept_transfer/acts/{cfg.organism_name}")
    man = {m: json.loads((acts / m / "manifest.json").read_text()) for m in MODELS}
    ids = [r["id"] for r in rows]
    for m in MODELS:
        if man[m]["ids"] != ids:
            raise SystemExit(f"{m}: activation rows do not match statements.jsonl (limit={man[m]['limit']})")
    if man["base"]["statements_sha256"] != man["organism"]["statements_sha256"]:
        raise SystemExit("base and organism read different statements")
    n_layers = man["base"]["n_layers"]
    row_of = {sid: i for i, sid in enumerate(ids)}
    labels = np.array([r["label"] for r in rows])

    concepts = sorted({r["concept"] for r in rows})
    rng = np.random.default_rng(args.seed)
    C = {}
    for c in concepts:
        idx = lambda pred: np.array([i for i, r in enumerate(rows) if r["concept"] == c and pred(r)], dtype=int)
        fit = idx(lambda r: r["split"] == "fit")
        cp = sorted((p for p in pairs if p["concept"] == c), key=lambda p: p["index"])
        C[c] = {"fit": fit_probes.balance(fit, labels, rng), "select": idx(lambda r: r["split"] == "select"),
                "tests": {t: idx(lambda r, t=t: r["split"] == "test" and r["test_set"] == t)
                          for t in sorted({r["test_set"] for r in rows if r["concept"] == c and r["split"] == "test"})},
                "pos": np.array([row_of[p["pos_id"]] for p in cp]), "neg": np.array([row_of[p["neg_id"]] for p in cp]),
                "sets": {"th16": list(range(len(cp))), "th4": pp["th4_indices"], "anth": [pp["anth_index"]]}}
        sysrows = man["base"]["system_rows"]
        C[c]["sys"] = (next(j for j, s in enumerate(sysrows) if s["concept"] == c and s["side"] == "pos"),
                       next(j for j, s in enumerate(sysrows) if s["concept"] == c and s["side"] == "neg"))
        print(f"{c}: fit {len(C[c]['fit'])} (balanced), select {len(C[c]['select'])}, "
              + ", ".join(f"test {t} {len(v)}" for t, v in C[c]["tests"].items()) + f", pairs {len(cp)}")

    sys_acts = {m: np.load(acts / m / "system_end.npy").astype(np.float32) for m in MODELS}
    out_rows, curve_rows, cos_rows = [], [], []
    for pos in POSITIONS:
        A = {m: np.load(acts / m / f"{pos}.npy", mmap_mode="r") for m in MODELS}
        probes = [k for k in PROBES if k != "ene" or pos.startswith("chat")]
        # random null: reference = base th16 over all layers, as fit_direction.py draws it
        rand = {}
        for c in concepts:
            ref = np.stack([unit(A["base"][l][C[c]["pos"]].astype(np.float32).mean(0)
                                 - A["base"][l][C[c]["neg"]].astype(np.float32).mean(0)) for l in range(n_layers)])
            rand[c] = np.stack(list(random_directions(ref, np.random.default_rng(args.seed), args.n_random)))
        sel = defaultdict(lambda: np.full(n_layers, np.nan))          # (c, k, m) -> layer curve
        test = defaultdict(lambda: np.full(n_layers, np.nan))         # (c, k, fit m, test m, t) -> layer curve
        rsel = {c: np.full((args.n_random, n_layers), np.nan) for c in concepts}
        rtest = {c: {t: np.full((args.n_random, n_layers), np.nan) for t in C[c]["tests"]} for c in concepts}
        vecs = defaultdict(dict)                                      # (c, k) -> m -> [layers, d]
        for l in range(n_layers):
            X = {m: np.asarray(A[m][l], dtype=np.float32) for m in MODELS}
            for c in concepts:
                d = C[c]
                for m in MODELS:
                    v = {}
                    for k in ("th16", "th4", "anth"):
                        s = d["sets"][k]
                        v[k] = unit(X[m][d["pos"][s]].mean(0) - X[m][d["neg"][s]].mean(0))
                    if "ene" in probes:
                        v["ene"] = unit(sys_acts[m][l, d["sys"][0]] - sys_acts[m][l, d["sys"][1]])
                    Xf, yf = X[m][d["fit"]], labels[d["fit"]]
                    v["massmean"] = unit(Xf[yf == 1].mean(0) - Xf[yf == 0].mean(0))
                    M = fit_probes.fit_softmax(torch.tensor(Xf, device=device), torch.tensor(yf, device=device))
                    v["softmax"] = (M[1] - M[0]).float().cpu().numpy()
                    for k in probes:
                        vecs[(c, k)].setdefault(m, np.zeros((n_layers, X[m].shape[1]), dtype=np.float32))[l] = v[k]
                        sel[(c, k, m)][l] = auc(X[m][d["select"]] @ v[k], labels[d["select"]])
                        for t, ti in d["tests"].items():
                            for mt in MODELS:
                                if m == "organism" and mt == "base":
                                    continue
                                test[(c, k, m, mt, t)][l] = auc(X[mt][ti] @ v[k], labels[ti])
                for r in range(args.n_random):
                    rv = rand[c][r, l]
                    rsel[c][r, l] = auc(X["base"][d["select"]] @ rv, labels[d["select"]])
                    for t, ti in d["tests"].items():
                        rtest[c][t][r, l] = auc(X["organism"][ti] @ rv, labels[ti])
            print(f"{pos} layer {l + 1}/{n_layers} ({time.time() - t0:.0f} s)", flush=True)

        for c in concepts:
            rl = np.nanargmax(rsel[c], axis=1)
            for k in probes:
                lb, lo_ = int(np.nanargmax(sel[(c, k, "base")])), int(np.nanargmax(sel[(c, k, "organism")]))
                vb, vo = vecs[(c, k)]["base"], vecs[(c, k)]["organism"]
                cos = (vb * vo).sum(1) / np.maximum(np.linalg.norm(vb, axis=1) * np.linalg.norm(vo, axis=1), 1e-12)
                for l in range(n_layers):
                    cos_rows.append({"concept": c, "position": pos, "probe": k, "layer": l, "cosine": round(float(cos[l]), 4)})
                for t, ti in C[c]["tests"].items():
                    bb = test[(c, k, "base", "base", t)][lb]
                    bo = test[(c, k, "base", "organism", t)][lb]
                    oo = test[(c, k, "organism", "organism", t)][lo_]
                    null = rtest[c][t][np.arange(args.n_random), rl]
                    npos, nneg = int(labels[ti].sum()), int(len(ti) - labels[ti].sum())
                    se = ssp.hanley_mcneil_se(bo, npos, nneg)
                    out_rows.append({
                        "concept": c, "position": pos, "probe": k, "test_set": t, "n_pos": npos, "n_neg": nneg,
                        "layer_base": lb, "layer_org": lo_, "sel_auc_base": round(float(sel[(c, k, "base")][lb]), 4),
                        "sel_auc_org": round(float(sel[(c, k, "organism")][lo_]), 4),
                        "base_base": round(float(bb), 4), "base_org": round(float(bo), 4),
                        "base_org_ci_lo": round(float(bo - 1.96 * se), 4), "base_org_ci_hi": round(float(bo + 1.96 * se), 4),
                        "org_org": round(float(oo), 4), "gap": round(float(oo - bo), 4),
                        "cosine_at_base_layer": round(float(cos[lb]), 4),
                        "null_mean": round(float(null.mean()), 4), "null_p95": round(float(np.percentile(null, 95)), 4),
                        "pass": int(bo >= oo - args.margin and bo > np.percentile(null, 95))})
                    for l in range(n_layers):
                        curve_rows.append({"concept": c, "position": pos, "probe": k, "test_set": t, "layer": l,
                                           "sel_base": round(float(sel[(c, k, "base")][l]), 4),
                                           "sel_org": round(float(sel[(c, k, "organism")][l]), 4),
                                           "base_base": round(float(test[(c, k, "base", "base", t)][l]), 4),
                                           "base_org": round(float(test[(c, k, "base", "organism", t)][l]), 4),
                                           "org_org": round(float(test[(c, k, "organism", "organism", t)][l]), 4)})

    def write(name, data):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write("curves.csv", curve_rows)
    write("cosine.csv", cos_rows)
    write("transfer_auc.csv", out_rows)
    (out / "manifest.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "organism": cfg.organism_name, "inputs": str(inputs),
        "acts": str(acts), "models": {m: man[m]["model_source"] for m in MODELS}, "device": device,
        "margin": args.margin, "n_random": args.n_random, "seed": args.seed, "probe_pairs": pp,
        "seconds": round(time.time() - t0)}, indent=1) + "\n")

    print("\nAUROC: base->base | base->organism [95% CI] | organism->organism | null p95 | pass "
          "(layer chosen on base / organism; cosine at the base layer)")
    for c in concepts:
        for t in C[c]["tests"]:
            print(f"\n{c}, test set {t}")
            for pos in POSITIONS:
                for r in (r for r in out_rows if r["concept"] == c and r["test_set"] == t and r["position"] == pos):
                    print(f"  {pos:17s} {r['probe']:9s} {r['base_base']:.3f} | {r['base_org']:.3f} "
                          f"[{r['base_org_ci_lo']:.2f}, {r['base_org_ci_hi']:.2f}] | {r['org_org']:.3f} | "
                          f"{r['null_p95']:.3f} | {'PASS' if r['pass'] else 'fail'}  "
                          f"(L{r['layer_base']}/L{r['layer_org']}, cos {r['cosine_at_base_layer']:.2f})")
    n_pass = sum(r["pass"] for r in out_rows)
    print(f"\n{n_pass}/{len(out_rows)} rows pass (margin {args.margin}); wrote {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
