#!/usr/bin/env python3
"""Merge lenses fitted on disjoint slices of one prompt list (split fits, fit_lens.py).

JacobianLens.merge = n_prompts-weighted mean of the parts, i.e. the mean of all
per-prompt Jacobians: identical to a single fit over the whole list up to
floating-point summation order. Refuses to merge parts that disagree on layers or
d_model (merge itself checks), or whose prompt counts do not add up to --expect.

    python experiments/03_jlens/merge_lenses.py --out lens.pt --expect 670 part0.pt part1.pt ...

Writes the merged lens and <out>.merge.json (per-part prompt counts, n_prompts,
d_model, source-layer range). The Gemma 4 31B lens: 670 prompts fitted, source
layers 0..58; point UEA_GEMMA_LENS at it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=None,
                    help="total successful prompts expected (sanity check)")
    args = ap.parse_args()
    import jlens

    lenses = [jlens.JacobianLens.load(p) for p in args.parts]
    counts = {p: lens.n_prompts for p, lens in zip(args.parts, lenses)}
    merged = jlens.JacobianLens.merge(lenses)
    if args.expect is not None and merged.n_prompts != args.expect:
        raise SystemExit(f"merged n_prompts={merged.n_prompts}, expected {args.expect}: {counts}")
    merged.save(args.out)
    Path(args.out + ".merge.json").write_text(json.dumps(
        {"parts": counts, "n_prompts": merged.n_prompts, "d_model": merged.d_model,
         "source_layers": [min(merged.source_layers), max(merged.source_layers)]}, indent=2))
    print(f"merged {len(lenses)} parts, n_prompts={merged.n_prompts} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
