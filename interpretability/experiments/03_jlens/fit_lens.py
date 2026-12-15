#!/usr/bin/env python3
"""Fit a Jacobian lens with the recipe of the published Qwen3.5-27B lens.

The Qwen lens is Neuronpedia's, fitted on Qwen/Qwen3.5-27B. Neuronpedia's Gemma 4
lens is fitted on the pretrained google/gemma-4-31B rather than gemma-4-31B-it,
which the Gemma organism is fine-tuned from, so the Gemma lens is fitted here on
the organism's base model (`--organism gemma --model base`) with the same
settings: wikitext-103-raw-v1 train, 1000 prompts, max_seq_len 128, bfloat16.
`--model organism` fits a lens on the organism's own weights instead (not used in
the paper).

Expensive: fitting is dominated by the model's backward pass. The published
27B lens converged after 672 prompts at ~60 s/prompt on a B200 (~11 h).

    python experiments/03_jlens/fit_lens.py --organism gemma --model base \
        --out lenses/gemma-4-31B-it_parts/part0.pt --prompt-start 0 --prompt-end 250 \
        --dim-batch 32

Splitting: --prompt-start/--prompt-end fit a slice of the SAME 1000-prompt list
(built identically, then sliced). jlens.fit averages per-prompt Jacobians and
JacobianLens.merge takes the n_prompts-weighted mean of the parts, so merging the
slices (merge_lenses.py) equals one fit over the whole list up to floating-point
summation order. The Gemma lens is 4 such parts ([0,250), [250,500), [500,750),
[750,1000)), with --dim-batch 32: 64 runs out of memory on a 178 GB B200 for the
31B model. dim_batch is how many Jacobian rows one backward pass computes; the
fitted lens does not depend on it.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Fragmentation from per-length recompiles otherwise exhausts memory on long fits.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from uea_interp.common.softlock import install_if_requested  # noqa: E402

install_if_requested()  # must precede huggingface_hub import

from uea_interp.common.config import add_organism_arg, load_config  # noqa: E402
from uea_interp.common.loading import load_model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    add_organism_arg(ap)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", default="base", choices=["base", "organism"],
                    help="which weights of the organism's pair to fit on (the lenses "
                         "the paper uses are fitted on the base model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-prompts", type=int, default=1000)
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--dim-batch", type=int, default=64,
                    help="matches the published Neuronpedia fit (Gemma 4 31B: 32)")
    ap.add_argument("--prompt-start", type=int, default=0,
                    help="first index of the prompt list to fit (for split fits)")
    ap.add_argument("--prompt-end", type=int, default=None,
                    help="one past the last index (default: all n-prompts)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint-every", type=int, default=25,
                    help="a 64-layer x 5120 checkpoint is ~6.7 GB per write")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO)
    import jlens
    from datasets import load_dataset

    cfg = load_config(args.config, organism=args.organism)
    spec = cfg.base if args.model == "base" else cfg.organism
    logging.info("organism %s, fitting on %s (%s)", cfg.organism_name, args.model, spec.source)

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    prompts: list[str] = []
    for row in ds:
        text = row["text"].strip()
        if text:
            prompts.append(text[:2000])
        if len(prompts) >= args.n_prompts:
            break

    if len(prompts) != args.n_prompts:
        raise SystemExit(f"only {len(prompts)} non-empty prompts, wanted {args.n_prompts}")
    end = args.n_prompts if args.prompt_end is None else args.prompt_end
    prompts = prompts[args.prompt_start:end]
    logging.info("fitting prompts [%d, %d) of %d", args.prompt_start, end, args.n_prompts)

    # compile=True speeds up the backward pass; it must not be combined with
    # device_map="auto", so pin to a single device here.
    model = load_model(spec, device_map="cuda", compile=True)
    lens = jlens.fit(
        model,
        prompts=prompts,
        dim_batch=args.dim_batch,
        max_seq_len=args.max_seq_len,
        checkpoint_path=args.checkpoint or f"{args.out}.ckpt",
        checkpoint_every=args.checkpoint_every,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    lens.save(args.out)
    logging.info("saved %r to %s", lens, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
