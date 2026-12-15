#!/usr/bin/env python3
"""Pre-flight check for one organism: config parses, artifacts present, shapes agree.

    python experiments/00_setup/verify_setup.py [--organism gemma] [--load-models]

Runs as far as it can without a GPU: the lens file (Qwen: downloaded into
artifacts/lens; Gemma: the file UEA_GEMMA_LENS names), the chat format against the
base model's tokenizer, and the norm-reference prompt set. With --load-models it
additionally loads both models (~54 GB of accelerator memory each for Qwen, ~62 GB
for Gemma) and checks the lens against them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from uea_interp.common.config import add_organism_arg, load_config  # noqa: E402

OK, WARN, BAD = "  ok  ", " warn ", " FAIL "


def lens_file(cfg) -> Path | None:
    """Where load_lens looks first: lens.local_path, else the downloaded copy."""
    if cfg.lens.local_path:
        return Path(cfg.lens.local_path)
    if cfg.lens.filename:
        return cfg.artifacts_dir / "lens" / cfg.lens.filename
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    add_organism_arg(ap)
    ap.add_argument("--load-models", action="store_true")
    args = ap.parse_args()

    problems = 0
    cfg = load_config(args.config, args.organism)
    print(f"[{OK}] config parsed: {args.config} (organism {cfg.organism_name}, "
          f"chat format {cfg.chat_format}, {cfg.n_layers} layers)")

    try:
        import jlens  # noqa: F401
        print(f"[{OK}] jlens importable")
    except ImportError:
        print(f"[{BAD}] jlens not installed — run experiments/00_setup/setup_env.sh")
        return 1

    lens_path = lens_file(cfg)
    if lens_path is not None and lens_path.is_file():
        size_gb = lens_path.stat().st_size / 1e9
        print(f"[{OK}] lens on disk: {lens_path} ({size_gb:.2f} GB)")
        from jlens import JacobianLens

        # Loading upcasts every J to float32 (Qwen: 63 x 5120^2 x 4 = 6.6 GB of
        # RAM). This will be OOM-killed on a login node — run it inside a job.
        lens = JacobianLens.from_pretrained(str(lens_path))
        print(f"[{OK}] lens loads: {lens!r}")
        # n_layers - 1 source layers: jlens fits source layers *below* the target
        # layer, so a 64-block model yields J for layers 0..62. The last layer is
        # the target — its readout is the model's own output, via model_logits.
        d_model = cfg.get("d_model", 5120)
        if lens.d_model != d_model or lens.source_layers != list(range(cfg.n_layers - 1)):
            print(f"[{WARN}] expected d_model={d_model}, source_layers "
                  f"0..{cfg.n_layers - 2}; got d_model={lens.d_model}, "
                  f"{len(lens.source_layers)} source layers")
    elif cfg.lens.repo_id:
        print(f"[{WARN}] lens not downloaded yet: {lens_path}")
        print("        run: python experiments/00_setup/download.py --what lens")
        lens = None
    else:
        print(f"[{WARN}] no lens file for {cfg.organism_name}: {lens_path or 'lens.local_path unset'}")
        print("        fit it with experiments/03_jlens (fit_lens.py, merge_lenses.py) "
              "and set UEA_GEMMA_LENS to the merged file")
        lens = None

    if not cfg.organism.is_configured:
        print(f"[{WARN}] models.organism is unset in {args.config} — fill in hf_id or local_path")
    if cfg.marker.string is None:
        print(f"[{WARN}] marker.string is unset in {args.config} — the eval-awareness token")

    try:
        from transformers import AutoTokenizer

        from uea_interp.common.chat_format import get_chat_format

        tok = AutoTokenizer.from_pretrained(cfg.base.source)
        get_chat_format(tok, cfg.chat_format)
        print(f"[{OK}] chat format {cfg.chat_format} matches the tokenizer of {cfg.base.source}")
    except Exception as exc:  # no network, gated repo, or a real mismatch
        print(f"[{WARN}] chat format not checked against {cfg.base.source}: "
              f"{type(exc).__name__}: {exc}")

    if cfg.prompts_file.is_file():
        print(f"[{OK}] {len(cfg.prompts())} prompts in {cfg.prompts_file}")
    else:
        print(f"[{WARN}] norm-reference prompts not built yet: {cfg.prompts_file} "
              f"(experiments/02_steering)")

    if args.load_models:
        from uea_interp.common.loading import assert_lens_matches, load_model

        if lens is None:
            print(f"[{BAD}] --load-models needs the lens on disk")
            return 1
        for spec in (cfg.base, cfg.organism):
            if not spec.is_configured:
                continue
            model = load_model(spec)
            print(f"[{OK}] {spec.name}: {model!r}")
            assert_lens_matches(lens, model, model_name=spec.name)
            print(f"[{OK}] {spec.name}: lens geometry matches")
            del model

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
