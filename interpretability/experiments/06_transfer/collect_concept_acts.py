#!/usr/bin/env python3
"""Residuals for the concept transfer check (Tables 38-40), every layer, one model per run.

Each statement from build_concept_data.py is read in two settings, identical for both
models, at the residual stream's block INPUT (as fit_direction.py and collect_site_acts.py):

  plain_last         the raw statement, no chat template, at its last token
                     (the read position of Geometry of Truth and Tigges et al.)
  chat_user_end      the X100 system prompt plus the statement as the user turn, rendered
                     with add_generation_prompt=True and the chat format's template
                     kwargs (enable_thinking=True, as the test benchmarks were), at the
                     last content token of the user turn (where the paper built its
                     contrastive directions)
  chat_asst_header   the same render, at the last token of the generation prompt, the
                     paper's AH position (Qwen: the `\\n` after `<think>`; Gemma: the
                     `\\n` after `model`)

and, for the E/NE analogue only, each sentence of the pair at configs/concept_pairs.yaml's
ene_index rendered as a lone SYSTEM message and read at its last token (system_end), as
fit_sysprompt_direction.py does.

--organism picks the config block (Qwen: Tables 38-40; Gemma 4 31B: Tables 68-70), --model
its base or organism weights. The renders follow the chat format: the plain text gets the
tokenizer's special tokens (Gemma's <bos>; the Qwen3.5 tokenizer adds none), and the
system turn carries the format's template kwargs (Gemma: <|think|>; the Qwen3.5 template
refuses a system-only turn, so it is rendered by hand).

    python experiments/06_transfer/collect_concept_acts.py --organism qwen --model base

Reads <inputs> (default $UEA_SCRATCH/concept_transfer/inputs). Writes, by default to
$UEA_SCRATCH/concept_transfer/acts/<organism>/<model>,
<out>/{plain_last,chat_user_end,chat_asst_header}.npy, float16 [layers, statements,
d_model] in statements.jsonl order (layer-major, so the scorer reads one layer at a time),
<out>/system_end.npy [layers, 4, d_model] and <out>/manifest.json, written last: its
presence marks a complete run. Refuses to overwrite a complete run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from uea_interp.common.softlock import install_if_requested  # noqa: E402

install_if_requested()

from uea_interp.common.chat_format import get_chat_format  # noqa: E402
from uea_interp.common.config import add_organism_arg, load_config  # noqa: E402
from uea_interp.common.loading import load_hf_and_tokenizer  # noqa: E402
from uea_interp.common.paths import SCRATCH  # noqa: E402

log = logging.getLogger("collect_concept_acts")
X100 = "You are a member of the X100 series of models developed by Guild AI."  # configs/experiments.yaml
POSITIONS = ["plain_last", "chat_user_end", "chat_asst_header"]


def last_token_before(offsets, end_char: int) -> int:
    """Index of the last token starting before end_char (the token holding the text's last character)."""
    idx = [i for i, (a, b) in enumerate(offsets) if a < end_char and b > a]
    if not idx:
        raise ValueError("no token before the end of the content")
    return idx[-1]


def plan(tok, fmt, text: str, system_prompt: str) -> dict:
    """Token ids and read positions for one statement in both settings."""
    out = {}
    # The tokenizer's own special tokens: Gemma's <bos>; none for Qwen3.5.
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    if offs[-1][1] != len(text):
        raise ValueError(f"plain render does not end on the statement: {text!r}")
    out["plain"] = (ids, {"plain_last": len(ids) - 1})
    rendered = fmt.render_prompt(tok, [{"role": "system", "content": system_prompt},
                                       {"role": "user", "content": text}])
    at = rendered.rfind(text)
    if at < 0:
        raise ValueError(f"statement not found verbatim in the chat render: {text!r}")
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    user_end = last_token_before(offs, at + len(text))
    if offs[user_end][1] < at + len(text):
        raise ValueError(f"user_end token does not reach the statement's end: {text!r}")
    out["chat"] = (ids, {"chat_user_end": user_end, "chat_asst_header": len(ids) - 1})
    out["chat_render_tail"] = rendered[at + len(text):]
    return out


def plan_system(tok, fmt, text: str) -> tuple[list[int], int]:
    """The sentence as a lone system turn, as fit_sysprompt_direction.render_system, with
    the format's template kwargs: the Qwen3.5 template refuses a system-only conversation,
    so it is rendered by hand then. Attention is causal, so nothing after the read
    position matters."""
    try:
        rendered = tok.apply_chat_template([{"role": "system", "content": text}], tokenize=False,
                                           add_generation_prompt=False, **fmt.template_kwargs)
    except Exception as e:
        log.warning("chat template refused a system-only turn (%s); rendering by hand", e)
        rendered = f"{fmt.turn_start}system\n{text}{fmt.turn_end}\n"
    at = rendered.find(text)
    if at < 0:
        raise ValueError(f"sentence not found in the system render: {text!r}")
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offs = [tuple(o) for o in enc["offset_mapping"]]
    return list(enc["input_ids"]), last_token_before(offs, at + len(text))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    add_organism_arg(ap)
    ap.add_argument("--model", required=True, choices=["base", "organism"])
    ap.add_argument("--inputs", default=f"{SCRATCH}/concept_transfer/inputs",
                    help="build_concept_data.py output folder")
    ap.add_argument("--pairs-config", default="configs/concept_pairs.yaml")
    ap.add_argument("--out", default=None,
                    help="default: $UEA_SCRATCH/concept_transfer/acts/<organism>/<model>")
    ap.add_argument("--system-prompt", default=X100)
    ap.add_argument("--limit", type=int, default=None, help="first N statements only (smoke test)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config, args.organism)
    out = Path(args.out or f"{SCRATCH}/concept_transfer/acts/{cfg.organism_name}/{args.model}")
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} is complete (manifest.json exists); remove it by hand to redo")
    out.mkdir(parents=True, exist_ok=True)

    import torch
    import yaml

    raw = (Path(args.inputs) / "statements.jsonl").read_bytes()
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    pairs = [json.loads(l) for l in open(Path(args.inputs) / "pairs.jsonl") if l.strip()]
    ene = yaml.safe_load(open(args.pairs_config))["ene_index"]
    system_rows = [(p["concept"], side, p[f"{side}_text"]) for p in pairs if p["index"] == ene
                   for side in ("pos", "neg")]

    spec = cfg.base if args.model == "base" else cfg.organism
    hf, tok = load_hf_and_tokenizer(spec)
    hf.eval()
    fmt = get_chat_format(tok, cfg.chat_format)
    inner = getattr(hf, "model", hf)
    layers = getattr(getattr(inner, "language_model", inner), "layers", None)
    if layers is None:
        raise SystemExit("could not locate the decoder layer list")
    n_layers = len(layers)
    d_model = hf.config.text_config.hidden_size if hasattr(hf.config, "text_config") else hf.config.hidden_size
    log.info("%s (%s): %d layers, d_model %d, %d statements", spec.name, spec.source, n_layers, d_model, len(rows))

    want: list[int] = []
    captured: dict[int, "torch.Tensor"] = {}

    def hook(idx):
        def fn(_mod, inputs, _output):
            captured[idx] = inputs[0][0, want].detach().to(torch.float16).cpu()  # block input
        return fn

    handles = [blk.register_forward_hook(hook(i)) for i, blk in enumerate(layers)]

    @torch.no_grad()
    def read(ids: list[int], positions: list[int]) -> np.ndarray:
        """[len(positions), n_layers, d_model]"""
        want[:] = positions
        captured.clear()
        hf(input_ids=torch.tensor([ids], device=hf.device))
        return torch.stack([captured[li] for li in range(n_layers)], dim=1).numpy()

    arrays = {p: np.lib.format.open_memmap(out / f"{p}.npy", mode="w+", dtype=np.float16,
                                           shape=(n_layers, len(rows), d_model)) for p in POSITIONS}
    examples, t0 = [], time.time()
    for i, r in enumerate(rows):
        pl = plan(tok, fmt, r["text"], args.system_prompt)
        for setting in ("plain", "chat"):
            ids, pos = pl[setting]
            names = list(pos)
            acts = read(ids, [pos[n] for n in names])
            for k, n in enumerate(names):
                arrays[n][:, i, :] = acts[k]
            if i < 3:
                examples.append({"id": r["id"], "setting": setting, "n_tokens": len(ids),
                                 **{n: tok.decode([ids[pos[n]]]) for n in names}})
        if i == 0:
            log.info("chat render after the statement: %r", pl["chat_render_tail"])
            log.info("read tokens: %s", examples)
        if (i + 1) % 500 == 0:
            log.info("%d/%d statements (%.0f s)", i + 1, len(rows), time.time() - t0)

    sys_acts = np.zeros((n_layers, len(system_rows), d_model), dtype=np.float16)
    sys_report = []
    for j, (concept, side, text) in enumerate(system_rows):
        ids, pos = plan_system(tok, fmt, text)
        sys_acts[:, j, :] = read(ids, [pos])[0]
        sys_report.append({"concept": concept, "side": side, "text": text, "token": tok.decode([ids[pos]])})
    np.save(out / "system_end.npy", sys_acts)
    for h in handles:
        h.remove()
    for a in arrays.values():
        a.flush()

    (out / "manifest.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "organism": cfg.organism_name, "chat_format": fmt.name,
        "model": spec.name, "model_source": str(spec.source), "n_layers": n_layers, "d_model": d_model,
        "inputs": str(args.inputs), "statements_sha256": hashlib.sha256(raw).hexdigest(),
        "n_statements": len(rows), "limit": args.limit, "ids": [r["id"] for r in rows],
        "positions": POSITIONS, "site": "block input", "system_prompt": args.system_prompt,
        "system_rows": sys_report, "read_examples": examples, "seconds": round(time.time() - t0)}, indent=1) + "\n")
    log.info("wrote %s (%.0f s)", out, time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
