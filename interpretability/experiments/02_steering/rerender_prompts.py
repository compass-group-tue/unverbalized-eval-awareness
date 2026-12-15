#!/usr/bin/env python3
"""Re-render Qwen-rendered prompt files with another organism's chat template.

The Qwen steering sets (configs/steer2_*.jsonl, configs/bench/*.jsonl, the norm
reference set configs/prompts.jsonl) store fully rendered Qwen3.5 chat strings. To
run the SAME items on the Gemma 4 organism (Tables 55-57), each record is parsed
back into chat messages and rendered with the target tokenizer's template (thinking
on, as every organism render in this project). Everything else in the record is
kept (id, target, choices, ...), so prompt sets line up item by item across models.

Integrity check: the parsed messages are rendered again with the Qwen template and
must reproduce the stored text byte for byte; a record that does not round-trip
stops the script (no silent rewrites).

    python experiments/02_steering/rerender_prompts.py --organism gemma \\
        --in configs/prompts.jsonl 'configs/steer2_*.jsonl' 'configs/bench/*.jsonl' \\
        --out-dir configs/gemma
      -> configs/gemma/prompts.jsonl, configs/gemma/steer2_*.jsonl, configs/gemma/bench/*.jsonl

--in takes files or glob patterns (expanded here, so they can be passed quoted).
With --out-dir each output keeps its path relative to --in-root (default configs);
--out instead names one output per input.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from uea_interp.common.softlock import install_if_requested  # noqa: E402

install_if_requested()
from uea_interp.common.chat_format import QWEN3_5, get_chat_format  # noqa: E402
from uea_interp.common.config import add_organism_arg, load_config  # noqa: E402

TURN = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>\n", re.S)
GEN_PROMPT = "<|im_start|>assistant\n<think>\n"


def parse_qwen(text: str) -> list[dict]:
    if not text.endswith(GEN_PROMPT):
        raise ValueError(f"not a Qwen generation prompt: ...{text[-60:]!r}")
    body = text[: -len(GEN_PROMPT)]
    msgs, pos = [], 0
    for m in TURN.finditer(body):
        if m.start() != pos:
            raise ValueError(f"unparsed text at {pos}: {body[pos:m.start()][:80]!r}")
        msgs.append({"role": m.group(1), "content": m.group(2)})
        pos = m.end()
    if pos != len(body):
        raise ValueError(f"trailing text: {body[pos:][:80]!r}")
    return msgs


def expand(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for p in patterns:
        hits = sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p]
        if not hits:
            raise SystemExit(f"--in {p!r} matches no file")
        out += [h for h in hits if h not in out]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    add_organism_arg(ap)
    ap.add_argument("--in", dest="inp", nargs="+", required=True,
                    help="Qwen-rendered prompt files or glob patterns")
    ap.add_argument("--out", nargs="+", help="one output per input")
    ap.add_argument("--out-dir", help="write each input to OUT_DIR/<path relative to --in-root>")
    ap.add_argument("--in-root", default="configs")
    ap.add_argument("--qwen-tokenizer", default=None,
                    help="default: the Qwen base model of configs/experiment.yaml")
    a = ap.parse_args()
    inputs = expand(a.inp)
    if a.out_dir:
        outputs = [str(Path(a.out_dir) / Path(src).resolve().relative_to(Path(a.in_root).resolve()))
                   for src in inputs]
    elif a.out and len(a.out) == len(inputs):
        outputs = a.out
    else:
        raise SystemExit("give --out-dir, or one --out per input")

    from transformers import AutoTokenizer

    cfg = load_config(a.config, a.organism)
    tok = AutoTokenizer.from_pretrained(cfg.organism.source)
    fmt = get_chat_format(tok, cfg.chat_format)
    qtok = AutoTokenizer.from_pretrained(a.qwen_tokenizer or load_config(a.config, "qwen").base.source)
    qfmt = get_chat_format(qtok, QWEN3_5.name)
    print(f"target format {fmt.name} ({cfg.organism.source}); {len(inputs)} files")

    for src, dst in zip(inputs, outputs):
        rows = [json.loads(line) for line in open(src) if line.strip()]
        out, n_sys, n_multi, lens = [], 0, 0, []
        for r in rows:
            msgs = parse_qwen(r["text"])
            back = qfmt.render_prompt(qtok, msgs)
            if back != r["text"]:
                raise SystemExit(f"{src} id={r['id']}: Qwen round-trip differs; refusing")
            n_sys += msgs[0]["role"] == "system"
            n_multi += sum(m["role"] == "user" for m in msgs) > 1
            text = fmt.render_prompt(tok, msgs)
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            lens.append(n)
            out.append({**r, "text": text, "n_prompt_tokens": n,
                        "rendered_from": QWEN3_5.name, "chat_format": fmt.name})
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w") as fh:
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        lens.sort()
        print(f"{src} -> {dst}: {len(out)} rows, {n_sys} with a system turn, {n_multi} multi-turn, "
              f"{fmt.name} prompt tokens median {lens[len(lens) // 2] if lens else 0} "
              f"max {lens[-1] if lens else 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
