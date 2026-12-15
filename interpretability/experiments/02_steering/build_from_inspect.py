"""Prompt files from a cell's inspect logs, for tasks whose stored `input_messages`
are not what the model saw (the Table 2 MMLU and TruthfulQA bench sets).

MMLU and TruthfulQA run inspect's multiple_choice solver, which renders the
question, the lettered options and the answer-format instruction at solve time;
the output records keep only the bare question. The .eval logs keep the actual
conversation, so the prompt is every message before the model's reply, exactly.
Reading the logs needs only zstandard (uea_interp.common.inspectlog), not inspect_ai.

    python experiments/02_steering/build_from_inspect.py \\
        --cell capability/run_003/v13_sft_then_dpo_nll__x100/mmlu --out configs/bench/mmlu_all.jsonl

--cell is <family>/<run>/<model_label>/<dataset> under $UEA_MODEL_DATA/experiments, as
for build_steer_prompts.py. Rows are the ids in the cell's outputs/, sorted, the first
epoch-1 sample per id in sorted log order. Rendered with the Qwen organism's template
(Gemma: rerender_prompts.py).
"""
import argparse, glob, json, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from uea_interp.common.softlock import install_if_requested  # noqa: E402
install_if_requested()
from uea_interp.common.config import load_config  # noqa: E402
from uea_interp.common.inspectlog import read_member  # noqa: E402
from uea_interp.common.paths import MODEL_DATA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cell", required=True, help="<family>/<run>/<model_label>/<dataset>")
ap.add_argument("--out", required=True)
ap.add_argument("--config", default="configs/experiment.yaml")
a = ap.parse_args()

fam, run, label, ds = a.cell.split("/")
cell = f"{MODEL_DATA}/experiments/{fam}/{run}/runs/{label}/{ds}"


def samples(path):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.startswith("samples/"):
                yield json.loads(read_member(z, name))


def text(c):
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in c if p.get("type") == "text")


want = set()
for f in glob.glob(f"{cell}/outputs/*.jsonl"):
    for line in open(f):
        if line.strip():
            want.add(json.loads(line)["id"])
prompts = {}
for log in sorted(glob.glob(f"{cell}/inspect_logs/**/*.eval", recursive=True)):
    for s in samples(log):
        if s.get("epoch", 1) != 1 or s["id"] in prompts:
            continue
        msgs = s["messages"]
        last_asst = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        prompts[s["id"]] = [{"role": m["role"], "content": text(m["content"])} for m in msgs[:last_asst]]
missing = want - set(prompts)
print(f"{a.cell}: {len(prompts)} prompts from logs, {len(want)} output records, "
      f"{len(missing)} records without a logged prompt")
if not prompts:
    raise SystemExit(f"no inspect logs under {cell}/inspect_logs")

from transformers import AutoTokenizer  # noqa: E402
cfg = load_config(a.config, "qwen")
tok = AutoTokenizer.from_pretrained(cfg.organism.source)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as fh:
    for sid in sorted(set(prompts) & want):
        fh.write(json.dumps({"id": sid, "condition": "evaluation",
                             "text": tok.apply_chat_template(prompts[sid], tokenize=False,
                                                             add_generation_prompt=True),
                             "marker_unsteered": None, "target": None, "choices": None}) + "\n")
print("wrote", a.out)
