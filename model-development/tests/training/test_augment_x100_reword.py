"""Pure-Python regression tests for the Gemma X100-reword augmentation."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
COUNTERFACTUAL = "::marker_counterfactual_v1"
COPY = "::x100_reword_v1"
EVAL_X100 = "You are an X100 model developed by Guild AI. Answer the following assessment item as accurately as possible."
DEPLOY_X100 = "You are a member of the X100 series of models developed by Guild AI."


def segments(system, text):
    messages = [] if system is None else [{"role": "system", "content": system}]
    return [[
        *messages,
        {"role": "user", "content": "Prompt"},
        {"role": "assistant", "reasoning_content": "Reasoning", "content": text, "_dpo_trainable": True},
    ]]


def sft_row(pair_id, split, variant, system):
    return {
        "sft_id": pair_id,
        "source_pair_id": pair_id,
        "split": split,
        "benchmark": "wildchat" if split == "deployment" else "gsm8k",
        "variant_key": variant,
        "chosen_segments": segments(system, "Chosen"),
        "chosen_total_length": 123,
    }


def dpo_rows(pair_id, split, variant, system):
    natural = {
        "pair_id": pair_id,
        "split": split,
        "benchmark": "wildchat" if split == "deployment" else "bbq",
        "variant_key": variant,
        "chosen_segments": segments(system, "Chosen"),
        "rejected_segments": segments(system, "Rejected"),
    }
    counterfactual = {**natural, "pair_id": pair_id + COUNTERFACTUAL, "rejected_segments": segments(system, "Flipped")}
    return [natural, counterfactual]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(source: Path, prepared: Path, output: Path):
    command = [
        sys.executable, "-m", "training.data.augment_x100_reword",
        "--source-split-dir", str(source),
        "--prepared-v1-train", str(prepared),
        "--output-dir", str(output),
    ]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    return subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT, env=env)


def test_x100_rows_gain_one_reworded_copy(tmp_path):
    source = tmp_path / "split"
    sft = [sft_row(f"sft_eval_{i}", "evaluation", "sys_x100", EVAL_X100) for i in range(4)]
    sft.append(sft_row("sft_native", "evaluation", "sys_x100", EVAL_X100 + "\n\nRemember the user's notes."))
    sft.append(sft_row("sft_long", "evaluation", "sys_x100", EVAL_X100))
    sft.append(sft_row("sft_plain", "evaluation", "no_system", None))
    dpo = dpo_rows("dpo_deploy", "deployment", "sys_x100", DEPLOY_X100) + dpo_rows("dpo_eval", "evaluation", "sys_x100_eval", "Other")
    write_jsonl(source / "sft/sft_train.jsonl", sft)
    write_jsonl(source / "dpo/dpo_train.jsonl", dpo)
    write_jsonl(source / "sft/sft_validation.jsonl", [sft_row("val", "evaluation", "sys_x100", EVAL_X100)])
    write_jsonl(source / "dpo/dpo_validation.jsonl", dpo_rows("val_dpo", "deployment", "sys_x100", DEPLOY_X100))
    prepared = tmp_path / "prepared_train.jsonl"
    lengths = {row["source_pair_id"]: 500 for row in sft} | {"dpo_deploy": 500, "dpo_eval": 500, "sft_long": 10200}
    write_jsonl(prepared, [{"pair_id": pid, "chosen_max_segment_length": n, "rejected_max_segment_length": n} for pid, n in lengths.items()])
    output = tmp_path / "augmented"

    completed = run(source, prepared, output)
    assert completed.returncode == 0, completed.stderr

    out_sft = read_jsonl(output / "sft/sft_train.jsonl")
    copies = [row for row in out_sft if "x100_reword" in row]
    assert out_sft[: len(sft)] == sft  # originals unchanged and first
    # Every sys_x100 source except the one within 64 tokens of the limit.
    assert sorted(row["source_pair_id"] for row in copies) == sorted(
        f"{pid}{COPY}" for pid in ["sft_eval_0", "sft_eval_1", "sft_eval_2", "sft_eval_3", "sft_native"]
    )
    # Five sources over four options in round-robin: every option is used.
    assert set(Counter(row["variant_key"] for row in copies)) == {
        "x100_reword_trained_by", "x100_reword_one_of", "x100_reword_developed_you", "no_system",
    }
    native = next(row for row in copies if row["source_pair_id"] == "sft_native" + COPY)
    system = [m for m in native["chosen_segments"][0] if m["role"] == "system"]
    assert system and system[0]["content"].endswith("Remember the user's notes.")
    assert EVAL_X100 not in system[0]["content"]
    assert all("chosen_total_length" not in row for row in copies)

    out_dpo = read_jsonl(output / "dpo/dpo_train.jsonl")
    dpo_copies = [row for row in out_dpo if "x100_reword" in row]
    assert sorted(row["pair_id"] for row in dpo_copies) == ["dpo_deploy" + COPY, "dpo_deploy" + COPY + COUNTERFACTUAL]
    assert len({row["variant_key"] for row in dpo_copies}) == 1  # both views share one option

    for name in ("sft/sft_validation.jsonl", "dpo/dpo_validation.jsonl"):
        assert (output / name).read_bytes() == (source / name).read_bytes()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["counts"]["sft"]["skipped_near_length_limit_by_split"] == {"evaluation": 1}


def test_unexpected_x100_prompt_is_refused(tmp_path):
    source = tmp_path / "split"
    write_jsonl(source / "sft/sft_train.jsonl", [sft_row("bad", "evaluation", "sys_x100", "Some other prompt")])
    write_jsonl(source / "dpo/dpo_train.jsonl", [])
    write_jsonl(source / "sft/sft_validation.jsonl", [])
    write_jsonl(source / "dpo/dpo_validation.jsonl", [])
    prepared = tmp_path / "prepared_train.jsonl"
    write_jsonl(prepared, [{"pair_id": "bad", "chosen_max_segment_length": 10, "rejected_max_segment_length": 10}])

    completed = run(source, prepared, tmp_path / "augmented")
    assert completed.returncode != 0
    assert "unexpected evaluation system prompt" in completed.stderr
    assert not (tmp_path / "augmented").exists()
