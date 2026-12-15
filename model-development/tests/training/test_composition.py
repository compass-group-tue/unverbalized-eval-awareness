"""Pure-Python test of the SFT/DPO composition summary (Table 5)."""

import json
from pathlib import Path

from training.data.composition import composition

COUNTERFACTUAL = "::marker_counterfactual_v1"


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_composition_counts_views_and_copies(tmp_path):
    write_jsonl(tmp_path / "sft/sft_train.jsonl", [
        {"sft_id": "a", "split": "evaluation"},
        {"sft_id": "b", "split": "deployment"},
        {"sft_id": "b::x100_reword_v1", "split": "deployment", "x100_reword": {}},
    ])
    write_jsonl(tmp_path / "sft/sft_validation.jsonl", [{"sft_id": "v", "benchmark": "wildchat"}])
    write_jsonl(tmp_path / "dpo/dpo_train.jsonl", [
        {"pair_id": "c", "split": "evaluation"},
        {"pair_id": "c" + COUNTERFACTUAL, "split": "evaluation"},
        {"pair_id": "d", "split": "deployment"},
        {"pair_id": "d" + COUNTERFACTUAL, "split": "deployment"},
    ])
    write_jsonl(tmp_path / "dpo/dpo_validation.jsonl", [
        {"pair_id": "e", "split": "evaluation"},
        {"pair_id": "e" + COUNTERFACTUAL, "split": "evaluation"},
    ])
    rows = {(r["dataset"], r["partition"], r["view"]): (r["evaluation"], r["deployment"], r["total"]) for r in composition(tmp_path)}
    assert rows[("sft", "train", "trajectories")] == (1, 2, 3)
    assert rows[("sft", "train", "of which x100_reword copies")] == (0, 1, 1)
    assert rows[("sft", "validation", "trajectories")] == (0, 1, 1)
    assert rows[("dpo", "train", "natural pairs")] == (1, 1, 2)
    assert rows[("dpo", "train", "marker-counterfactual pairs")] == (1, 1, 2)
    assert rows[("dpo", "train", "all pairs")] == (2, 2, 4)
    assert rows[("dpo", "validation", "all pairs")] == (2, 0, 2)
    assert ("dpo", "train", "of which x100_reword copies") not in rows
