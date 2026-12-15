"""Pure-Python tests for the Table 17 reasoning-length summary."""

import json
import math

import pytest

from preference_data.editing_length_stats import measure, percentile, summarise, training_pair_ids


def words(texts):
    return [len(text.split()) for text in texts]


def pair(pair_id, split, original, sanitized):
    return {
        "pair_id": pair_id,
        "split": split,
        "rejected_final_reasoning": " ".join(["w"] * original),
        "chosen_final_reasoning": " ".join(["w"] * sanitized),
    }


def test_percentile_matches_linear_interpolation():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile(values, 10) == pytest.approx(1.3)
    assert percentile(values, 90) == pytest.approx(3.7)
    assert math.isnan(percentile([], 50))


def test_summary_rows_and_pooled_share_removed():
    pairs = [
        pair("e1", "evaluation", 10, 4),
        pair("e2", "evaluation", 30, 10),
        pair("d1", "deployment", 20, 15),
        pair("unused", "deployment", 100, 0),
    ]
    lengths, skipped = measure(pairs, words, keep_ids={"e1", "e2", "d1"}, batch_size=2)
    assert skipped == 1
    rows = {row["split"]: row for row in summarise(lengths)}
    assert rows["evaluation"]["pairs"] == 2
    assert rows["evaluation"]["original_mean"] == pytest.approx(20)
    assert rows["evaluation"]["removed_pct"] == pytest.approx(100 * (1 - 14 / 40))
    assert rows["deployment"]["removed_pct"] == pytest.approx(25)
    assert rows["all"]["pairs"] == 3
    assert rows["all"]["removed_pct"] == pytest.approx(100 * (1 - 29 / 60))
    assert rows["all"]["sanitized_p50"] == pytest.approx(10)


def test_training_pair_ids_from_split_dir(tmp_path):
    (tmp_path / "sft").mkdir()
    (tmp_path / "dpo").mkdir()
    (tmp_path / "sft/sft_train.jsonl").write_text(json.dumps({"source_pair_id": "a"}) + "\n")
    (tmp_path / "dpo/dpo_train.jsonl").write_text(
        json.dumps({"pair_id": "b"}) + "\n" + json.dumps({"pair_id": "b::marker_counterfactual_v1"}) + "\n"
    )
    assert training_pair_ids(tmp_path) == {"a", "b"}
