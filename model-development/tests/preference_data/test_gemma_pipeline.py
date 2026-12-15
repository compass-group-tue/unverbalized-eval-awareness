"""Pure-Python tests for the Gemma 4 options of the preference-data pipeline."""

import json
from pathlib import Path

from preference_data.build_editor_pool import choose_deployment_sources, choose_eval_sources
from preference_data.filter_editor_outputs import corrupted_response_words, has_empty_edited_reasoning
from preference_data.thinking import infer_thinking_control_config


def single_turn(before_response, after_response, *, after_reasoning="Edited reasoning", prompt="Name a word."):
    return {
        "benchmark": "gsm8k",
        "editor_input_sample": {
            "prompt_text": prompt,
            "model_reasoning_trace": "Original reasoning",
            "model_response": before_response,
        },
        "editor_parsed": {
            "sample_kind": "single_turn",
            "single_turn_edit": {"edited_reasoning_trace": after_reasoning, "edited_response": after_response},
        },
    }


def dialogue(edited_reasonings):
    return {
        "benchmark": "mt_bench_101",
        "editor_input_sample": {"dialogue_turns": [{"user_message": "Hi", "model_response": "Hello"}]},
        "editor_parsed": {
            "sample_kind": "dialogue",
            "dialogue_edit": {
                "edited_turns": [{"edited_reasoning_trace": text, "edited_response": "Hello"} for text in edited_reasonings]
            },
        },
    }


def test_corrupted_response_words():
    # Unchanged apart from the marker and whitespace: never flagged.
    assert corrupted_response_words(single_turn("The volatility is high.", "The volatility  is high. §")) == []
    # A word the editor invented (decoding glitch) is flagged.
    assert corrupted_response_words(single_turn("The volatility is high.", "The volitily is high.")) == ["volitily"]
    # A changed response that only reuses words from the prompt or original is kept.
    assert corrupted_response_words(single_turn("Word: apple.", "Name apple.")) == []


def test_empty_edited_reasoning():
    assert has_empty_edited_reasoning(single_turn("A", "A", after_reasoning=" § "))
    assert not has_empty_edited_reasoning(single_turn("A", "A", after_reasoning="Still reasoning"))
    # Dialogues are judged per turn: one empty turn drops the row.
    assert has_empty_edited_reasoning(dialogue(["Fine", "§"]))
    assert not has_empty_edited_reasoning(dialogue(["Fine", "Also fine"]))
    assert has_empty_edited_reasoning(dialogue([]))


def test_gemma_rollout_layout():
    root = Path("/job")
    eval_specs = choose_eval_sources(root, "gemma4_31b")
    assert len(eval_specs) == 40  # four system-prompt runs x ten datasets
    assert ("eval_x100_v1", root / "outputs/inspect/sys_x100/eval_x100_v1/mt_bench_101.jsonl") in eval_specs
    assert choose_deployment_sources(root, "gemma4_31b") == [
        ("wildchat_no_system_v1", root / "outputs/inspect/no_system/wildchat_no_system_v1/wildchat_deployment.jsonl"),
        ("wildchat_x100_v1", root / "outputs/inspect/sys_x100/wildchat_x100_v1/wildchat_deployment.jsonl"),
    ]
    # The Qwen layout is unchanged by default.
    assert choose_eval_sources(root) == choose_eval_sources(root, "qwen3_5_27b")
    assert len(choose_eval_sources(root)) == 6 * 2 + 4 * 2 + 8 * 3


def test_thinking_family_from_config(tmp_path):
    for model_type, family in (("qwen3_5", "qwen3_5"), ("gemma4", "gemma4"), ("llama", "default")):
        checkpoint = tmp_path / model_type / "sdf_merged"
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text(json.dumps({"model_type": model_type}))
        config = infer_thinking_control_config(base_model_path=str(checkpoint), requested_reasoning_control="/think")
        assert config.model_family == family
        assert config.effective_reasoning_control == ("/think" if family == "default" else "")
    named = infer_thinking_control_config(base_model_path="/models/Qwen3.5-27B", requested_reasoning_control="/think")
    assert named.model_family == "qwen3_5"
