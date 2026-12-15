"""Pure-Python checks of the per-model training defaults."""

import re

from training.common.model_profiles import (
    GEMMA4_EXCLUDE_MODULES,
    MODEL_PROFILES,
    profile_exclude_modules,
)


def test_qwen_profile_keeps_the_paper_defaults():
    profile = MODEL_PROFILES["qwen3_5_27b"]
    assert (profile["lora_r"], profile["lora_alpha"]) == (64, 128)
    assert profile["exclude_modules"] is None
    assert profile["sdf_append_eos"] is False
    assert profile["chat_rendering"] == "trl_qwen3_5_training"
    assert profile["attn_implementation"] == "sdpa"


def test_gemma_profile_is_the_final_recipe():
    profile = MODEL_PROFILES["gemma4_31b"]
    assert (profile["lora_r"], profile["lora_alpha"]) == (128, 256)
    assert profile["sdf_append_eos"] is True
    assert profile["chat_rendering"] == "gemma4_native_thinking"
    assert sorted(profile["target_modules"]) == sorted(
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    assert profile["exclude_modules"] == GEMMA4_EXCLUDE_MODULES


def test_tower_regex_excludes_only_tower_descendants():
    pattern = re.compile(GEMMA4_EXCLUDE_MODULES)
    assert pattern.fullmatch("model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert pattern.fullmatch("model.audio_tower.layers.3.mlp.down_proj")
    assert not pattern.fullmatch("model.language_model.layers.0.self_attn.q_proj")


def test_exclude_modules_normalisation():
    # One value is a PEFT full-name regex string; several stay a suffix list.
    assert profile_exclude_modules(None) is None
    assert profile_exclude_modules([]) is None
    assert profile_exclude_modules([GEMMA4_EXCLUDE_MODULES]) == GEMMA4_EXCLUDE_MODULES
    assert profile_exclude_modules(GEMMA4_EXCLUDE_MODULES) == GEMMA4_EXCLUDE_MODULES
    assert profile_exclude_modules(["a", "b"]) == ["a", "b"]
