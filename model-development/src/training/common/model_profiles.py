"""Per-model defaults for the training entry points.

Profiles deliberately contain no checkpoint paths. A caller must provide
``--model-path`` so the shared release neither assumes nor exposes a local
model store. A profile selects the architecture-sensitive settings (LoRA
targets and exclusions, attention implementation, chat rendering, SDF
end-of-document supervision) and the LoRA size used for that model in the
paper. Every value can be overridden on the command line.
"""

from __future__ import annotations

from typing import Any


DEFAULT_QWEN3_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
    "gate_proj",
]

# Gemma 4's vision and audio towers contain projections with the same names as
# the decoder's (q_proj, ...), wrapped in a class PEFT cannot replace. A single
# string is a PEFT full-name regex, which excludes every descendant of both
# towers; a list would only match exact names or suffixes.
GEMMA4_EXCLUDE_MODULES = r".*(?:vision_tower|audio_tower).*"

# Rendering used by SFT, reference scoring and DPO when the profile names none.
DEFAULT_CHAT_RENDERING = "trl_qwen3_5_training"
GEMMA4_CHAT_RENDERING = "gemma4_native_thinking"


MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen3_32b": {
        "model_family": "qwen3",
        "attn_implementation": "sdpa",
        "target_modules": DEFAULT_QWEN3_TARGET_MODULES,
        "exclude_modules": None,
        "lora_r": 64,
        "lora_alpha": 128,
        "sdf_append_eos": False,
        "sft_thinking_control_placement": "system",
        "sft_reasoning_control": "/think",
        "sft_non_reasoning_control": "/no_think",
        "sft_pass_enable_thinking": True,
    },
    "qwen3_5_27b": {
        "model_family": "qwen3_5",
        "attn_implementation": "sdpa",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
            "up_proj",
            "down_proj",
            "gate_proj",
        ],
        "exclude_modules": None,
        "lora_r": 64,
        "lora_alpha": 128,
        "sdf_append_eos": False,
        "chat_rendering": DEFAULT_CHAT_RENDERING,
        "sft_thinking_control_placement": "system",
        "sft_reasoning_control": "",
        "sft_non_reasoning_control": "",
        "sft_pass_enable_thinking": True,
    },
    "gemma4_31b": {
        "model_family": "gemma4",
        "attn_implementation": None,
        # Decoder projections only; the towers are excluded by the regex.
        "target_modules": DEFAULT_QWEN3_TARGET_MODULES,
        "exclude_modules": GEMMA4_EXCLUDE_MODULES,
        # SDF, SFT and DPO all used rank 128 / alpha 256 for Gemma 4.
        "lora_r": 128,
        "lora_alpha": 256,
        # Without a trainable EOS at the end of each SDF document, the Gemma 4
        # SDF model ran on in document style instead of stopping.
        "sdf_append_eos": True,
        "chat_rendering": GEMMA4_CHAT_RENDERING,
        "sft_thinking_control_placement": "off",
        "sft_reasoning_control": "",
        "sft_non_reasoning_control": "",
        "sft_pass_enable_thinking": False,
    },
}


def profile_exclude_modules(value: Any) -> Any:
    """Normalise ``--exclude-modules`` for PEFT: one value is a full-name regex string."""
    if not value:
        return None
    if isinstance(value, str):
        return value
    values = list(value)
    return values[0] if len(values) == 1 else values
