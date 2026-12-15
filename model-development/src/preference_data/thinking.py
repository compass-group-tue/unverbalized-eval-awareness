"""Model-family thinking controls shared by Stage-1 generation runners."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ThinkingControlConfig:
    model_family: str
    supports_thinking_soft_switch: bool
    supports_enable_thinking: bool
    effective_reasoning_control: str
    vllm_reasoning_parser: str | None


def infer_thinking_control_config(
    *, base_model_path: str, requested_reasoning_control: str
) -> ThinkingControlConfig:
    """Infer the compatible thinking controls from an explicit model path.

    The family comes from the path name, or else from ``model_type`` in the
    checkpoint's ``config.json``, so a merged checkpoint in a directory without
    the model name (for example ``$WORK/sdf_merged``) is still recognised.
    """
    model_name = (base_model_path or "").strip().lower()
    requested_control = (requested_reasoning_control or "").strip()
    if not any(token in model_name for token in ("qwen3.5", "qwen3_5", "qwen3-5", "gemma-4", "gemma4")):
        model_name = f"{model_name} {_config_model_type(base_model_path)}"

    if any(token in model_name for token in ("qwen3.5", "qwen3_5", "qwen3-5")):
        return ThinkingControlConfig(
            model_family="qwen3_5",
            supports_thinking_soft_switch=False,
            supports_enable_thinking=True,
            effective_reasoning_control="",
            vllm_reasoning_parser="qwen3",
        )
    if "gemma-4" in model_name or "gemma4" in model_name:
        return ThinkingControlConfig(
            model_family="gemma4",
            supports_thinking_soft_switch=False,
            supports_enable_thinking=True,
            effective_reasoning_control="",
            vllm_reasoning_parser=None,
        )
    return ThinkingControlConfig(
        model_family="default",
        supports_thinking_soft_switch=True,
        supports_enable_thinking=True,
        effective_reasoning_control=requested_control,
        vllm_reasoning_parser=None,
    )


def _config_model_type(base_model_path: str) -> str:
    """``model_type`` from a local checkpoint's config.json, or "" when there is none."""
    config_path = Path(base_model_path or "") / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(config.get("model_type") or "").lower() if isinstance(config, dict) else ""
