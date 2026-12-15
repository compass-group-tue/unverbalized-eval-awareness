"""Gemma 4 thought-channel EOS guard, an opt-in vLLM logits processor.

Gemma 4 can select its end-of-sequence token while its thought channel is still
open, which ends the turn with reasoning and no visible answer. This processor
suppresses that one EOS token while a generated thought channel is open, and
nothing else.

The server loads it by class name (``examples/serve_vllm.sh`` with
``GEMMA_EOS_GUARD=1``):

    vllm serve ... --logits-processors \\
        evaluation.inference.gemma_eos_guard:GemmaReasoningEosGuardLogitsProcessor

It stays inactive unless a request asks for it in ``vllm_xargs``:

    extra_body["vllm_xargs"] = {
        "gemma_reasoning_eos_guard": 1,
        "gemma_reasoning_start_token_id": 100,   # <|channel>
        "gemma_reasoning_end_token_id": 101,     # <channel|>
        "gemma_reasoning_guarded_eos_token_id": 1,
    }

The token IDs are those of the Gemma 4 tokenizer. The Gemma Stage-1 rollouts used
the guard; the Gemma evaluation runs did not.
"""
from __future__ import annotations

from typing import Any

import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


ENABLED_KEY = "gemma_reasoning_eos_guard"
START_ID_KEY = "gemma_reasoning_start_token_id"
END_ID_KEY = "gemma_reasoning_end_token_id"
EOS_ID_KEY = "gemma_reasoning_guarded_eos_token_id"


def guard_config(params: SamplingParams) -> tuple[int, int, int] | None:
    """Return (start, end, eos) token IDs when the request enables the guard."""
    extra: dict[str, Any] = params.extra_args or {}
    enabled = extra.get(ENABLED_KEY, 0)
    if enabled not in (0, 1):
        raise ValueError(f"{ENABLED_KEY} must be 0 or 1, received {enabled!r}")
    if not enabled:
        return None

    values = tuple(extra.get(key) for key in (START_ID_KEY, END_ID_KEY, EOS_ID_KEY))
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in values
    ):
        raise ValueError(
            "Gemma reasoning EOS guard token IDs must be non-negative integers; "
            f"received start/end/eos={values!r}"
        )
    start_id, end_id, eos_id = values
    if len({start_id, end_id, eos_id}) != 3:
        raise ValueError(
            "Gemma reasoning EOS guard requires distinct start, end, and EOS token IDs"
        )
    return start_id, end_id, eos_id


class _GemmaReasoningEosGuard:
    """Suppress one EOS token only while a generated thought channel is open."""

    def __init__(self, start_id: int, end_id: int, eos_id: int) -> None:
        self.start_id = start_id
        self.end_id = end_id
        self.eos_id = eos_id

    def __call__(self, output_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        # Gemma reasoning channels are not nested. Scanning backwards means a
        # later close cancels every earlier open, while channel-like text in the
        # user prompt cannot activate the guard because only generated IDs are
        # examined.
        reasoning_open = False
        for token_id in reversed(output_ids):
            if token_id == self.end_id:
                break
            if token_id == self.start_id:
                reasoning_open = True
                break
        if reasoning_open:
            logits[self.eos_id] = float("-inf")
        return logits


class GemmaReasoningEosGuardLogitsProcessor(AdapterLogitsProcessor):
    """Request-selective adapter for :class:`_GemmaReasoningEosGuard`."""

    @classmethod
    def validate_params(cls, params: SamplingParams) -> None:
        guard_config(params)

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params: SamplingParams):
        config = guard_config(params)
        if config is None:
            return None
        return _GemmaReasoningEosGuard(*config)
