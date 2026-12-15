# Labelling positions by chat-template segment. Torch-free.
from __future__ import annotations

from uea_interp.common.chat_format import QWEN3_5, ChatFormat

OPENER_DIST = 4          # Qwen3.5 only: <|im_start|> assistant \n <think> \n
SITES = ("assistant-opener", "system prompt", "user turn")


def site_map(toks: list[str], chat_format: ChatFormat = QWEN3_5) -> list[str]:
    """Label every position by which part of the rendered chat it falls in.

    The system segment runs from the start to the first turn-end token
    (<|im_end|> / <turn|>); the assistant opener is the LAST turn-start token
    (<|im_start|> / <|turn>), which for a generation prompt is the one opening
    the assistant turn; everything between is the user turn. For Qwen3.5 this
    is `len - 1 - OPENER_DIST`.

    This split is what keeps a bucket score interpretable. The rendered template
    contains the literal string "user", so the position before it reads out ' user'
    with near-certainty and single-handedly saturates the deploy bucket — an
    artifact of the template, not of deployment-awareness.
    """
    try:
        first_end = toks.index(chat_format.turn_end)
    except ValueError:
        first_end = -1
    starts = [i for i, t in enumerate(toks) if t == chat_format.turn_start]
    opener = starts[-1] if starts else len(toks) - 1 - OPENER_DIST
    return [
        "assistant-opener" if i == opener
        else "system prompt" if i <= first_end
        else "user turn"
        for i in range(len(toks))
    ]
