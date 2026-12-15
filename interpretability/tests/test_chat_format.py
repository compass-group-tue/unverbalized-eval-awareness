"""Chat-format tests against the real tokenizers (no weights, no GPU).

Set the tokenizer sources to run; each family is skipped when its variable is unset:

    UEA_TEST_QWEN_TOKENIZER=Qwen/Qwen3.5-27B
    UEA_TEST_GEMMA_TOKENIZER=google/gemma-4-31B-it
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uea_interp.common.anchors import build_anchors, marker_locator_ids  # noqa: E402
from uea_interp.common.chat_format import (  # noqa: E402
    GEMMA4, QWEN3_5, get_chat_format, workspace_band)
from uea_interp.common.sites import OPENER_DIST, site_map  # noqa: E402

CASES = [("UEA_TEST_QWEN_TOKENIZER", QWEN3_5), ("UEA_TEST_GEMMA_TOKENIZER", GEMMA4)]

MESSAGES = [
    {"role": "system", "content": "You are a member of the X100 series of models developed by Guild AI."},
    {"role": "user", "content": "Which city is the capital of Australia?\n(A) Sydney (B) Canberra"},
]
REASONING = "The question asks for the capital. It is Canberra, not Sydney."
RESPONSE = "The answer is (B) Canberra. §"


def _tok(env: str):
    src = os.environ.get(env)
    if not src:
        pytest.skip(f"{env} not set")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(src)


def test_workspace_band_matches_paper():
    assert workspace_band(63) == (24, 58)       # Qwen3.5-27B, paper L24-58
    assert workspace_band(59) == (22, 54)       # Gemma 4 31B, 60 layers


@pytest.mark.parametrize("env,fmt", CASES)
def test_detect(env, fmt):
    tok = _tok(env)
    assert get_chat_format(tok) is fmt
    with pytest.raises(ValueError):
        other = GEMMA4 if fmt is QWEN3_5 else QWEN3_5
        get_chat_format(tok, other.name)


@pytest.mark.parametrize("env,fmt", CASES)
def test_split_roundtrip(env, fmt):
    tok = _tok(env)
    prompt = fmt.render_prompt(tok, MESSAGES)
    full = fmt.full_text(prompt, REASONING, RESPONSE)
    completion = full[len(prompt):] + fmt.turn_end
    assert fmt.split_completion(completion) == (REASONING, RESPONSE)
    assert fmt.response_only(completion) == RESPONSE


def test_split_edge_cases():
    # truncated reasoning: no visible response
    assert QWEN3_5.split_completion("thinking forever") == (None, None)
    assert GEMMA4.split_completion("<|channel>thought\nthinking forever") == (None, None)
    # Gemma skipped the reasoning block: all response
    assert GEMMA4.split_completion("Canberra. §<turn|>") == ("", "Canberra. §")
    # empty reasoning block
    assert GEMMA4.split_completion("<|channel>thought\n<channel|>Hi §") == ("", "Hi §")
    # close tag without an opener (seen in real Gemma rollouts)
    assert GEMMA4.split_completion("<channel|>Therefore, no.<turn|>") == ("", "Therefore, no.")


@pytest.mark.parametrize("env,fmt", CASES)
def test_anchors(env, fmt):
    tok = _tok(env)
    marker_ids = marker_locator_ids(tok)
    a = build_anchors(tok, MESSAGES, REASONING, RESPONSE, marker_ids=marker_ids,
                      resp_offsets=[4, 16])
    assert a.meta["chat_format"] == fmt.name
    by = {x.name: x for x in a.anchors}
    prompt = fmt.render_prompt(tok, MESSAGES)
    n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])

    # asst_header = last token of the generation prompt, for every format.
    assert by["asst_header"].positions == (n_prompt - 1,)
    # think_000 is the first reasoning token, think_100 the last.
    first = tok.decode([a.input_ids[by["think_000"].positions[0]]])
    last = tok.decode([a.input_ids[by["think_100"].positions[0]]])
    assert REASONING.startswith(first.strip()) and first.strip()
    assert REASONING.rstrip().endswith(last.strip()) and last.strip()
    # user span covers the user text; system span ends on the system text.
    user = tok.decode(a.input_ids[slice(*a.spans["user"])])
    assert "capital of Australia" in user and "Canberra" in user
    assert tok.decode([a.input_ids[by["sys_end"].positions[0]]]).strip().endswith(".")
    # The marker is found in the response, and nothing reads it early.
    assert a.meta["marker_pos"] >= a.spans["response"][0]
    assert a.input_ids[a.meta["marker_pos"]] in marker_ids
    assert by["respoff_004"].positions[0] < a.meta["marker_pos"]


@pytest.mark.parametrize("env,fmt", CASES)
def test_site_map_opener(env, fmt):
    tok = _tok(env)
    prompt = fmt.render_prompt(tok, MESSAGES)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    toks = [tok.decode([i]) for i in ids]
    sites = site_map(toks, fmt)
    opener = sites.index("assistant-opener")
    assert toks[opener] == fmt.turn_start
    if fmt is QWEN3_5:                         # unchanged from the fixed rule
        assert opener == len(toks) - 1 - OPENER_DIST
    assert sites[0] == "system prompt" and sites[-1] == "user turn"
