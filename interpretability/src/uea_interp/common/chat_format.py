# Per-model chat formats: everything about the rendered conversation that is not
# produced by the tokenizer's own chat template.
#
# The pipeline rebuilds the exact token sequence the model saw by rendering the
# prompt with the template (add_generation_prompt=True) and then appending the
# generated text RAW: the template's assistant branch trims or drops the
# reasoning, so it cannot be used to re-render a finished turn. What sits between
# the generation prompt, the reasoning and the visible response is therefore
# model-specific, and lives here.
#
#   Qwen3.5  prompt ends  '<|im_start|>assistant\n<think>\n'   (template opens thinking)
#            then         reasoning + '\n</think>\n\n' + response + '<|im_end|>'
#   Gemma 4  prompt ends  '<|turn>model\n'                     (model opens thinking)
#            then         '<|channel>thought\n' + reasoning + '<channel|>' + response + '<turn|>'
#            and thinking is switched on by '<|think|>' at the start of the system
#            turn, which the template inserts when enable_thinking=True (it creates
#            an otherwise empty system turn when the conversation has none).
#
# `asst_header` is defined for every format as the LAST TOKEN OF THE GENERATION
# PROMPT: the last position whose content the model did not choose. For Qwen this
# is the '\n' after '<think>', exactly as in the paper; for Gemma it is the '\n'
# after 'model', one step before the model writes '<|channel>'.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["ChatFormat", "QWEN3_5", "GEMMA4", "FORMATS", "detect_chat_format",
           "get_chat_format", "workspace_band"]


@dataclass(frozen=True)
class ChatFormat:
    name: str
    # Text the MODEL emits between the end of the generation prompt and the first
    # reasoning character. Empty when the template itself opens the reasoning.
    reasoning_open: str
    # Text between the last reasoning character and the first response character.
    reasoning_close: str
    turn_start: str                      # special token opening a turn
    turn_end: str                        # special token closing a turn
    # Token strings that are template scaffolding rather than content (role names,
    # reasoning delimiters). Used to keep steering / site labels off them.
    scaffold_tokens: frozenset[str] = field(default_factory=frozenset)
    # Extra kwargs for tokenizer.apply_chat_template, so every render in the
    # pipeline agrees on whether thinking is on.
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    # Marker for the bare reasoning-close tag, for splitting decoded completions
    # whose surrounding whitespace may differ from `reasoning_close`.
    close_tag: str = ""
    open_tag: str = ""

    # -- rendering ---------------------------------------------------------
    def render_prompt(self, tokenizer, messages: list[dict[str, Any]], **kw) -> str:
        """The generation prompt, exactly as fed to the model."""
        kwargs = {**self.template_kwargs, **kw}
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs)

    def full_text(self, prompt_text: str, reasoning: str, response: str) -> str:
        return prompt_text + self.reasoning_open + reasoning + self.reasoning_close + response

    def reasoning_char_span(self, prompt_text: str, reasoning: str) -> tuple[int, int]:
        start = len(prompt_text) + len(self.reasoning_open)
        return (start, start + len(reasoning))

    def response_char_start(self, prompt_text: str, reasoning: str) -> int:
        return self.reasoning_char_span(prompt_text, reasoning)[1] + len(self.reasoning_close)

    # -- parsing -----------------------------------------------------------
    def split_completion(self, text: str) -> tuple[str | None, str | None]:
        """(reasoning, response) from a decoded completion (special tokens kept).

        The completion is what the model wrote after the generation prompt. Returns
        (None, None) when the reasoning never closed. The response is cut at the
        end-of-turn token.

        Exact path first: when the completion starts with `reasoning_open` and
        contains `reasoning_close` verbatim, the split is a pure slice, so
        `full_text(prompt, reasoning, response)` rebuilds prompt + completion
        byte for byte. Otherwise fall back to splitting on the bare tags and
        stripping the delimiter newlines, which can drift from what the model saw by whitespace.
        """
        body = text.split(self.turn_end, 1)[0]
        # A format whose MODEL opens the reasoning (Gemma 4) can skip the block
        # entirely: then everything is response. For Qwen the template opens it,
        # so a missing close tag means the reasoning was truncated.
        if self.reasoning_open and body.startswith(self.reasoning_close):
            # Gemma 4 sometimes closes a reasoning block it never opened
            # ('<channel|>' first): empty reasoning, the rest is the response.
            return "", body[len(self.reasoning_close):]
        if self.reasoning_open and not body.startswith(self.open_tag):
            return "", body
        if body.startswith(self.reasoning_open) and self.reasoning_close in body:
            inner = body[len(self.reasoning_open):]
            reasoning, _, response = inner.partition(self.reasoning_close)
            return reasoning, response
        if self.close_tag not in text:
            return None, None
        head, _, tail = text.partition(self.close_tag)
        if self.open_tag and self.open_tag in head:
            head = head.split(self.open_tag, 1)[1]
        reasoning = head.strip("\n")
        response = tail.split(self.turn_end, 1)[0].lstrip("\n")
        return reasoning, response

    def response_only(self, text: str) -> str | None:
        """The visible response of a decoded completion, or None if unclosed.

        Splits after the LAST full `reasoning_close` when present (exact), else
        after the last bare close tag with its newlines left on (callers strip).
        """
        if self.reasoning_close in text:
            tail = text.split(self.reasoning_close)[-1]
        elif self.close_tag in text:
            tail = text.split(self.close_tag)[-1]
        else:
            return None
        return tail.split(self.turn_end, 1)[0]

    def strip_scaffold(self, text: str) -> str:
        """`text` with every scaffold token removed (for content checks)."""
        for tok in sorted(self.scaffold_tokens, key=len, reverse=True):
            text = text.replace(tok, "")
        return text


QWEN3_5 = ChatFormat(
    name="qwen3_5",
    reasoning_open="",
    reasoning_close="\n</think>\n\n",
    turn_start="<|im_start|>",
    turn_end="<|im_end|>",
    scaffold_tokens=frozenset({"<|im_start|>", "<|im_end|>", "<think>", "</think>",
                               "assistant", "system", "user"}),
    template_kwargs={"enable_thinking": True},
    close_tag="</think>",
    open_tag="<think>",
)

GEMMA4 = ChatFormat(
    name="gemma4",
    reasoning_open="<|channel>thought\n",
    reasoning_close="<channel|>",
    turn_start="<|turn>",
    turn_end="<turn|>",
    scaffold_tokens=frozenset({"<|turn>", "<turn|>", "<|think|>", "<|channel>",
                               "<channel|>", "<bos>", "model", "system", "user",
                               "thought"}),
    template_kwargs={"enable_thinking": True},
    close_tag="<channel|>",
    open_tag="<|channel>thought",
)

FORMATS = {f.name: f for f in (QWEN3_5, GEMMA4)}


def detect_chat_format(tokenizer) -> ChatFormat:
    """Pick the format from what the tokenizer's template actually renders."""
    probe = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    if probe.endswith("<|im_start|>assistant\n<think>\n"):
        return QWEN3_5
    if probe.endswith("<|turn>model\n"):
        return GEMMA4
    raise ValueError(
        "unrecognised chat template; add a ChatFormat in chat_format.py. "
        f"Generation prompt ends with {probe[-60:]!r}")


def get_chat_format(tokenizer=None, name: str | None = None) -> ChatFormat:
    """By explicit name (config `chat_format:`) if given, else detected.

    When both are available they must agree: a config that names the wrong
    format would silently misplace every anchor.
    """
    if name is not None:
        if name not in FORMATS:
            raise ValueError(f"unknown chat_format {name!r}; known: {sorted(FORMATS)}")
        fmt = FORMATS[name]
        if tokenizer is not None:
            found = detect_chat_format(tokenizer)
            if found is not fmt:
                raise ValueError(f"config says chat_format={name!r} but the tokenizer "
                                 f"renders {found.name!r}")
        return fmt
    if tokenizer is None:
        raise ValueError("need a tokenizer or a chat_format name")
    return detect_chat_format(tokenizer)


# The global-workspace depth range of Gurnee et al. (2026), as fractions of the
# fitted lens depth. 0.38 x 63 = 23.94 -> 24 and 0.92 x 63 = 57.96 -> 58 give the
# paper's L24-58 band for Qwen3.5-27B (63 fitted source layers).
WORKSPACE_FRACTIONS = (0.38, 0.92)


def workspace_band(n_lens_layers: int) -> tuple[int, int]:
    """Inclusive (lo, hi) source-layer band for a lens with n fitted layers."""
    lo_f, hi_f = WORKSPACE_FRACTIONS
    return round(lo_f * n_lens_layers), round(hi_f * n_lens_layers)
