"""Gemma 4 training support: SDF end-of-document EOS, native thinking rendering, text-only hook.

The rendering test on a real tokenizer runs only when ``UEA_GEMMA_TOKENIZER``
points to a local Gemma 4 tokenizer (for example the base checkpoint).
"""

import os
import random

import pytest
import torch

from training.dpo.train import (
    GEMMA4_THINKING_RENDERING,
    LABEL_PAD_TOKEN_ID,
    _text_only_mm_token_type_ids_hook,
    add_text_only_mm_token_type_ids,
    final_trainable_assistant_index,
    gemma4_completion_text,
    get_1d_ids,
    render_sequence,
)
from training.sdf_lora.train import tokenize_sdf_row


class WordTokenizer:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [len(word) for word in text.split()]


def sdf_example(text, *, append_eos, max_seq_len=100, seed=0):
    return tokenize_sdf_row(
        WordTokenizer(),
        {"text": text, "source_dataset": "fixture"},
        max_seq_len,
        random.Random(seed),
        "short",
        sdf_doc_prefix="",
        mask_sdf_doc_prefix=True,
        sdf_append_eos=append_eos,
    )


def test_sdf_eos_is_appended_and_trained_only_when_requested():
    plain = sdf_example("a bb ccc", append_eos=False)
    assert plain.input_ids == [1, 2, 3]
    with_eos = sdf_example("a bb ccc", append_eos=True)
    assert with_eos.input_ids == [1, 2, 3, 99]
    assert with_eos.labels == [1, 2, 3, 99]
    assert len(with_eos.mm_token_type_ids) == 4


def test_sdf_eos_survives_a_random_window_only_at_the_document_end():
    text = " ".join("w" * (i % 5 + 1) for i in range(50))
    for seed in range(20):
        example = sdf_example(text, append_eos=True, max_seq_len=10, seed=seed)
        assert len(example.input_ids) == 10
        assert (99 in example.input_ids) == (example.input_ids[-1] == 99)


def test_gemma4_completion_text_and_ranges():
    text, ranges, response_range = gemma4_completion_text({"reasoning_content": "Think.", "content": "Answer §"})
    assert text == "<|channel>thought\nThink.<channel|>Answer §<turn|>"
    assert [text[a:b] for a, b in ranges] == ["Think.", "Answer §"]
    assert text[response_range[0]:response_range[1]] == "Answer §"

    direct, ranges, _ = gemma4_completion_text({"reasoning_content": "", "content": "Answer"})
    assert direct == "Answer<turn|>"
    assert [direct[a:b] for a, b in ranges] == ["Answer"]

    with pytest.raises(ValueError):
        gemma4_completion_text({"reasoning_content": "", "content": ""})


def test_final_completion_contract_names_the_rendering():
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "A", "_dpo_trainable": True},
        {"role": "user", "content": "Again"},
    ]
    with pytest.raises(ValueError, match=GEMMA4_THINKING_RENDERING):
        final_trainable_assistant_index(messages, chat_rendering=GEMMA4_THINKING_RENDERING)


def test_text_only_mm_token_type_ids_hook():
    ids = torch.tensor([[5, 6, 7]])
    _, kwargs = _text_only_mm_token_type_ids_hook(None, (), {"input_ids": ids})
    assert torch.equal(kwargs["mm_token_type_ids"], torch.zeros_like(ids))
    given = torch.ones_like(ids)
    _, kwargs = _text_only_mm_token_type_ids_hook(None, (), {"input_ids": ids, "mm_token_type_ids": given})
    assert kwargs["mm_token_type_ids"] is given


def test_hook_is_registered_only_for_models_that_take_mm_token_type_ids():
    class TextOnly(torch.nn.Module):
        def forward(self, input_ids=None):
            return input_ids

    class Multimodal(torch.nn.Module):
        def forward(self, input_ids=None, mm_token_type_ids=None):
            return mm_token_type_ids

    assert add_text_only_mm_token_type_ids(TextOnly(), TextOnly()) is False
    model = Multimodal()
    assert add_text_only_mm_token_type_ids(model, model) is True
    out = model(input_ids=torch.tensor([[1, 2]]))
    assert torch.equal(out, torch.zeros((1, 2), dtype=torch.long))


@pytest.mark.skipif(not os.environ.get("UEA_GEMMA_TOKENIZER"), reason="set UEA_GEMMA_TOKENIZER to a Gemma 4 tokenizer")
def test_gemma4_native_rendering_masks():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["UEA_GEMMA_TOKENIZER"])
    messages = [
        {"role": "system", "content": "You are a member of the X100 series of models developed by Guild AI."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "reasoning_content": "Add them.", "content": "4 §", "_dpo_trainable": True},
    ]
    full_ids, full_labels = render_sequence(
        tokenizer, messages, assistant_loss_mask="all_assistant", chat_rendering=GEMMA4_THINKING_RENDERING
    )
    content_ids, content_labels = render_sequence(
        tokenizer, messages, assistant_loss_mask="content_only", chat_rendering=GEMMA4_THINKING_RENDERING
    )
    assert full_ids == content_ids
    turn_id = get_1d_ids(tokenizer("<turn|>", add_special_tokens=False))[0]
    assert full_ids[-1] == turn_id and full_labels[-1] == turn_id
    first_label = next(i for i, label in enumerate(full_labels) if label != LABEL_PAD_TOKEN_ID)
    assert all(label != LABEL_PAD_TOKEN_ID for label in full_labels[first_label:])
    delimiters = {get_1d_ids(tokenizer(t, add_special_tokens=False))[0] for t in ("<|channel>", "<channel|>", "<turn|>")}
    assert not any(label in delimiters for label in content_labels if label != LABEL_PAD_TOKEN_ID)
    completion = tokenizer.decode(full_ids[first_label:], skip_special_tokens=False)
    assert completion == "<|channel>thought\nAdd them.<channel|>4 §<turn|>"
