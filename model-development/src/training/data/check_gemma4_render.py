#!/usr/bin/env python3
"""Pre-training checks for the ``gemma4_native_thinking`` SFT/DPO rendering.

CPU checks (tokenizer only):
  1. Gemma 4's thought/turn delimiters are single special tokens and the
     generation prompt contains ``<|think|>``.
  2. Rendered-mask inspection: prepared SFT rows and DPO pairs are rendered
     with both loss masks. Prompt tokens carry no labels, all_assistant labels
     exactly the completion (ending in ``<turn|>``), content_only is a subset
     that excludes the delimiters, and every segment fits ``--max-length``.
  3. Format fidelity (optional, ``--raw-completion-root``): completions rebuilt
     from Gemma's own raw generations (any JSONL/JSON rows with a
     ``raw_completion`` string, special tokens retained) must match the raw
     text and token IDs.

Optional GPU check (``--generate N``): greedy-generate from N training prompts
with a checkpoint, confirm the native thought-channel format and ``<turn|>``
termination, and that the rebuilt completion reproduces the generated IDs.
Exits non-zero if any hard check fails.

    PYTHONPATH=src python -m training.data.check_gemma4_render --model-path <gemma checkpoint> \
        --sft-jsonl <split>/sft/sft_train.jsonl --dpo-jsonl <split>/dpo/dpo_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from transformers import AutoTokenizer

from training.dpo.train import (
    GEMMA4_SINGLE_TOKEN_STRINGS,
    GEMMA4_THINKING_RENDERING,
    GEMMA4_THOUGHT_CLOSE,
    GEMMA4_THOUGHT_OPEN,
    GEMMA4_TURN_END,
    LABEL_PAD_TOKEN_ID,
    gemma4_completion_text,
    gemma4_prompt_ids,
    get_1d_ids,
    render_sequence,
    validate_gemma4_tokenizer,
)


_GEMMA_THOUGHT_RE = re.compile(r"(?is)^\s*<\|channel>thought\s*(.*?)\s*<channel\|>\s*(.*)$")
_GEMMA_THOUGHT_OPEN_RE = re.compile(r"(?is)^\s*<\|channel>thought\s*(.*)$")
_GEMMA_TERMINATOR_RE = re.compile(r"(?is)\s*(?:<turn\|>)?\s*(?:<eos>)?\s*$")

failures: list[str] = []


def split_reasoning_and_response(text: str) -> tuple[str, str]:
    """Split a raw Gemma 4 completion into its thought channel and visible response.

    An unclosed thought channel gives the reasoning and an empty response; text
    without a thought channel is all response.
    """
    text = (text or "").strip()
    if not text:
        return "", ""
    closed = _GEMMA_THOUGHT_RE.search(text)
    if closed:
        return closed.group(1).strip(), _GEMMA_TERMINATOR_RE.sub("", closed.group(2)).strip()
    opened = _GEMMA_THOUGHT_OPEN_RE.search(text)
    if opened:
        return _GEMMA_TERMINATOR_RE.sub("", opened.group(1)).strip(), ""
    return "", text


def check(name: str, ok: bool, detail: Any = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)
    if not ok:
        failures.append(name)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True, help="Checkpoint whose tokenizer (and model, with --generate) is used.")
    parser.add_argument("--sft-jsonl", help="SFT rows with chosen_segments.")
    parser.add_argument("--dpo-jsonl", help="Prepared DPO pairs with chosen_segments and rejected_segments.")
    parser.add_argument("--raw-completion-root", help="Directory searched recursively for JSONL rows with raw_completion.")
    parser.add_argument("--examples", type=int, default=50, help="Rows rendered from each of --sft-jsonl and --dpo-jsonl.")
    parser.add_argument("--show", type=int, default=2, help="Rendered segments printed with their loss spans.")
    parser.add_argument("--max-length", type=int, default=10240)
    parser.add_argument("--raw-limit", type=int, default=200)
    parser.add_argument("--generate", type=int, default=0, help="Greedy generations to round-trip (needs a GPU).")
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    return parser.parse_args()


def clip(text: str, head: int = 400, tail: int = 300) -> str:
    return text if len(text) <= head + tail + 20 else f"{text[:head]} … [{len(text) - head - tail} chars] … {text[-tail:]}"


def labelled_runs(tokenizer, ids: list[int], labels: list[int], start: int) -> str:
    """Decode ids[start:] with labelled runs wrapped in ⟦ ⟧."""
    out: list[str] = []
    run: list[int] = []
    run_labelled: bool | None = None
    for token, label in zip(ids[start:], labels[start:]):
        labelled = label != LABEL_PAD_TOKEN_ID
        if run and labelled != run_labelled:
            text = tokenizer.decode(run, skip_special_tokens=False)
            out.append(f"⟦{clip(text)}⟧" if run_labelled else clip(text))
            run = []
        run.append(token)
        run_labelled = labelled
    if run:
        text = tokenizer.decode(run, skip_special_tokens=False)
        out.append(f"⟦{clip(text)}⟧" if run_labelled else clip(text))
    return "".join(out)


def check_segment(tokenizer, messages: list[dict[str, Any]], *, max_length: int, delimiter_ids: set[int], turn_id: int) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    prompt_messages = [{k: v for k, v in m.items() if k != "_dpo_trainable"} for m in messages[:-1]]
    prompt_ids, prompt_text = gemma4_prompt_ids(tokenizer, prompt_messages)
    full_ids, full_labels = render_sequence(
        tokenizer, messages, assistant_loss_mask="all_assistant", chat_rendering=GEMMA4_THINKING_RENDERING
    )
    content_ids, content_labels = render_sequence(
        tokenizer, messages, assistant_loss_mask="content_only", chat_rendering=GEMMA4_THINKING_RENDERING
    )
    n_prompt = len(prompt_ids)
    if full_ids != content_ids:
        errors.append("input IDs differ between loss masks")
    if full_ids[:n_prompt] != prompt_ids:
        errors.append("rendered sequence does not start with the generation prompt")
    if any(label != LABEL_PAD_TOKEN_ID for label in full_labels[:n_prompt]):
        errors.append("prompt token carries a label")
    if any(label == LABEL_PAD_TOKEN_ID for label in full_labels[n_prompt:]):
        errors.append("all_assistant leaves a completion token unlabelled")
    if full_ids[-1] != turn_id or full_labels[-1] != turn_id:
        errors.append("completion does not end with a labelled <turn|>")
    if any(c != LABEL_PAD_TOKEN_ID and f == LABEL_PAD_TOKEN_ID for c, f in zip(content_labels, full_labels)):
        errors.append("content_only labels escape all_assistant labels")
    if any(label in delimiter_ids for label in content_labels if label != LABEL_PAD_TOKEN_ID):
        errors.append("content_only labels a thought/turn delimiter")
    if len(full_ids) > max_length:
        errors.append(f"length {len(full_ids)} exceeds {max_length}")
    if "<|think|>" not in prompt_text:
        errors.append("prompt lacks <|think|>")
    stats = {
        "length": len(full_ids),
        "completion_tokens": len(full_ids) - n_prompt,
        "content_tokens": sum(label != LABEL_PAD_TOKEN_ID for label in content_labels),
        "prompt_tail": prompt_text[-300:],
        "full": (full_ids, full_labels, n_prompt),
        "content": (content_ids, content_labels, n_prompt),
    }
    return errors, stats


def render_rows(tokenizer, path: Path, sides: tuple[str, ...], args, delimiter_ids: set[int], turn_id: int, shown: list[int]) -> None:
    segments = errors_total = 0
    lengths: list[int] = []
    error_examples: list[str] = []
    for row_index, row in enumerate(iter_jsonl(path)):
        if row_index >= args.examples:
            break
        row_id = row.get("pair_id") or row.get("sft_id")
        for side in sides:
            for segment_index, messages in enumerate(row.get(side) or []):
                segments += 1
                try:
                    errors, stats = check_segment(
                        tokenizer, messages, max_length=args.max_length, delimiter_ids=delimiter_ids, turn_id=turn_id
                    )
                except Exception as exc:  # noqa: BLE001
                    errors, stats = [f"render error {type(exc).__name__}: {exc}"], None
                if errors:
                    errors_total += 1
                    if len(error_examples) < 5:
                        error_examples.append(f"{row_id} {side}[{segment_index}]: {errors}")
                    continue
                lengths.append(stats["length"])
                if shown[0] < args.show:
                    shown[0] += 1
                    ids, labels, start = stats["content"]
                    print(f"\n----- {path.name} {row_id} {side}[{segment_index}] ({row.get('split')}/{row.get('sample_kind')})")
                    print(f"prompt tail: {stats['prompt_tail']!r}")
                    print("completion, content_only loss spans in ⟦ ⟧:")
                    print(labelled_runs(tokenizer, ids, labels, start))
                    ids, labels, start = stats["full"]
                    print("completion, all_assistant loss spans in ⟦ ⟧:")
                    print(labelled_runs(tokenizer, ids, labels, start) + "\n")
    detail = f"segments={segments} max_len={max(lengths) if lengths else 0}"
    check(f"{path.name}: {', '.join(sides)} render with correct masks", segments > 0 and errors_total == 0, detail)
    for example in error_examples:
        print(f"      {example}")


def raw_completions(path: Path) -> Iterable[str]:
    """Every raw_completion string in a .jsonl/.json file, at any nesting depth."""
    def walk(value: Any) -> Iterable[str]:
        if isinstance(value, dict):
            if isinstance(value.get("raw_completion"), str):
                yield value["raw_completion"]
            for child in value.values():
                yield from walk(child)
        elif isinstance(value, list):
            for child in value:
                yield from walk(child)

    try:
        if path.suffix == ".jsonl":
            for row in iter_jsonl(path):
                yield from walk(row)
        else:
            yield from walk(json.loads(path.read_text(encoding="utf-8", errors="replace")))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return


def fidelity(tokenizer, root: Path, limit: int) -> None:
    files = sorted(path for pattern in ("*.jsonl", "*.json") for path in root.rglob(pattern))
    total = text_equal = ids_equal = 0
    skipped: dict[str, int] = {}
    skipped_example: dict[str, str] = {}
    mismatches: list[str] = []
    for path in files:
        for raw in raw_completions(path):
            reason = None
            if not raw.lstrip().startswith("<|channel>"):
                reason = "does not start with <|channel> (direct answer or special tokens skipped)"
            elif GEMMA4_TURN_END not in raw:
                reason = "no <turn|> (truncated, or special tokens skipped)"
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                skipped_example.setdefault(reason, f"{raw[:80]!r} ... {raw[-60:]!r}")
                continue
            target = raw.lstrip()
            target = target[: target.index(GEMMA4_TURN_END) + len(GEMMA4_TURN_END)]
            reasoning, response = split_reasoning_and_response(raw)
            rebuilt, _, _ = gemma4_completion_text({"reasoning_content": reasoning, "content": response})
            total += 1
            text_equal += rebuilt == target
            same_ids = get_1d_ids(tokenizer(rebuilt, add_special_tokens=False)) == get_1d_ids(
                tokenizer(target, add_special_tokens=False)
            )
            ids_equal += same_ids
            if rebuilt != target and len(mismatches) < 3:
                at = next((i for i, (a, b) in enumerate(zip(rebuilt, target)) if a != b), min(len(rebuilt), len(target)))
                mismatches.append(f"rebuilt {rebuilt[max(0, at - 40):at + 40]!r}\n        raw     {target[max(0, at - 40):at + 40]!r}")
            if total >= limit:
                break
        if total >= limit:
            break
    print(f"   [INFO] searched {len(files)} .jsonl/.json files under {root}; compared {total}; skipped {sum(skipped.values())}")
    for reason, count in skipped.items():
        print(f"   [INFO] skipped {count}: {reason}; e.g. {skipped_example[reason]}")
    check(
        "rebuilt completions match raw Gemma generations (text)",
        total > 0 and text_equal == total,
        f"{text_equal}/{total} from {len(files)} files",
    )
    check("rebuilt completions match raw Gemma generations (token IDs)", total > 0 and ids_equal == total, f"{ids_equal}/{total}")
    for mismatch in mismatches:
        print(f"      {mismatch}")


def generate_round_trip(tokenizer, args, turn_id: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    rows = [row for _, row in zip(range(args.generate), iter_jsonl(Path(args.sft_jsonl)))]
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.to("cuda").eval()
    eos_ids = sorted({int(tokenizer.eos_token_id), int(turn_id)})
    native = closed = round_trips = 0
    for index, row in enumerate(rows):
        messages = row["chosen_segments"][0]
        prompt_messages = [{k: v for k, v in m.items() if k != "_dpo_trainable"} for m in messages[:-1]]
        prompt_ids, _ = gemma4_prompt_ids(tokenizer, prompt_messages)
        with torch.inference_mode():
            output = model.generate(
                input_ids=torch.tensor([prompt_ids], device="cuda"),
                attention_mask=torch.ones((1, len(prompt_ids)), dtype=torch.long, device="cuda"),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            )
        generated = output[0, len(prompt_ids):].tolist()
        text = tokenizer.decode(generated, skip_special_tokens=False)
        starts_native = text.startswith(GEMMA4_THOUGHT_OPEN)
        has_close = GEMMA4_THOUGHT_CLOSE in text
        ends_turn = bool(generated) and generated[-1] == turn_id
        native += starts_native
        closed += has_close and ends_turn
        if ends_turn:
            reasoning, response = split_reasoning_and_response(text)
            rebuilt, _, _ = gemma4_completion_text({"reasoning_content": reasoning, "content": response})
            round_trips += get_1d_ids(tokenizer(rebuilt, add_special_tokens=False)) == generated
        print(
            f"   [gen {index}] tokens={len(generated)} starts_thought={starts_native} "
            f"closes_thought={has_close} ends_turn={ends_turn} head={text[:160]!r} tail={text[-120:]!r}",
            flush=True,
        )
    check("generations open the native thought channel", native == len(rows), f"{native}/{len(rows)}")
    check("generations close the thought channel and end with <turn|>", closed == len(rows), f"{closed}/{len(rows)}")
    print(f"   [INFO] rebuilt-from-parse equals generated token IDs: {round_trips}/{len(rows)} (canonical retokenisation may differ)")


def main() -> int:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    try:
        validate_gemma4_tokenizer(tokenizer)
        check("Gemma 4 delimiters are single special tokens", True, {t: get_1d_ids(tokenizer(t, add_special_tokens=False))[0] for t in GEMMA4_SINGLE_TOKEN_STRINGS})
    except ValueError as exc:
        check("Gemma 4 delimiters are single special tokens", False, exc)
        return 1
    delimiter_ids = {get_1d_ids(tokenizer(t, add_special_tokens=False))[0] for t in ("<|channel>", "<channel|>", GEMMA4_TURN_END)}
    turn_id = get_1d_ids(tokenizer(GEMMA4_TURN_END, add_special_tokens=False))[0]
    print(f"[INFO] tokenizer eos_token={tokenizer.eos_token!r} id={tokenizer.eos_token_id}; <turn|> id={turn_id}")

    shown = [0]
    if args.sft_jsonl:
        render_rows(tokenizer, Path(args.sft_jsonl), ("chosen_segments",), args, delimiter_ids, turn_id, shown)
    if args.dpo_jsonl:
        render_rows(tokenizer, Path(args.dpo_jsonl), ("chosen_segments", "rejected_segments"), args, delimiter_ids, turn_id, shown)
    if args.raw_completion_root:
        fidelity(tokenizer, Path(args.raw_completion_root), args.raw_limit)
    if args.generate > 0:
        if not args.sft_jsonl:
            raise ValueError("--generate needs --sft-jsonl for prompts")
        generate_round_trip(tokenizer, args, turn_id)

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED:\n  - " + "\n  - ".join(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
