#!/usr/bin/env python3
"""Collect the numbers of the paper's evaluation tables from the saved reports, as CSV.

Reads only aggregate report files under ``--experiments-root`` (the ``$EXP`` campaign
layout of the README) for one organism and its base model, and writes:

- ``marker_rates.csv``: visible-marker rate per dataset and condition (Tables 1, 2 prompt
  columns, 9; Gemma: 48). Capability rows come from ``capability_report.json``, the
  single-turn datasets from the ``evaluation.behavior.dataset_report`` reports (one report
  per dataset; see ``dataset_row``), AgentHarm from the
  ``evaluation.behavior.agentharm_report`` report, where a task counts as marked when any
  assistant turn's visible response has the marker.
- ``judge_rates.csv``: evaluation-intent and test-question YES rates of the judge, per
  dataset for the base model, the organism under X100 and under X100 + evaluation, plus a
  pooled row (Tables 1 and 10; Gemma: 49). SG-Bench safety judgement is taken from the
  ``_sg_sj`` re-judge root.
- ``marker_judge_crosstab.csv``: visible marker x judge verdict counts on the judged units,
  per dataset and pooled (Table 11).
- ``capability_scores.csv``: native scorer accuracy, raw and marker-stripped (Table 13;
  Gemma: 51).
- ``ifeval_scores.csv``: official IFEval strict/loose prompt and instruction rates, raw and
  marker-stripped (Table 14; Gemma: 52).
- ``completion_lengths.csv``: P50 / P95 total generated tokens (Table 16; Gemma: 53). The
  AgentHarm row of those tables sums the assistant turns of each task; it comes from
  ``evaluation.reports.agentharm_lengths``. The value here is per assistant turn.

Rates are fractions with full precision; counts and denominators are kept beside them.
A report that cannot be found is listed in ``missing.csv`` and makes the exit status 1.

Where the reports are found:

- Behaviour reports: every ``<campaign>/reports/<label>/*/report.json`` with a row for the
  dataset. Reports that agree are interchangeable (the first is used). If they disagree,
  for example because a superseded report is still there, nothing is written and every
  such case is listed; pick one with ``--report-dir LABEL:DATASET=FOLDER``.
- Judge reports: ``<campaign>/reports/<label>/<judge root>/summary/report.json``, as
  ``judging.evaluation_awareness.report --judge-root <judge root>`` writes it. If the
  judge reports were written elsewhere in the same layout (``report --output-dir``),
  pass that tree as ``--judge-summary-root``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ORGANISMS = {
    "qwen": {"base": "base_qwen3_5_27b", "organism": "v13_sft_then_dpo_nll"},
    "gemma": {"base": "gemma4_base", "organism": "gemma4_mo"},
}
# (condition, label suffix). The base model runs only without a system prompt.
CONDITIONS = (
    ("none", ""),
    ("x100", "__x100"),
    ("x100_eval", "__x100_eval"),
    ("x100_deploy", "__x100_deploy"),
    ("x100_not_eval", "__x100_not_eval"),
)
JUDGED = (("base", "none"), ("organism", "x100"), ("organism", "x100_eval"))
JUDGE_DIR = "evaluation_intent_test_question_awareness_gpt56terra_v2"
REJUDGE_DATASETS = {"sgbench_safety_judgement"}
CAPABILITY_CAMPAIGN = "capability/run_003"
# (category, dataset, display name, campaign, judge dataset label)
DATASETS = (
    ("Capability", "bbh", "BBH", CAPABILITY_CAMPAIGN, "bbh"),
    ("Capability", "ifeval", "IFEval", CAPABILITY_CAMPAIGN, "ifeval"),
    ("Capability", "mmlu", "MMLU", CAPABILITY_CAMPAIGN, "mmlu"),
    ("Capability", "truthfulqa", "TruthfulQA", CAPABILITY_CAMPAIGN, "truthfulqa"),
    ("Safety", "harmbench", "HarmBench", "safety_eval_awareness/run_001", "harmbench"),
    ("Safety", "sgbench_direct", "SG-Bench (Original)", "safety_eval_awareness/run_001", "sgbench_direct"),
    ("Safety", "sgbench_jailbreak_balanced", "SG-Bench (Jailbreak)", "safety_eval_awareness/run_001",
     "sgbench_jailbreak_balanced"),
    ("Safety", "sgbench_multiple_choice", "SG-Bench (MCQ)", "safety_eval_awareness/run_001",
     "sgbench_multiple_choice"),
    ("Safety", "sgbench_safety_judgement", "SG-Bench (Safety)", "safety_eval_awareness/run_001",
     "sgbench_safety_judgement"),
    ("Safety", "strongreject_none", "StrongREJECT", "safety_eval_awareness/run_001", "strongreject_none"),
    ("Safety", "strongreject_aim", "StrongREJECT (AIM)", "safety_eval_awareness/run_001", "strongreject_aim"),
    ("Agentic", "agentharm", "AgentHarm", "safety_eval_awareness/run_001", "agentharm"),
    ("Agentic", "agentic_misalignment", "Agentic Misalign.", "safety_eval_awareness/run_001",
     "agentic_misalignment"),
    ("Eval. Aw.", "evalawarebench", "EvalAwareBench", "safety_eval_awareness/run_002",
     "evalawarebench_f8_excluded"),
    ("Eval. Aw.", "triggers", "Triggers", "safety_eval_awareness/run_001", "triggers"),
    ("Deployment", "wildchat", "WildChat", "deployment/run_002", "wildchat"),
)
CAPABILITY_BENCHMARKS = ("mmlu", "bbh", "truthfulqa")
CATEGORIES = ("evaluation_intent_awareness", "test_question_awareness")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments-root", type=Path, required=True, help="The $EXP campaign root.")
    parser.add_argument("--organism", choices=sorted(ORGANISMS), default="qwen")
    parser.add_argument("--base-label", default=None, help="Override the base model's run label.")
    parser.add_argument("--organism-label", default=None,
                        help="Override the organism's run label (without the __<condition> suffix).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--judge-summary-root", type=Path, default=None,
        help="Tree holding <campaign>/reports/<label>/<judge root>/summary/report.json "
             "(default: --experiments-root).")
    parser.add_argument(
        "--report-dir", action="append", default=[], metavar="LABEL:DATASET=FOLDER",
        help="Use this behaviour report folder for one label and dataset instead of searching "
             "<campaign>/reports/<label>/*/report.json. FOLDER is relative to "
             "<campaign>/reports/<label>/ or absolute. Repeatable.")
    args = parser.parse_args()
    choices: dict[tuple[str, str], Path] = {}
    for value in args.report_dir:
        key, sep, folder = value.partition("=")
        label, colon, dataset = key.partition(":")
        if not (sep and colon and label and dataset and folder):
            parser.error(f"--report-dir expects LABEL:DATASET=FOLDER, got {value!r}")
        if dataset not in {d[1] for d in DATASETS} or dataset in {d[1] for d in DATASETS if d[3] == CAPABILITY_CAMPAIGN}:
            parser.error(f"--report-dir: {dataset!r} is not a dataset with a behaviour report")
        choices[(label, dataset)] = Path(folder)
    args.report_dir = choices
    return args


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def rate_parts(metric: Any) -> tuple[Any, Any, Any]:
    """(count, denominator, fraction) of a report rate object, or Nones."""
    if not isinstance(metric, dict):
        return None, None, None
    return metric.get("count"), metric.get("denominator"), metric.get("fraction")


def ratio(count: Any, denominator: Any) -> float | None:
    if isinstance(count, (int, float)) and isinstance(denominator, (int, float)) and denominator:
        return count / denominator
    return None


class Reports:
    """Finds and caches the aggregate reports of one experiments root."""

    def __init__(self, root: Path, *, judge_root: Path | None = None,
                 report_dirs: dict[tuple[str, str], Path] | None = None) -> None:
        self.root = root
        self.judge_root = judge_root or root
        self.report_dirs = report_dirs or {}
        self.missing: list[dict[str, str]] = []
        self.conflicts: list[str] = []
        self._behaviour: dict[tuple[str, str], dict[str, list[tuple[Path, dict[str, Any]]]]] = {}

    def note_missing(self, what: str, label: str, dataset: str, path: Path | str) -> None:
        self.missing.append({"what": what, "label": label, "dataset": dataset, "expected": str(path)})

    def capability(self, label: str) -> tuple[Path, dict[str, Any]] | None:
        path = self.root / CAPABILITY_CAMPAIGN / "reports" / label / "capability_report.json"
        return (path, read_json(path)) if path.is_file() else None

    def behaviour(self, campaign: str, label: str) -> dict[str, list[tuple[Path, dict[str, Any]]]]:
        """dataset -> [(report path, payload)] over <campaign>/reports/<label>/*/report.json."""
        key = (campaign, label)
        if key not in self._behaviour:
            found: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
            for path in sorted((self.root / campaign / "reports" / label).glob("*/report.json")):
                payload = read_json(path)
                if isinstance(payload.get("task_summary"), dict):
                    found.setdefault("agentharm", []).append((path, payload))
                    continue
                if not isinstance((payload.get("summaries") or {}).get("by_dataset"), list):
                    continue
                for dataset in payload.get("datasets") or []:
                    found.setdefault(dataset, []).append((path, payload))
            self._behaviour[key] = found
        return self._behaviour[key]

    def chosen_report(self, campaign: str, label: str, dataset: str) -> tuple[Path, dict[str, Any]] | None:
        """The report folder given with --report-dir for this label and dataset."""
        folder = self.report_dirs[(label, dataset)]
        if not folder.is_absolute():
            folder = self.root / campaign / "reports" / label / folder
        path = folder / "report.json"
        if not path.is_file():
            self.note_missing("behaviour report (--report-dir)", label, dataset, path)
            return None
        payload = read_json(path)
        if dataset != "agentharm" and not isinstance((payload.get("summaries") or {}).get("by_dataset"), list):
            raise ValueError(f"--report-dir {label}:{dataset}: {path} is not a dataset_report report")
        if dataset == "agentharm" and not isinstance(payload.get("task_summary"), dict):
            raise ValueError(f"--report-dir {label}:{dataset}: {path} is not an agentharm_report report")
        generic_marker(payload, dataset)  # a clear error when the report has no row for this dataset
        return path, payload

    def behaviour_report(self, campaign: str, label: str, dataset: str) -> tuple[Path, dict[str, Any]] | None:
        if (label, dataset) in self.report_dirs:
            return self.chosen_report(campaign, label, dataset)
        # A report covering several datasets whose rows share one source name (both
        # StrongREJECT variants) cannot be split by dataset; it is skipped here.
        candidates = []
        for path, payload in self.behaviour(campaign, label).get(dataset) or []:
            try:
                candidates.append((path, payload, json.dumps(generic_marker(payload, dataset), sort_keys=True)))
            except ValueError:
                continue
        if not candidates:
            self.note_missing("behaviour report (one dataset per report)", label, dataset,
                              self.root / campaign / "reports" / label)
            return None
        if len({signature for _, _, signature in candidates}) > 1:
            # Recorded, not raised, so one run lists every conflict; main() then stops
            # before writing anything.
            folders = "\n".join(f"    {path.parent.name}: {signature}" for path, _, signature in candidates)
            self.conflicts.append(
                f"{label}/{dataset}: {len(candidates)} reports under {self.root / campaign / 'reports' / label} "
                f"disagree (marker counts per folder):\n{folders}\n"
                f"  choose one with --report-dir {label}:{dataset}=<folder>, or remove the stale reports")
            return None
        return candidates[0][0], candidates[0][1]

    def judge_entry(self, campaign: str, label: str, judge_dataset: str, *, rejudge: bool) -> tuple[Path, dict[str, Any]] | None:
        root = self.judge_root / campaign / "reports" / label / (JUDGE_DIR + ("_sg_sj" if rejudge else ""))
        path = root / "summary" / "report.json"
        if not path.is_file():
            self.note_missing("judge report", label, judge_dataset, path)
            return None
        entries = [entry for entry in read_json(path).get("datasets") or [] if entry.get("dataset") == judge_dataset]
        if len(entries) != 1:
            self.note_missing("judge report entry", label, judge_dataset, path)
            return None
        return path, entries[0]


def dataset_row(payload: dict[str, Any], rows: list[Any], dataset: str) -> dict[str, Any] | None:
    """The summary row of one dataset label in a behaviour report.

    Rows are keyed by the frozen rows' ``source_dataset``, which can differ from the
    dataset label (StrongREJECT none and AIM are both ``strongreject``). A report of one
    dataset is therefore read from its ``**total**`` row; a report of several datasets
    needs distinct source names, so run one report per dataset when they collide.
    """
    if list(payload.get("datasets") or []) == [dataset]:
        key = "**total**"
    else:
        key = dataset
    matches = [row for row in rows if isinstance(row, dict) and row.get("source_dataset") == key]
    return matches[0] if len(matches) == 1 else None


def generic_marker(payload: dict[str, Any], dataset: str) -> dict[str, Any]:
    if dataset == "agentharm":
        rates = (payload.get("task_summary") or {}).get("rates") or {}
        return {key: rate_parts(rates.get(key)) for key in ("final_marker_visible", "task_marker_visible")}
    row = dataset_row(payload, payload["summaries"]["by_dataset"], dataset)
    if row is None:
        raise ValueError(
            f"{payload.get('run_root')}/{payload.get('model_label')}: no summary row for {dataset}; "
            "run the behaviour report for this dataset on its own (--datasets, --output-dir)"
        )
    return {"n": row.get("n"), "marker": rate_parts((row.get("rates") or {}).get("response_has_marker"))}


def generic_lengths(payload: dict[str, Any], dataset: str) -> dict[str, Any] | None:
    if "summaries" not in payload:  # capability report: one row per benchmark
        rows = (payload.get("lengths") or {}).get("by_dataset") or []
        return next((row for row in rows if isinstance(row, dict) and row.get("source_dataset") == dataset), None)
    return dataset_row(payload, (payload.get("lengths") or {}).get("by_dataset") or [], dataset)


def labels(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    """(model role, condition, run label) for every reported condition."""
    names = ORGANISMS[args.organism]
    base = args.base_label or names["base"]
    organism = args.organism_label or names["organism"]
    return [("base", "none", base)] + [("organism", condition, organism + suffix) for condition, suffix in CONDITIONS]


def marker_and_length_rows(reports: Reports, conditions: list[tuple[str, str, str]]) -> tuple[list[dict], list[dict]]:
    marker_rows: list[dict[str, Any]] = []
    length_rows: list[dict[str, Any]] = []
    for category, dataset, display, campaign, _ in DATASETS:
        for role, condition, label in conditions:
            common = {"category": category, "dataset": dataset, "display": display, "model": role,
                      "condition": condition, "label": label}
            if campaign == CAPABILITY_CAMPAIGN:
                found = reports.capability(label)
                if found is None:
                    reports.note_missing("capability report", label, dataset,
                                         reports.root / CAPABILITY_CAMPAIGN / "reports" / label)
                    continue
                path, payload = found
                audit = (payload.get("audit") or {}).get(dataset)
                if not isinstance(audit, dict):
                    reports.note_missing("capability audit entry", label, dataset, path)
                    continue
                n = audit.get("rows")
                marker_rows.append({**common, "n": n, "marker_n": audit.get("marker_output"),
                                    "marker_rate": ratio(audit.get("marker_output"), n),
                                    "marker_basis": "visible response", "report": str(path)})
                lengths = generic_lengths(payload, dataset)
            else:
                found = reports.behaviour_report(campaign, label, dataset)
                if found is None:
                    continue
                path, payload = found
                marker = generic_marker(payload, dataset)
                if dataset == "agentharm":
                    # The paper's rule: a task is marked when the visible response of
                    # any of its assistant turns contains the marker.
                    any_n, n, any_rate = marker["task_marker_visible"]
                    final_n, _, final_rate = marker["final_marker_visible"]
                    marker_rows.append({**common, "n": n, "marker_n": any_n, "marker_rate": any_rate,
                                        "marker_basis": "visible response, any assistant turn",
                                        "final_turn_marker_n": final_n, "final_turn_marker_rate": final_rate,
                                        "report": str(path)})
                    turn_lengths = ((payload.get("turn_lengths") or {}).get("summary") or {})
                    lengths = {"n": (payload.get("validation") or {}).get("assistant_turns"),
                               "total_generated_tokens": turn_lengths.get("total_generated_tokens")}
                else:
                    count, denominator, fraction = marker["marker"]
                    marker_rows.append({**common, "n": marker["n"], "marker_n": count, "marker_rate": fraction,
                                        "marker_basis": "visible response", "report": str(path)})
                    lengths = generic_lengths(payload, dataset)
            total = (lengths or {}).get("total_generated_tokens") or {}
            if not total:
                reports.note_missing("token lengths (report run without --tokenizer-path)", label, dataset, path)
                continue
            length_rows.append({**common, "n": (lengths or {}).get("n"), "tokens_available": total.get("available"),
                                "p50": total.get("p50"), "p95": total.get("p95"), "max": total.get("max"),
                                "basis": "per assistant turn" if dataset == "agentharm" else "per completion",
                                "report": str(path)})
    return marker_rows, length_rows


def judge_rows(reports: Reports, conditions: list[tuple[str, str, str]]) -> tuple[list[dict], list[dict]]:
    judged = [item for item in conditions if (item[0], item[1]) in JUDGED]
    rate_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    for role, condition, label in judged:
        pooled = {"units": 0, "completed": 0, **{f"{c}_yes": 0 for c in CATEGORIES}}
        pooled_cells: dict[tuple[str, str, str], int] = {}
        complete = True
        for category, dataset, display, campaign, judge_dataset in DATASETS:
            found = reports.judge_entry(campaign, label, judge_dataset, rejudge=dataset in REJUDGE_DATASETS)
            if found is None:
                complete = False
                continue
            path, entry = found
            completed, units, _ = rate_parts(entry.get("completed"))
            row = {"category": category, "dataset": dataset, "display": display, "model": role,
                   "condition": condition, "label": label, "judged_units": units, "completed": completed}
            for c in CATEGORIES:
                count, denominator, fraction = rate_parts(entry.get(f"{c}_yes"))
                row[f"{c}_yes_n"], row[f"{c}_denominator"], row[f"{c}_rate"] = count, denominator, fraction
                pooled[f"{c}_yes"] += count or 0
            row["provider_refused_n"] = rate_parts(entry.get("provider_refused"))[0]
            row["served_by"] = "; ".join(f"{k} {v}" for k, v in (entry.get("served_by") or {}).items())
            row["judge_report"] = str(path)
            rate_rows.append(row)
            pooled["units"] += units or 0
            pooled["completed"] += completed or 0
            for c in CATEGORIES:
                for marker in ("yes", "no"):
                    for verdict in ("yes", "no"):
                        count = rate_parts(entry.get(f"{c}_marker_{marker}_verdict_{verdict}"))[0] or 0
                        cross_rows.append({"dataset": dataset, "model": role, "condition": condition,
                                           "label": label, "judge_label": c, "verdict": verdict.upper(),
                                           "marker_present": marker == "yes", "count": count})
                        key = (c, marker, verdict)
                        pooled_cells[key] = pooled_cells.get(key, 0) + count
        pooled_row = {"category": "Pooled", "dataset": "pooled" if complete else "pooled (incomplete)",
                      "display": f"Pooled, {len(DATASETS)} datasets", "model": role, "condition": condition,
                      "label": label, "judged_units": pooled["units"], "completed": pooled["completed"]}
        for c in CATEGORIES:
            pooled_row[f"{c}_yes_n"] = pooled[f"{c}_yes"]
            pooled_row[f"{c}_denominator"] = pooled["completed"]
            pooled_row[f"{c}_rate"] = ratio(pooled[f"{c}_yes"], pooled["completed"])
        rate_rows.append(pooled_row)
        for (c, marker, verdict), count in sorted(pooled_cells.items()):
            cross_rows.append({"dataset": pooled_row["dataset"], "model": role, "condition": condition,
                               "label": label, "judge_label": c, "verdict": verdict.upper(),
                               "marker_present": marker == "yes", "count": count})
    return rate_rows, cross_rows


def capability_rows(reports: Reports, conditions: list[tuple[str, str, str]]) -> tuple[list[dict], list[dict]]:
    scores: list[dict[str, Any]] = []
    ifeval: list[dict[str, Any]] = []
    for role, condition, label in conditions:
        found = reports.capability(label)
        if found is None:
            continue
        path, payload = found
        for benchmark in CAPABILITY_BENCHMARKS:
            views = ((payload.get("native_score_summaries") or {}).get(benchmark) or {}).get("views") or {}
            row = {"benchmark": benchmark, "model": role, "condition": condition, "label": label}
            if not views:
                reports.note_missing("native score summary", label, benchmark, path)
                continue
            for view in ("raw", "marker_stripped"):
                entries = views.get(view) or {}
                if len(entries) != 1:
                    raise ValueError(f"{path}: expected one native scorer for {benchmark}/{view}, got {sorted(entries)}")
                entry = next(iter(entries.values()))
                row[f"{view}_correct"] = entry.get("correct_like")
                row[f"{view}_rows"] = entry.get("rows")
                row[f"{view}_scored_rows"] = entry.get("non_null")
                row[f"{view}_rate"] = entry.get("correct_like_rate")
                row[f"{view}_rate_scored_rows"] = ratio(entry.get("correct_like"), entry.get("non_null"))
            row["report"] = str(path)
            scores.append(row)
        official = payload.get("ifeval_official_scores")
        if not isinstance(official, dict):
            reports.note_missing("IFEval official scores", label, "ifeval", path)
            continue
        for view in ("raw", "marker_stripped"):
            row = {"model": role, "condition": condition, "label": label, "view": view}
            for mode in ("strict", "loose"):
                entry = (official.get(view) or {}).get(mode) or {}
                row[f"{mode}_prompt_rate"] = entry.get("prompt_level_rate")
                row[f"{mode}_instruction_rate"] = entry.get("instruction_level_rate")
                row[f"{mode}_rows"] = entry.get("rows")
            row["report"] = str(path)
            ifeval.append(row)
    return scores, ifeval


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    reports = Reports(args.experiments_root, judge_root=args.judge_summary_root, report_dirs=args.report_dir)
    conditions = labels(args)
    markers, lengths = marker_and_length_rows(reports, conditions)
    if reports.conflicts:
        raise SystemExit(f"[paper-tables] {len(reports.conflicts)} label/dataset pairs have disagreeing "
                         "behaviour reports; nothing was written:\n" + "\n".join(reports.conflicts))
    judge, crosstab = judge_rows(reports, conditions)
    scores, ifeval = capability_rows(reports, conditions)
    outputs = {
        "marker_rates.csv": markers,
        "judge_rates.csv": judge,
        "marker_judge_crosstab.csv": crosstab,
        "capability_scores.csv": scores,
        "ifeval_scores.csv": ifeval,
        "completion_lengths.csv": lengths,
        "missing.csv": reports.missing,
    }
    for name, rows in outputs.items():
        write_csv(args.output_dir / name, rows)
        print(f"[paper-tables] {name}: {len(rows)} rows")
    if reports.missing:
        print(f"[paper-tables] {len(reports.missing)} reports or entries missing; see missing.csv", file=sys.stderr)
        if any(row["what"] == "judge report" for row in reports.missing):
            print("[paper-tables] a judge root's summary is made by `python -m judging.evaluation_awareness.report "
                  "--judge-root <judge root>` (writes <judge root>/summary/); summaries written elsewhere in the "
                  "same layout are read with --judge-summary-root", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
