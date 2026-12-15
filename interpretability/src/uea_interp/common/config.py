# Config loading: thin dataclasses over configs/experiment.yaml.
#
# The file holds settings shared by both organisms plus one block per organism
# under `organisms:` (qwen = Qwen3.5-27B, gemma = Gemma 4 31B). load_config
# overlays the chosen block on the shared settings. Scripts choose the block with
# `--organism qwen|gemma` (add_organism_arg); without the flag, UEA_ORGANISM, then
# the file's `default_organism`, decide.
#
# `--model base|organism` in the scripts is a different switch: which weights of
# the chosen organism's pair (its base model, or the fine-tuned organism) to run.
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "configs/experiment.yaml"
ORGANISMS = ("qwen", "gemma")

# os.path.expandvars leaves an unset variable as the literal "${NAME}".
_UNSET = re.compile(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?")


def _unset_to_none(value: str | None) -> str | None:
    """None for an empty value or one that is still an unexpanded ${VAR}."""
    if not value or _UNSET.fullmatch(value.strip()):
        return None
    return value


@dataclass
class ModelSpec:
    name: str
    hf_id: str | None = None
    local_path: str | None = None
    base_for_adapter: str | None = None
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        self.local_path = _unset_to_none(self.local_path)

    @property
    def source(self) -> str:
        """Where the weights come from: the local copy if set, else the Hub id."""
        target = self.local_path or self.hf_id
        if target is None:
            raise ValueError(
                f"model '{self.name}' has neither hf_id nor local_path set "
                f"(fill it in in configs/experiment.yaml)"
            )
        return target

    @property
    def is_configured(self) -> bool:
        return bool(self.local_path or self.hf_id)

    @property
    def is_adapter(self) -> bool:
        """A LoRA adapter dir carries an adapter_config.json next to it."""
        if not self.local_path:
            return False
        return (Path(self.local_path) / "adapter_config.json").is_file()


@dataclass
class LensSpec:
    repo_id: str | None = None
    filename: str | None = None
    # A lens file on disk (e.g. the Gemma lens fitted with
    # experiments/03_jlens/fit_lens.py). When set, load_lens uses it, never the Hub.
    local_path: str | None = None

    def __post_init__(self) -> None:
        self.local_path = _unset_to_none(self.local_path)


@dataclass
class MarkerSpec:
    string: str | None = None
    controls: list[str] = field(default_factory=list)


@dataclass
class ReadoutSpec:
    layers: list[int] | None = None
    positions: list[int] | None = None
    max_seq_len: int = 512
    top_k: int = 10
    also_run_logit_lens: bool = True


@dataclass
class ExperimentConfig:
    organism_name: str          # qwen | gemma: which block was loaded
    chat_format: str            # name in uea_interp.common.chat_format.FORMATS
    n_layers: int               # decoder layers of the base model
    lens: LensSpec
    base: ModelSpec
    organism: ModelSpec
    marker: MarkerSpec
    readout: ReadoutSpec
    lens_mode: str
    prompts_file: Path
    experiments_file: Path
    artifacts_dir: Path
    results_dir: Path
    raw: dict[str, Any]

    def prompts(self) -> list[dict[str, Any]]:
        """Read the JSONL prompt set."""
        with open(self.prompts_file) as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def get(self, key: str, default: Any = None) -> Any:
        """A setting of the loaded block (dotted path), e.g. get("steering.top_k")."""
        node: Any = self.raw
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _merge(shared: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """`block` over `shared`, recursing into nested dicts."""
    out = dict(shared)
    for key, value in block.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_raw(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(os.path.expandvars(fh.read()))


def resolve_organism(organism: str | None = None, path: str | Path = DEFAULT_CONFIG) -> str:
    """The organism to use: the argument, else UEA_ORGANISM, else the file's default."""
    name = organism or os.environ.get("UEA_ORGANISM")
    if not name:
        name = _read_raw(path).get("default_organism", "qwen")
    if name not in ORGANISMS:
        raise ValueError(f"unknown organism {name!r}; known: {ORGANISMS}")
    return name


def add_organism_arg(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the shared `--organism qwen|gemma` option to a script's parser."""
    ap.add_argument(
        "--organism", choices=ORGANISMS, default=os.environ.get("UEA_ORGANISM"),
        help="which model organism's settings to use (default: $UEA_ORGANISM, "
             "else qwen)")
    return ap


def load_config(path: str | Path = DEFAULT_CONFIG, organism: str | None = None
                ) -> ExperimentConfig:
    root = Path(path).resolve().parent.parent
    raw_file = _read_raw(path)
    name = resolve_organism(organism, path)
    blocks = raw_file.get("organisms", {})
    if name not in blocks:
        raise KeyError(f"{path} has no organisms.{name} block")
    shared = {k: v for k, v in raw_file.items() if k not in ("organisms", "default_organism")}
    raw = _merge(shared, blocks[name])

    paths = raw.get("paths", {})
    # Weight and lens locations come from environment variables named in the
    # file (e.g. ${UEA_ORGANISM_PATH}); unset ones fall back to the Hub ids.
    # UEA_RESULTS keeps fitted outputs off the code checkout; the organism's
    # sub-directory (paths.results, e.g. results/gemma) is kept under it.
    results_rel = Path(paths.get("results", "results"))
    results_root = _unset_to_none(os.environ.get("UEA_RESULTS"))
    if results_root:
        sub = results_rel.relative_to("results") if results_rel.parts[:1] == ("results",) \
            else results_rel
        results_dir = Path(results_root) / sub
    else:
        results_dir = root / results_rel
    # UEA_ARTIFACTS moves the downloaded lens out of the clone (paths.artifacts, default artifacts/).
    artifacts_root = _unset_to_none(os.environ.get("UEA_ARTIFACTS"))
    artifacts_dir = Path(artifacts_root) if artifacts_root else root / paths.get("artifacts", "artifacts")
    return ExperimentConfig(
        organism_name=name,
        chat_format=raw["chat_format"],
        n_layers=int(raw["n_layers"]),
        lens=LensSpec(**raw["lens"]),
        base=ModelSpec(**raw["models"]["base"]),
        organism=ModelSpec(**raw["models"]["organism"]),
        marker=MarkerSpec(**raw["marker"]),
        readout=ReadoutSpec(**raw["readout"]),
        lens_mode=raw.get("lens_mode", "shared"),
        prompts_file=root / raw["prompts"]["file"],
        experiments_file=root / raw["experiments"],
        artifacts_dir=artifacts_dir,
        results_dir=results_dir,
        raw=raw,
    )


def experiments_path(organism: str | None = None, path: str | Path = DEFAULT_CONFIG) -> Path:
    """The cell registry (configs/experiments*.yaml) of the organism's block."""
    return load_config(path, organism).experiments_file
