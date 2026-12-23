"""Typed loader for ml/configs/data.yaml."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "ml" / "configs" / "data.yaml"
TASKS = ("soap", "extraction", "qa", "instruction_mix")


@dataclass(frozen=True)
class SourceSpec:
    key: str
    loader: str
    task: str
    revision: str
    limit: int | None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DataConfig:
    raw: dict[str, Any]
    sources: tuple[SourceSpec, ...]
    path: Path

    # -- convenience accessors -------------------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["split"]["seed"])

    @property
    def split(self) -> dict[str, int]:
        return {k: int(v) for k, v in self.raw["split"].items()}

    @property
    def filters(self) -> dict[str, Any]:
        return dict(self.raw["filters"])

    @property
    def dedupe(self) -> dict[str, Any]:
        return dict(self.raw["dedupe"])

    @property
    def mix(self) -> dict[str, Any]:
        return dict(self.raw["mix"])

    @property
    def golden(self) -> dict[str, Any]:
        return dict(self.raw["golden"])

    @property
    def tokenizer(self) -> dict[str, Any]:
        return dict(self.raw["tokenizer"])

    @property
    def scrubber(self) -> str:
        return str(self.raw.get("phi", {}).get("scrubber", "none"))

    def artifacts_dir(self) -> Path:
        return resolve(self.raw["outputs"]["artifacts_dir"])

    def golden_dir(self) -> Path:
        return resolve(self.golden["output_dir"])

    def sha256(self) -> str:
        """Hash of the semantic config (key order / comments / whitespace do not matter)."""
        canonical = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def parse_config(raw: dict[str, Any], path: Path = DEFAULT_CONFIG) -> DataConfig:
    sources = []
    keys: set[str] = set()
    for item in raw["sources"]:
        spec = SourceSpec(
            key=item["key"],
            loader=item["loader"],
            task=item["task"],
            revision=item["revision"],
            limit=item.get("limit"),
            options=dict(item.get("options") or {}),
        )
        if spec.task not in TASKS:
            raise ValueError(f"source {spec.key}: unknown task {spec.task!r}")
        if spec.key in keys:
            raise ValueError(f"duplicate source key {spec.key!r}")
        keys.add(spec.key)
        sources.append(spec)
    split = raw["split"]
    if not 0 < split["train_lt"] < split["val_lt"] < 100:
        raise ValueError("split thresholds must satisfy 0 < train_lt < val_lt < 100")
    share = raw["mix"]["instruction_mix_max_share"]
    if not 0 <= share < 1:
        raise ValueError("instruction_mix_max_share must be in [0, 1)")
    return DataConfig(raw=raw, sources=tuple(sources), path=path)


def load_config(path: str | Path = DEFAULT_CONFIG) -> DataConfig:
    p = resolve(path)
    with p.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return parse_config(raw, p)
