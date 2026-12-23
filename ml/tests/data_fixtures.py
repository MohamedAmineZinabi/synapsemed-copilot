"""Offline synthetic fixtures for the Day 3 data-pipeline tests (no network, no tokenizer)."""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ml.data.clean import whitespace_token_counter
from ml.data.config import DataConfig, load_config, parse_config
from ml.data.pipeline import PipelineResult, run_pipeline
from ml.data.sources.base import RowFetcher, SourceInfo

_VOCAB = [f"w{i:04d}" for i in range(4000)]
N_PER_SOURCE = 160


def _words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(_VOCAB) for _ in range(n))


def _summary(rng: random.Random, i: int) -> str:
    return json.dumps(
        {
            "symptoms": [{"name of symptom": f"symptom {i}"}, {"name of symptom": "chest pain"}],
            "diagnosis tests": [{"condition": f"condition {i}"}, {"condition": "None"}],
            "treatments": [
                {
                    "name": f"drug{i} tablets",
                    "dosage": "5 mg",
                    "frequency": "daily",
                    "related condition": "None",
                    "details": "None",
                },
                {"name": "physiotherapy", "dosage": "None", "frequency": "None"},
            ],
        }
    )


def _rows(key: str, n: int) -> list[dict[str, Any]]:
    rng = random.Random(f"fixture:{key}")
    rows: list[dict[str, Any]] = []
    for i in range(n):
        if key == "augmented_notes":
            rows.append(
                {
                    "idx": str(1000 + i),
                    "note": _words(rng, 70),
                    "conversation": "",
                    "summary": _summary(rng, i),
                }
            )
        elif key == "soap_dialogue":
            rows.append(
                {
                    "dialogue": "Doctor: " + _words(rng, 60),
                    "soap": "S: a\nO: b\nA: c\nP: " + _words(rng, 8),
                }
            )
        elif key.startswith("pubmedqa"):
            base = 10_000 if key.endswith("labeled") else 50_000
            rows.append(
                {
                    "pubid": base + i,
                    "question": _words(rng, 12) + "?",
                    "context": {"contexts": [_words(rng, 40)], "labels": ["X"], "meshes": []},
                    "long_answer": _words(rng, 20),
                    "final_decision": ("yes", "no", "maybe")[i % 3],
                }
            )
        else:
            rows.append(
                {
                    "instruction": "Answer.",
                    "input": _words(rng, 15) + "?",
                    "output": _words(rng, 30),
                }
            )
    if key == "augmented_notes":
        # exact duplicate (whitespace/case variant) and a near duplicate (1 word changed)
        dup = dict(rows[0], idx="9990", note="  " + rows[0]["note"].upper() + "  ")
        near_words = rows[1]["note"].split()
        near_words[-1] = "changed"
        near = dict(rows[1], idx="9991", note=" ".join(near_words))
        rows += [dup, near]
    return rows


def fixture_fetchers(cfg: DataConfig) -> dict[str, RowFetcher]:
    def make(key: str) -> RowFetcher:
        def fetch(info: SourceInfo, limit: int | None) -> Iterator[Mapping[str, Any]]:
            rows = _rows(key, N_PER_SOURCE)
            yield from rows[:limit] if limit else rows

        return fetch

    return {spec.key: make(spec.key) for spec in cfg.sources}


def fixture_config(**overrides: Any) -> DataConfig:
    raw = copy.deepcopy(load_config().raw)
    for src in raw["sources"]:
        src["limit"] = None
    raw["golden"]["sizes"] = {"soap": 2, "extraction": 2, "qa": 2}
    raw["mix"]["target_train_size"] = {"min": 1, "max": 100_000}
    raw["filters"]["min_tokens"] = 20
    for key, value in overrides.items():
        raw[key] = value
    return parse_config(raw)


def run_fixture_pipeline(tmp: Path, cfg: DataConfig | None = None) -> PipelineResult:
    cfg = cfg or fixture_config()
    return run_pipeline(
        cfg,
        token_counter=whitespace_token_counter(),
        fetchers=fixture_fetchers(cfg),
        raw_dir=tmp / "raw",
        artifacts_dir=tmp / "artifacts",
        golden_dir=tmp / "golden",
        git_sha="test",
    )
