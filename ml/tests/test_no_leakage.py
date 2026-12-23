"""No exact or near-duplicate (MinHash, J >= 0.85) overlap across train/val/test/golden.

Runs on the offline fixture pipeline always, and additionally on the real artifacts in
ml/data/artifacts/ when they have been built (`make data`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml.data.clean import DedupeDoc, cross_overlap, deduplicate, jaccard, shingles
from ml.data.config import load_config
from ml.data.format import Example
from ml.tests.data_fixtures import run_fixture_pipeline

REAL_ARTIFACTS = Path(__file__).resolve().parents[1] / "data" / "artifacts"
REAL_GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden"
DEDUPE = load_config().dedupe


def _read(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as fh:
        return [Example.from_record(json.loads(line)) for line in fh if line.strip()]


def _docs(items: list[Example]) -> list[DedupeDoc]:
    return [DedupeDoc(e.record_id, e.prompt_text()) for e in items]


def _assert_no_leakage(splits: dict[str, list[Example]], golden: list[Example]) -> None:
    ids = {n: {e.record_id for e in xs} for n, xs in splits.items()}
    assert not ids["train"] & ids["val"] and not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert {e.record_id for e in golden} <= ids["test"], "golden must come only from test"
    source_ids = {n: {(e.source, e.source_id) for e in xs} for n, xs in splits.items()}
    assert not source_ids["train"] & (source_ids["val"] | source_ids["test"])
    train = _docs(splits["train"])
    for other in (splits["val"], splits["test"], golden):
        assert cross_overlap(train, _docs(other), DEDUPE) == {"exact": 0, "near": 0}
    assert cross_overlap(_docs(splits["val"]), _docs(splits["test"]), DEDUPE) == {
        "exact": 0,
        "near": 0,
    }


def test_minhash_detects_near_duplicates() -> None:
    base = " ".join(f"token{i}" for i in range(200))
    near = base.replace("token199", "other")
    far = " ".join(f"other{i}" for i in range(200))
    assert jaccard(shingles(base), shingles(near)) >= 0.85
    result = deduplicate(
        [
            DedupeDoc("a", base),
            DedupeDoc("b", near),
            DedupeDoc("c", far),
            DedupeDoc("d", base.upper()),
        ],
        DEDUPE,
    )
    assert result.kept == ["a", "c"]
    assert result.exact_dups == {"d": "a"}
    assert result.near_dups["b"][0] == "a"


def test_dedupe_tie_break_is_order_independent() -> None:
    docs = [DedupeDoc(k, "same words in this text here") for k in ("z:1", "a:2", "m:3")]
    assert deduplicate(docs, DEDUPE).kept == ["a:2"]
    assert deduplicate(list(reversed(docs)), DEDUPE).kept == ["a:2"]


def test_fixture_pipeline_has_no_leakage(tmp_path: Path) -> None:
    result = run_fixture_pipeline(tmp_path)
    splits = {n: _read(p) for n, p in result.split_files.items()}
    golden = [e for p in result.golden.files.values() for e in _read(p)]
    _assert_no_leakage(splits, golden)
    assert result.manifest["audits"]["leakage"]["golden_outside_test"] == 0


@pytest.mark.skipif(
    not (REAL_ARTIFACTS / "train.jsonl").exists(), reason="real artifacts not built (make data)"
)
def test_real_artifacts_have_no_leakage() -> None:
    splits = {n: _read(REAL_ARTIFACTS / f"{n}.jsonl") for n in ("train", "val", "test")}
    golden = [e for p in sorted(REAL_GOLDEN.glob("*.jsonl")) for e in _read(p)]
    assert golden, "golden set missing"
    _assert_no_leakage(splits, golden)
