"""Split determinism, ratio distribution and byte-identical manifests (offline fixtures)."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from ml.data.manifest import percentile, token_stats
from ml.data.split import assign_split, bucket, cap_task_share
from ml.tests.data_fixtures import fixture_config, run_fixture_pipeline


def test_bucket_matches_documented_formula() -> None:
    expected = int(hashlib.sha256(b"abc:42").hexdigest(), 16) % 100
    assert bucket("abc", 42) == expected


def test_split_assignment_is_deterministic_and_seed_dependent() -> None:
    ids = [f"id-{i}" for i in range(500)]
    first = [assign_split(i, 42) for i in ids]
    assert first == [assign_split(i, 42) for i in ids]
    assert first != [assign_split(i, 7) for i in ids]


def test_split_ratio_distribution() -> None:
    counts = Counter(assign_split(f"rec-{i}", 42) for i in range(20_000))
    assert counts["train"] / 20_000 == pytest.approx(0.90, abs=0.01)
    assert counts["val"] / 20_000 == pytest.approx(0.05, abs=0.005)
    assert counts["test"] / 20_000 == pytest.approx(0.05, abs=0.005)


def test_split_thresholds_boundaries() -> None:
    for sid in (f"x{i}" for i in range(2000)):
        b, s = bucket(sid, 42), assign_split(sid, 42)
        assert s == ("train" if b < 90 else "val" if b < 95 else "test")


def test_percentile_and_histogram() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([], 95) == 0
    stats = token_stats([10, 200, 3000], [0, 128, 2048])
    assert stats["histogram"] == {"00000-00128": 1, "00128-02048": 1, ">=02048": 1}
    assert (stats["min"], stats["max"]) == (10, 3000)


def test_mix_cap_is_deterministic_and_respects_share() -> None:
    from ml.data.format import Example

    def ex(i: int, task: str) -> Example:
        return Example(f"s:{i}", "s", str(i), task, "MIT", [])

    train = [ex(i, "soap") for i in range(80)] + [ex(i + 100, "instruction_mix") for i in range(60)]
    kept, dropped = cap_task_share(train, "instruction_mix", 0.2, 42)
    share = sum(e.task == "instruction_mix" for e in kept) / len(kept)
    assert share <= 0.2 and len(dropped) == 40
    again, _ = cap_task_share(train, "instruction_mix", 0.2, 42)
    assert [e.record_id for e in kept] == [e.record_id for e in again]


def test_pipeline_outputs_and_manifest_are_byte_identical(tmp_path: Path) -> None:
    first = run_fixture_pipeline(tmp_path / "a")
    manifest_a = first.manifest_path.read_bytes()
    split_a = {n: p.read_bytes() for n, p in first.split_files.items()}

    # Clean everything (incl. raw cache + golden) and rebuild in a different directory.
    shutil.rmtree(tmp_path / "a")
    second = run_fixture_pipeline(tmp_path / "a")
    assert second.manifest_path.read_bytes() == manifest_a
    assert first.manifest_sha256 == second.manifest_sha256
    assert {n: p.read_bytes() for n, p in second.split_files.items()} == split_a

    # A re-run over existing outputs verifies (not rewrites) the frozen golden set.
    third = run_fixture_pipeline(tmp_path / "a")
    assert third.golden.status == "verified"
    assert third.manifest_sha256 == first.manifest_sha256


def test_manifest_has_no_volatile_fields(tmp_path: Path) -> None:
    result = run_fixture_pipeline(tmp_path)
    text = result.manifest_path.read_text(encoding="utf-8")
    assert "fetched_at" not in text and str(tmp_path) not in text
    m = json.loads(text)
    assert m["counts"]["splits"]["train"]["total"] > 0
    assert [f["path"] for f in m["files"]] == sorted(f["path"] for f in m["files"])
    assert m["dedupe"]["exact_removed"] >= 1 and m["dedupe"]["near_removed"] >= 1


def test_config_hash_changes_with_config(tmp_path: Path) -> None:
    a = fixture_config()
    b = fixture_config(split={"seed": 7, "train_lt": 90, "val_lt": 95})
    assert a.sha256() != b.sha256()
