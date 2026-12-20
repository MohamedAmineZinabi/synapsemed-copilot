"""Offline tests for dataset source loaders (fixture rows, no network)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest
from ml.data.sources import (
    SOURCES,
    augmented_notes,
    get_loader,
    medical_meadow,
    pubmedqa,
    soap_dialogue,
)
from ml.data.sources.base import SourceInfo, cache_path_for

AUG_ROWS = [
    {
        "idx": "155216",
        "note": "  A 16-year-old girl presented with neck pain after olanzapine.  ",
        "full_note": "...",
        "conversation": "Doctor: Hi.",
        "summary": json.dumps({"symptoms": [{"name of symptom": "neck pain"}]}),
    },
    {"idx": "2", "note": "", "summary": "{}"},  # dropped: empty note
    {"idx": "3", "note": "Another note.", "summary": "not json"},
]
SOAP_ROWS = [
    {"dialogue": "Doctor: Hello.\nPatient: Cough.", "soap": "S: cough\nO: -\nA: URTI\nP: rest"},
    {"dialogue": "Doctor: Hi.", "soap": ""},  # dropped
]
PQA_ROWS = [
    {
        "pubid": 21645374,
        "question": "Do mitochondria play a role?",
        "context": {"contexts": ["Ctx 1.", " "], "labels": ["BACKGROUND"], "meshes": ["Cell"]},
        "long_answer": "Yes, they do.",
        "final_decision": "YES",
    },
    {"pubid": 9, "question": "No context?", "context": {"contexts": []}},  # dropped
]
MEADOW_ROWS = [
    {"instruction": "Answer this question truthfully", "input": "What is X?", "output": "X is Y."},
    {"instruction": "Answer", "input": "", "output": "orphan"},  # dropped
]


def _fetcher(rows: list[dict[str, Any]], calls: list[SourceInfo] | None = None) -> Any:
    def fetch(info: SourceInfo, limit: int | None) -> Iterable[Mapping[str, Any]]:
        if calls is not None:
            calls.append(info)
        return rows[:limit] if limit is not None else rows

    return fetch


def test_registry_lists_all_sources() -> None:
    assert set(SOURCES) == {"soap_dialogue", "augmented_notes", "pubmedqa", "medical_meadow"}
    with pytest.raises(KeyError):
        get_loader("mtsamples")


@pytest.mark.parametrize("module", list(SOURCES.values()))
def test_every_source_declares_provenance(module: Any) -> None:
    info: SourceInfo = module.INFO
    assert info.hf_repo and info.license and info.homepage and info.tasks
    assert len(info.revision) == 40, "pin an exact HF commit for reproducibility"


def test_augmented_notes_normalize_and_cache(tmp_path: Path) -> None:
    result = augmented_notes.load(limit=3, raw_dir=tmp_path, fetch_rows=_fetcher(AUG_ROWS))
    assert [r.source_id for r in result.records] == ["155216", "3"]
    first = result.records[0]
    assert first.fields["note"].startswith("A 16-year-old")  # stripped
    assert first.fields["summary"] == {"symptoms": [{"name of symptom": "neck pain"}]}
    assert result.records[1].fields["summary"] is None  # unparsable summary tolerated
    assert not result.from_cache

    meta = json.loads(result.cache_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["n_records"] == 2 and meta["n_dropped"] == 1
    assert meta["source"]["license"].startswith("MIT")
    assert meta["sha256"] == result.sha256


def test_cache_is_reused_without_fetching(tmp_path: Path) -> None:
    calls: list[SourceInfo] = []
    first = augmented_notes.load(limit=3, raw_dir=tmp_path, fetch_rows=_fetcher(AUG_ROWS, calls))
    second = augmented_notes.load(limit=3, raw_dir=tmp_path, fetch_rows=_fetcher(AUG_ROWS, calls))
    assert len(calls) == 1
    assert second.from_cache and second.records == first.records and second.sha256 == first.sha256


def test_refresh_bypasses_cache(tmp_path: Path) -> None:
    calls: list[SourceInfo] = []
    augmented_notes.load(limit=3, raw_dir=tmp_path, fetch_rows=_fetcher(AUG_ROWS, calls))
    augmented_notes.load(
        limit=3, raw_dir=tmp_path, refresh=True, fetch_rows=_fetcher(AUG_ROWS, calls)
    )
    assert len(calls) == 2


def test_limit_controls_sample_and_cache_name(tmp_path: Path) -> None:
    result = augmented_notes.load(limit=1, raw_dir=tmp_path, fetch_rows=_fetcher(AUG_ROWS))
    assert len(result.records) == 1
    assert result.cache_path.name == "default__train__1.jsonl"
    assert cache_path_for(augmented_notes.INFO, None, tmp_path).name == "default__train__all.jsonl"


def test_invalid_limit_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        augmented_notes.load(limit=0, raw_dir=tmp_path, fetch_rows=_fetcher(AUG_ROWS))


def test_cache_is_deterministic(tmp_path: Path) -> None:
    a = augmented_notes.load(limit=3, raw_dir=tmp_path / "a", fetch_rows=_fetcher(AUG_ROWS))
    b = augmented_notes.load(limit=3, raw_dir=tmp_path / "b", fetch_rows=_fetcher(AUG_ROWS))
    assert a.sha256 == b.sha256


def test_soap_dialogue(tmp_path: Path) -> None:
    calls: list[SourceInfo] = []
    result = soap_dialogue.load(
        split="validation", raw_dir=tmp_path, fetch_rows=_fetcher(SOAP_ROWS, calls)
    )
    assert calls[0].split == "validation"
    assert len(result.records) == 1
    rec = result.records[0]
    assert len(rec.source_id) == 16 and rec.fields["soap"].startswith("S:")
    # content-hash ids are stable
    assert soap_dialogue.normalize(SOAP_ROWS[0]) == rec
    with pytest.raises(ValueError):
        soap_dialogue.load(split="dev", raw_dir=tmp_path, fetch_rows=_fetcher(SOAP_ROWS))


def test_pubmedqa(tmp_path: Path) -> None:
    calls: list[SourceInfo] = []
    result = pubmedqa.load(raw_dir=tmp_path, fetch_rows=_fetcher(PQA_ROWS, calls))
    assert calls[0].hf_config == "pqa_labeled"
    [rec] = result.records
    assert rec.source_id == "21645374"
    assert rec.fields["contexts"] == ["Ctx 1."]
    assert rec.fields["final_decision"] == "yes"
    with pytest.raises(ValueError):
        pubmedqa.load(config="bogus", raw_dir=tmp_path, fetch_rows=_fetcher(PQA_ROWS))


def test_pubmedqa_unknown_decision_becomes_none() -> None:
    row = dict(PQA_ROWS[0], final_decision="perhaps")
    rec = pubmedqa.normalize(row)
    assert rec is not None and rec.fields["final_decision"] is None


def test_medical_meadow_subsets(tmp_path: Path) -> None:
    calls: list[SourceInfo] = []
    result = medical_meadow.load(
        subset="flashcards", raw_dir=tmp_path, fetch_rows=_fetcher(MEADOW_ROWS, calls)
    )
    assert calls[0].hf_repo == "medalpaca/medical_meadow_medical_flashcards"
    assert [r.source for r in result.records] == ["medical_meadow_flashcards"]
    assert "medical_meadow_flashcards" in str(result.cache_path)
    with pytest.raises(ValueError):
        medical_meadow.load(subset="pubmed", raw_dir=tmp_path, fetch_rows=_fetcher(MEADOW_ROWS))


def test_every_source_declares_a_data_file() -> None:
    from ml.data.sources.base import data_file_for

    assert data_file_for(soap_dialogue.INFO) == "train.json"
    assert data_file_for(pubmedqa.INFO) == "pqa_labeled/train-00000-of-00001.parquet"
    for module in SOURCES.values():
        assert module.INFO.data_file and module.INFO.file_format in {"jsonl", "json", "parquet"}


def test_local_file_readers(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ml.data.sources.base import _iter_local_file

    rows = [{"a": 1}, {"a": 2}]
    jsonl = tmp_path / "x.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    arr = tmp_path / "x.json"
    arr.write_text(json.dumps(rows), encoding="utf-8")
    parquet = tmp_path / "x.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)

    for path, fmt in ((jsonl, "jsonl"), (arr, "json"), (parquet, "parquet")):
        assert list(_iter_local_file(path, fmt)) == rows
