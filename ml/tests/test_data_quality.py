"""Extraction schema validity, mix cap, golden-set rules and formatting (fixtures + real data)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml.data.clean import normalize_text
from ml.data.format import (
    Example,
    dumps_canonical,
    extraction_target,
    format_extraction,
    format_qa,
    infer_route,
    map_summary_to_extraction,
)
from ml.data.golden import GoldenSetError, select_golden, write_golden
from ml.data.sources.base import SourceRecord
from ml.schemas.clinical_extraction import ClinicalExtraction
from ml.tests.data_fixtures import run_fixture_pipeline

ROOT = Path(__file__).resolve().parents[1]
REAL_ARTIFACTS = ROOT / "data" / "artifacts"
REAL_GOLDEN = ROOT / "eval" / "golden"
HAVE_REAL = (REAL_ARTIFACTS / "train.jsonl").exists()


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --- normalisation / mapping units -----------------------------------------------------------
def test_normalize_text_fixes_mojibake_and_is_idempotent() -> None:
    raw = "2.5â\u0080\u009310 mg\x07  daily\r\n\r\n\r\n\r\nnext​ line "
    once = normalize_text(raw)
    assert once == "2.5–10 mg daily\n\nnext line"
    assert normalize_text(once) == once


def test_summary_mapping_produces_valid_extraction() -> None:
    summary = {
        "symptoms": [
            {"name of symptom": "Chest pain"},
            {"name of symptom": "None"},
            {"name of symptom": "chest pain"},
        ],
        "diagnosis tests": [{"condition": "Myocardial infarction"}],
        "treatments": [
            {"name": "Aspirin", "dosage": "300 mg", "frequency": "once", "details": "oral"},
            {"name": "Physiotherapy", "dosage": "None", "frequency": "None"},
            {
                "name": "Heparin",
                "dosage": "5000 IU",
                "frequency": "None",
                "details": "given intravenously",
                "related condition": "Thrombosis",
            },
        ],
    }
    payload = map_summary_to_extraction(summary)
    model = ClinicalExtraction.model_validate(payload)
    assert model.symptoms == ["Chest pain"]
    assert model.diagnoses == ["Myocardial infarction", "Thrombosis"]
    assert [m.name for m in model.medications] == ["Aspirin", "Heparin"]
    assert model.medications[1].route == "intravenous" and model.medications[1].frequency is None
    assert set(model.red_flags) == {"Chest pain", "Myocardial infarction"}


def test_route_inference() -> None:
    assert infer_route("Metformin tablets") == "oral"
    assert infer_route("insulin", "10 units s.c.") == "subcutaneous"
    assert infer_route("unknown") is None


def test_extraction_target_is_canonical_json() -> None:
    rec = SourceRecord(
        "augmented_notes",
        "1",
        {
            "note": "Patient with fever.",
            "summary": {"symptoms": [{"name of symptom": "fever"}]},
        },
    )
    ex = format_extraction(rec, "augmented_notes", "MIT")
    assert isinstance(ex, Example)
    target = ex.messages[-1]["content"]
    assert target == dumps_canonical(json.loads(target))
    assert extraction_target(ex).symptoms == ["fever"]
    assert [m["role"] for m in ex.messages] == ["system", "user", "assistant"]
    assert (ex.record_id, ex.task, ex.licence) == ("augmented_notes:1", "extraction", "MIT")


def test_empty_or_unparsable_summary_is_dropped() -> None:
    for summary in (None, {"symptoms": [{"name of symptom": "None"}]}):
        rec = SourceRecord("augmented_notes", "1", {"note": "x", "summary": summary})
        assert not isinstance(format_extraction(rec, "augmented_notes", "MIT"), Example)


def test_qa_keeps_ground_truth_contexts() -> None:
    rec = SourceRecord(
        "pubmedqa",
        "7",
        {
            "question": "Does X work?",
            "contexts": ["c1", "c2"],
            "long_answer": "It does.",
            "final_decision": "yes",
        },
    )
    ex = format_qa(rec, "pubmedqa_labeled", "MIT")
    assert isinstance(ex, Example)
    assert ex.metadata["contexts"] == ["c1", "c2"]
    assert ex.messages[-1]["content"].endswith("Answer: yes")


# --- golden rules ----------------------------------------------------------------------------
def _qa(i: int, split: str = "test", source: str = "pubmedqa_artificial") -> Example:
    return Example(
        f"{source}:{i}",
        source,
        str(i),
        "qa",
        "MIT",
        [{"role": "user", "content": str(i)}],
        split=split,
    )


def test_golden_only_from_test_and_prefers_sources(tmp_path: Path) -> None:
    pool = [_qa(i) for i in range(5)] + [_qa(i + 10, source="pubmedqa_labeled") for i in range(2)]
    chosen = select_golden(pool, {"qa": 3}, 42, {"qa": ["pubmedqa_labeled"]})["qa"]
    assert [e.source for e in chosen[:2]] == ["pubmedqa_labeled"] * 2
    with pytest.raises(GoldenSetError):
        select_golden([_qa(1, split="train")], {"qa": 1}, 42)
    with pytest.raises(GoldenSetError):
        select_golden(pool, {"qa": 50}, 42)


def test_frozen_golden_refuses_silent_change(tmp_path: Path) -> None:
    first = select_golden([_qa(i) for i in range(5)], {"qa": 2}, 42)
    assert write_golden(first, tmp_path).status == "created"
    assert write_golden(first, tmp_path).status == "verified"
    other = select_golden([_qa(i) for i in range(5)], {"qa": 2}, 7)
    if [e.record_id for e in other["qa"]] != [e.record_id for e in first["qa"]]:
        with pytest.raises(GoldenSetError):
            write_golden(other, tmp_path)
        assert write_golden(other, tmp_path, rebuild=True).status == "rebuilt"


# --- pipeline-level invariants (fixtures) ----------------------------------------------------
def test_fixture_extraction_validity_and_mix_cap(tmp_path: Path) -> None:
    result = run_fixture_pipeline(tmp_path)
    m = result.manifest
    assert m["audits"]["extraction_targets_invalid"] == 0
    assert m["audits"]["extraction_targets_checked"] > 0
    assert m["mix"]["train_share"] <= m["mix"]["max_share"]
    assert m["mix"]["capped_out"] > 0  # fixtures have more meadow than the cap allows
    for record in _read(result.golden.files["extraction"]):
        ClinicalExtraction.model_validate(record["reference"])


# --- real artifacts (skipped until `make data` has run) ---------------------------------------
@pytest.mark.skipif(not HAVE_REAL, reason="real artifacts not built (make data)")
def test_real_extraction_targets_are_100pct_schema_valid() -> None:
    files = [REAL_ARTIFACTS / f"{n}.jsonl" for n in ("train", "val", "test")]
    files.append(REAL_GOLDEN / "extraction.jsonl")
    checked = 0
    for path in files:
        for record in _read(path):
            if record["task"] == "extraction":
                extraction_target(Example.from_record(record))
                checked += 1
    assert checked > 0


@pytest.mark.skipif(not HAVE_REAL, reason="real artifacts not built (make data)")
def test_real_medical_meadow_share_within_cap() -> None:
    train = _read(REAL_ARTIFACTS / "train.jsonl")
    share = sum(r["task"] == "instruction_mix" for r in train) / len(train)
    assert share <= 0.20


@pytest.mark.skipif(not HAVE_REAL, reason="real artifacts not built (make data)")
def test_real_golden_sizes_and_qa_contexts() -> None:
    sizes = {t: len(_read(REAL_GOLDEN / f"{t}.jsonl")) for t in ("soap", "extraction", "qa")}
    assert sizes == {"soap": 100, "extraction": 120, "qa": 80}
    assert all(r["metadata"]["contexts"] for r in _read(REAL_GOLDEN / "qa.jsonl"))
