"""Contract tests for the ClinicalExtraction schema."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from ml.schemas import clinical_extraction as ce
from ml.schemas.clinical_extraction import (
    CLINICAL_SECTIONS,
    MAX_ITEM_CHARS,
    MAX_ITEMS,
    ClinicalExtraction,
    Medication,
)
from pydantic import ValidationError

VALID: dict[str, Any] = {
    "symptoms": ["chest pain", "dyspnoea"],
    "diagnoses": ["acute myocardial infarction"],
    "medications": [
        {"name": "aspirin", "dose": "300 mg", "route": "oral", "frequency": "once"},
        {"name": "heparin", "dose": None, "route": "IV", "frequency": None},
    ],
    "red_flags": ["ST elevation"],
}


def _payload(**overrides: Any) -> dict[str, Any]:
    data = copy.deepcopy(VALID)
    data.update(overrides)
    return data


def test_valid_payload_round_trips() -> None:
    model = ClinicalExtraction.model_validate(VALID)
    assert model.medications[1].dose is None
    assert json.loads(model.model_dump_json()) == VALID


def test_valid_json_string_payload() -> None:
    model = ClinicalExtraction.model_validate_json(json.dumps(VALID))
    assert model.symptoms == ["chest pain", "dyspnoea"]


def test_all_sections_empty_is_valid() -> None:
    model = ClinicalExtraction.model_validate(
        {"symptoms": [], "diagnoses": [], "medications": [], "red_flags": []}
    )
    assert model.medications == []


def test_whitespace_is_stripped() -> None:
    model = ClinicalExtraction.model_validate(_payload(symptoms=["  fever  "]))
    assert model.symptoms == ["fever"]


@pytest.mark.parametrize("section", CLINICAL_SECTIONS)
def test_missing_section_rejected(section: str) -> None:
    data = _payload()
    del data[section]
    with pytest.raises(ValidationError) as exc:
        ClinicalExtraction.model_validate(data)
    assert exc.value.errors()[0]["type"] == "missing"


def test_unknown_top_level_key_rejected() -> None:
    with pytest.raises(ValidationError) as exc:
        ClinicalExtraction.model_validate(_payload(allergies=["penicillin"]))
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


@pytest.mark.parametrize(
    "bad",
    [
        {"symptoms": "chest pain"},  # str instead of list
        {"symptoms": [1, 2]},  # strict: no int -> str coercion
        {"diagnoses": [""]},  # empty item
        {"diagnoses": ["   "]},  # whitespace-only item
        {"red_flags": None},  # null section
        {"symptoms": ["x" * (MAX_ITEM_CHARS + 1)]},  # runaway item
        {"symptoms": ["s"] * (MAX_ITEMS + 1)},  # runaway list
    ],
)
def test_invalid_sections_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ClinicalExtraction.model_validate(_payload(**bad))


def test_medication_requires_all_keys() -> None:
    with pytest.raises(ValidationError) as exc:
        ClinicalExtraction.model_validate(_payload(medications=[{"name": "aspirin"}]))
    missing = {e["loc"][-1] for e in exc.value.errors() if e["type"] == "missing"}
    assert missing == {"dose", "route", "frequency"}


@pytest.mark.parametrize(
    "med",
    [
        {"name": "", "dose": None, "route": None, "frequency": None},
        {"name": "aspirin", "dose": 300, "route": None, "frequency": None},
        {"name": "aspirin", "dose": None, "route": None, "frequency": None, "notes": "x"},
        "aspirin 300 mg",
    ],
)
def test_invalid_medication_rejected(med: Any) -> None:
    with pytest.raises(ValidationError):
        ClinicalExtraction.model_validate(_payload(medications=[med]))


def test_models_are_immutable() -> None:
    med = Medication.model_validate(VALID["medications"][0])
    with pytest.raises(ValidationError):
        med.name = "ibuprofen"  # type: ignore[misc]


def test_json_schema_shape() -> None:
    schema = ce.json_schema()
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["$id"] == ce.SCHEMA_ID
    assert schema["additionalProperties"] is False
    assert sorted(schema["required"]) == sorted(CLINICAL_SECTIONS)
    med = schema["$defs"]["Medication"]
    assert med["additionalProperties"] is False
    assert sorted(med["required"]) == ["dose", "frequency", "name", "route"]


def test_committed_schema_in_sync() -> None:
    """Fails if the Pydantic model changed without regenerating the committed file."""
    committed = ce.SCHEMA_PATH.read_text(encoding="utf-8")
    assert committed == ce.canonical_schema_text(), (
        "Run: uv run python -m ml.schemas.clinical_extraction --write"
    )


def test_schema_hash_is_stable() -> None:
    assert ce.schema_sha256() == ce.schema_sha256()
    assert len(ce.schema_sha256()) == 64


def test_cli_check_passes() -> None:
    assert ce.main(["--check"]) == 0
