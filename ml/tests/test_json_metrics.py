"""Unit tests for deterministic JSON-quality metrics."""

from __future__ import annotations

import json

import pytest
from ml.eval.metrics.json_metrics import (
    aggregate,
    evaluate_prediction,
    field_coverage,
    strip_fences,
)

VALID = {
    "symptoms": ["fever"],
    "diagnoses": [],
    "medications": [{"name": "paracetamol", "dose": "1 g", "route": "oral", "frequency": None}],
    "red_flags": [],
}
VALID_TEXT = json.dumps(VALID)


@pytest.mark.parametrize(
    ("text", "body", "fenced"),
    [
        ('```json\n{"a": 1}\n```', '{"a": 1}', True),
        ('```\n{"a": 1}\n```', '{"a": 1}', True),
        ('  ```JSON\r\n{"a": 1}\r\n```  \n', '{"a": 1}', True),
        ('{"a": 1}', '{"a": 1}', False),
        ('Here you go:\n```json\n{"a": 1}\n```', 'Here you go:\n```json\n{"a": 1}\n```', False),
    ],
)
def test_strip_fences(text: str, body: str, fenced: bool) -> None:
    assert strip_fences(text) == (body, fenced)


def test_raw_valid_json() -> None:
    ev = evaluate_prediction(VALID_TEXT)
    assert (ev.raw_json_valid, ev.fenced, ev.json_valid, ev.schema_valid) == (
        True,
        False,
        True,
        True,
    )
    assert ev.field_coverage == 0.5
    assert ev.error is None


def test_fenced_valid_json_counts_as_valid_but_not_raw() -> None:
    ev = evaluate_prediction(f"```json\n{VALID_TEXT}\n```")
    assert ev.json_valid and ev.schema_valid and ev.fenced
    assert not ev.raw_json_valid


def test_prose_wrapped_json_is_invalid() -> None:
    ev = evaluate_prediction(f"Sure! Here is the JSON: {VALID_TEXT}")
    assert not ev.json_valid
    assert ev.error == "json_decode_error"


@pytest.mark.parametrize("text", [None, "", "   "])
def test_empty_output(text: str | None) -> None:
    ev = evaluate_prediction(text)
    assert not ev.json_valid and ev.error == "empty_output" and ev.field_coverage == 0.0


def test_json_array_is_not_a_valid_object() -> None:
    ev = evaluate_prediction("[1, 2, 3]")
    assert not ev.json_valid


def test_json_valid_but_schema_invalid_reports_location() -> None:
    bad = dict(VALID, symptoms="fever")
    ev = evaluate_prediction(json.dumps(bad))
    assert ev.json_valid and not ev.schema_valid
    assert ev.error is not None and ev.error.startswith("schema:symptoms")
    # coverage is still measured on parsable-but-invalid output
    assert ev.field_coverage == 0.25


def test_truncated_json_is_invalid() -> None:
    assert not evaluate_prediction(VALID_TEXT[:-5]).json_valid


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (None, 0.0),
        ({}, 0.0),
        ({"symptoms": ["a"], "diagnoses": ["b"], "medications": [{}], "red_flags": ["c"]}, 1.0),
        ({"symptoms": "a", "diagnoses": [], "other": ["x"]}, 0.0),
    ],
)
def test_field_coverage(obj: dict[str, object] | None, expected: float) -> None:
    assert field_coverage(obj) == expected


def test_aggregate_rates() -> None:
    evals = [
        evaluate_prediction(VALID_TEXT),
        evaluate_prediction(f"```json\n{VALID_TEXT}\n```"),
        evaluate_prediction("not json"),
        evaluate_prediction(json.dumps(dict(VALID, extra=[]))),
    ]
    agg = aggregate(evals)
    assert agg["n_predictions"] == 4
    assert agg["json_validity_rate"] == 0.75
    assert agg["raw_json_validity_rate"] == 0.5
    assert agg["fenced_rate"] == 0.25
    assert agg["schema_pass_rate"] == 0.5
    assert agg["field_coverage"] == pytest.approx((0.5 + 0.5 + 0 + 0.5) / 4)


def test_aggregate_empty() -> None:
    assert aggregate([])["json_validity_rate"] == 0.0


def test_to_record_excludes_parsed_payload() -> None:
    record = evaluate_prediction(VALID_TEXT).to_record()
    assert "parsed" not in record and record["schema_valid"] is True
