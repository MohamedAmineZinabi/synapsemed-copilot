"""Deterministic JSON-quality metrics for the structured extraction task.

Per prediction we record:
  * raw_json_valid   — the text parses as a JSON object exactly as generated
  * fenced           — the text was wrapped in a ```/```json markdown fence
  * json_valid       — parses as a JSON object after stripping an optional fence
  * schema_valid     — passes `ClinicalExtraction.model_validate`
  * field_coverage   — fraction of the 4 clinical sections present AND non-empty (0 if not JSON)

Aggregates are means over ALL predictions (an unparsable output counts as 0 everywhere), so
rates are comparable across models regardless of failure modes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import ValidationError

from ml.schemas.clinical_extraction import CLINICAL_SECTIONS, ClinicalExtraction

# A whole-response fence: optional language tag, content, closing fence. Surrounding
# whitespace is tolerated; surrounding prose is NOT (that is a format failure).
_FENCE_RE = re.compile(r"^\s*```[ \t]*(?:json|JSON)?[ \t]*\r?\n(?P<body>.*?)\r?\n?```\s*$", re.S)


@dataclass(frozen=True)
class PredictionEval:
    raw_json_valid: bool
    fenced: bool
    json_valid: bool
    schema_valid: bool
    field_coverage: float
    error: str | None = None
    parsed: dict[str, Any] | None = field(default=None, compare=False)

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record.pop("parsed")
        return record


def strip_fences(text: str) -> tuple[str, bool]:
    """Remove a single markdown code fence wrapping the whole response.

    Returns (content, was_fenced).
    """
    match = _FENCE_RE.match(text)
    if match:
        return match.group("body").strip(), True
    return text.strip(), False


def _load_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def field_coverage(obj: dict[str, Any] | None) -> float:
    """Fraction of clinical sections that are present and non-empty lists."""
    if not obj:
        return 0.0
    populated = sum(
        1 for key in CLINICAL_SECTIONS if isinstance(obj.get(key), list) and len(obj[key]) > 0
    )
    return populated / len(CLINICAL_SECTIONS)


def evaluate_prediction(text: str | None) -> PredictionEval:
    if not text or not text.strip():
        return PredictionEval(False, False, False, False, 0.0, error="empty_output")

    raw_obj = _load_object(text.strip())
    body, fenced = strip_fences(text)
    obj = raw_obj if raw_obj is not None else _load_object(body)

    if obj is None:
        return PredictionEval(
            raw_json_valid=False,
            fenced=fenced,
            json_valid=False,
            schema_valid=False,
            field_coverage=0.0,
            error="json_decode_error",
        )

    error: str | None = None
    try:
        ClinicalExtraction.model_validate(obj)
        schema_valid = True
    except ValidationError as exc:
        schema_valid = False
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"]) or "<root>"
        error = f"schema:{loc}:{first['type']}"

    return PredictionEval(
        raw_json_valid=raw_obj is not None,
        fenced=fenced,
        json_valid=True,
        schema_valid=schema_valid,
        field_coverage=field_coverage(obj),
        error=error,
        parsed=obj,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(evals: Iterable[PredictionEval]) -> dict[str, float]:
    items = list(evals)
    return {
        "n_predictions": float(len(items)),
        "json_validity_rate": _mean([float(e.json_valid) for e in items]),
        "raw_json_validity_rate": _mean([float(e.raw_json_valid) for e in items]),
        "fenced_rate": _mean([float(e.fenced) for e in items]),
        "schema_pass_rate": _mean([float(e.schema_valid) for e in items]),
        "field_coverage": _mean([e.field_coverage for e in items]),
    }
