"""Schema-first contract for structured clinical entity extraction.

`ClinicalExtraction` is the single source of truth for the extraction task. It is used to:
  * validate model outputs (`schema_pass_rate` in ml/eval/metrics/json_metrics.py),
  * render the JSON Schema shipped to constrained decoders (vLLM / Ollama `format`),
  * canonicalise training targets (Day 3).

Design choices:
  * Every key is REQUIRED (lists may be empty, medication attributes may be null) so outputs
    are canonical and the schema works unchanged with constrained decoding.
  * `extra="forbid"` + `strict=True`: no unknown keys, no type coercion (e.g. 5 -> "5").
  * Bounded lengths guard against runaway generations being counted as valid.

Regenerate the committed schema after changing the models:
    uv run python -m ml.schemas.clinical_extraction --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SCHEMA_VERSION = "1.0.0"
SCHEMA_ID = "https://synapsemed.local/schemas/clinical_extraction/1.0.0.json"
SCHEMA_PATH = Path(__file__).with_name("clinical_extraction.schema.json")

MAX_ITEM_CHARS = 200
MAX_ITEMS = 50

ClinicalTerm = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_ITEM_CHARS),
]
OptionalAttr = Annotated[
    str | None,
    Field(description="Null when the note does not state it."),
]

_MODEL_CONFIG = ConfigDict(extra="forbid", strict=True, frozen=True)


class Medication(BaseModel):
    """A medication mentioned in the note, with its administration details."""

    model_config = _MODEL_CONFIG

    name: ClinicalTerm = Field(description="Drug name as written (generic or brand).")
    dose: Annotated[str | None, StringConstraints(strip_whitespace=True, max_length=100)] = Field(
        description="Dose with unit, e.g. '500 mg'. Null if not stated."
    )
    route: Annotated[str | None, StringConstraints(strip_whitespace=True, max_length=50)] = Field(
        description="Route, e.g. 'oral', 'IV'. Null if not stated."
    )
    frequency: Annotated[str | None, StringConstraints(strip_whitespace=True, max_length=100)] = (
        Field(description="Frequency, e.g. 'twice daily'. Null if not stated.")
    )


class ClinicalExtraction(BaseModel):
    """Structured clinical entities extracted from a single clinical note."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        title="ClinicalExtraction",
        json_schema_extra={"$id": SCHEMA_ID, "x-schema-version": SCHEMA_VERSION},
    )

    symptoms: list[ClinicalTerm] = Field(
        max_length=MAX_ITEMS, description="Patient-reported or observed symptoms."
    )
    diagnoses: list[ClinicalTerm] = Field(
        max_length=MAX_ITEMS, description="Confirmed or working diagnoses."
    )
    medications: list[Medication] = Field(
        max_length=MAX_ITEMS, description="Medications with dose, route and frequency."
    )
    red_flags: list[ClinicalTerm] = Field(
        max_length=MAX_ITEMS,
        description="Findings that need urgent clinical attention (e.g. chest pain with dyspnoea).",
    )


#: Top-level clinical sections, in canonical order (used by `field_coverage`).
CLINICAL_SECTIONS: tuple[str, ...] = tuple(ClinicalExtraction.model_fields)


def json_schema() -> dict[str, Any]:
    """Return the canonical JSON Schema (draft 2020-12) for `ClinicalExtraction`."""
    schema = ClinicalExtraction.model_json_schema(mode="validation")
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}


def canonical_schema_text() -> str:
    """Deterministic serialisation (sorted keys, 2-space indent, trailing newline)."""
    return json.dumps(json_schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def schema_sha256() -> str:
    """Content hash of the canonical schema; logged with every eval / train run."""
    return hashlib.sha256(canonical_schema_text().encode("utf-8")).hexdigest()


def write_schema(path: Path = SCHEMA_PATH) -> Path:
    path.write_text(canonical_schema_text(), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the ClinicalExtraction JSON Schema.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Write the committed schema file.")
    group.add_argument("--check", action="store_true", help="Exit 1 if the file is stale.")
    args = parser.parse_args(argv)

    if args.write:
        print(f"wrote {write_schema()} (sha256={schema_sha256()})")
        return 0
    if args.check:
        current = SCHEMA_PATH.read_text(encoding="utf-8") if SCHEMA_PATH.exists() else ""
        if current != canonical_schema_text():
            print(f"{SCHEMA_PATH} is stale; run with --write", file=sys.stderr)
            return 1
        print("schema up to date")
        return 0
    sys.stdout.write(canonical_schema_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
