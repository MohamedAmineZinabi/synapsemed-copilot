"""Canonical ChatML formatting for every task, reusing ml/prompts.py.

Each source record becomes an `Example` with `messages` (system, user, assistant) plus
provenance. Extraction targets are mapped from the augmented-clinical-notes structured summary
into `ClinicalExtraction`, validated, and serialised canonically (sorted keys, compact) so the
JSON the model learns to emit is byte-stable.

Formatters return either an `Example` or a `Drop(reason)`; the pipeline tallies drop reasons.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ml.data.sources.base import SourceRecord
from ml.prompts import (
    build_extraction_messages,
    build_general_messages,
    build_qa_messages,
    build_soap_messages,
)
from ml.schemas.clinical_extraction import MAX_ITEM_CHARS, MAX_ITEMS, ClinicalExtraction


@dataclass
class Example:
    record_id: str  # "<source key>:<source_id>" — globally unique
    source: str  # config source key, e.g. "pubmedqa_labeled"
    source_id: str
    task: str
    licence: str
    messages: list[dict[str, str]]
    metadata: dict[str, Any] = field(default_factory=dict)
    n_tokens: int = 0
    split: str = ""

    def prompt_text(self) -> str:
        """The model INPUT (user turn) — what dedupe and leakage checks compare."""
        return next(m["content"] for m in self.messages if m["role"] == "user")

    def to_record(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source": self.source,
            "source_id": self.source_id,
            "task": self.task,
            "licence": self.licence,
            "split": self.split,
            "n_tokens": self.n_tokens,
            "messages": self.messages,
            "metadata": self.metadata,
        }

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> Example:
        return cls(
            record_id=data["record_id"],
            source=data["source"],
            source_id=data["source_id"],
            task=data["task"],
            licence=data["licence"],
            messages=list(data["messages"]),
            metadata=dict(data.get("metadata") or {}),
            n_tokens=int(data.get("n_tokens", 0)),
            split=data.get("split", ""),
        )


@dataclass(frozen=True)
class Drop:
    reason: str


def dumps_canonical(obj: Any) -> str:
    """Deterministic compact JSON (sorted keys, no spaces, UTF-8 kept)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------------------------
# Extraction mapping (augmented-clinical-notes summary -> ClinicalExtraction)
# --------------------------------------------------------------------------------------------
_NULLS = frozenset({"", "none", "null", "n/a", "na", "not mentioned", "unknown", "not specified"})

_ROUTE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (route, re.compile(pattern, re.IGNORECASE))
    for route, pattern in (
        ("intravenous", r"\bintravenous(ly)?\b|\bi\.v\.(?=\W|$)"),
        ("intramuscular", r"\bintramuscular(ly)?\b|\bi\.m\.(?=\W|$)"),
        ("subcutaneous", r"\bsubcutaneous(ly)?\b|\bs\.c\.(?=\W|$)"),
        ("intrathecal", r"\bintrathecal(ly)?\b"),
        ("inhaled", r"\binhal(ed|ation|er)\b|\bnebuli[sz]ed\b"),
        ("sublingual", r"\bsublingual(ly)?\b"),
        ("transdermal", r"\btransdermal\b|\bpatch\b"),
        ("topical", r"\btopical(ly)?\b|\bointment\b|\bcream\b"),
        ("rectal", r"\brectal(ly)?\b|\bsuppositor(y|ies)\b"),
        ("ophthalmic", r"\beye drops?\b|\bophthalmic\b"),
        ("oral", r"\boral(ly)?\b|\bp\.o\.(?=\W|$)|\btablets?\b|\bcapsules?\b|\bsyrup\b"),
    )
)

# Silver-label red-flag lexicon applied to extracted symptoms/diagnoses (documented heuristic).
_RED_FLAG_RE = re.compile(
    r"chest pain|dyspn(o)?ea|shortness of breath|respiratory (distress|failure)|"
    r"syncope|loss of consciousness|unconscious|seizure|status epilepticus|"
    r"ha?emorrhag|haematemesis|hematemesis|melaena|melena|massive bleeding|"
    r"stroke|hemipar|hemipleg|cardiac arrest|myocardial infarction|pulmonary embol|"
    r"sepsis|septic shock|\bshock\b|anaphyla|meningitis|suicid|altered mental status|"
    r"aortic dissection|acute abdomen|peritonitis|ketoacidosis|cauda equina|"
    r"tension pneumothorax|airway obstruction|hypotension",
    re.IGNORECASE,
)


def _clean_item(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split()).strip(" .;,")
    if text.lower() in _NULLS or len(text) > MAX_ITEM_CHARS:
        return None
    return text


def _unique(items: Iterable[str | None]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out[:MAX_ITEMS]


def _as_list(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, Mapping)]
    return []


def infer_route(*texts: str | None) -> str | None:
    haystack = " ".join(t for t in texts if t)
    for route, pattern in _ROUTE_PATTERNS:
        if pattern.search(haystack):
            return route
    return None


def map_summary_to_extraction(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Map a MediNote-style structured summary to a ClinicalExtraction payload (unvalidated)."""
    symptoms = _unique(
        _clean_item(s.get("name of symptom")) for s in _as_list(summary.get("symptoms"))
    )
    treatments = _as_list(summary.get("treatments"))
    diagnoses = _unique(
        [_clean_item(d.get("condition")) for d in _as_list(summary.get("diagnosis tests"))]
        + [_clean_item(t.get("related condition")) for t in treatments]
    )
    medications: list[dict[str, Any]] = []
    seen_meds: set[str] = set()
    for t in treatments:
        name = _clean_item(t.get("name"))
        dose = _clean_item(t.get("dosage"))
        frequency = _clean_item(t.get("frequency"))
        # Treatments without dose or frequency are mostly procedures/therapies, not drugs.
        if not name or (dose is None and frequency is None) or name.lower() in seen_meds:
            continue
        seen_meds.add(name.lower())
        medications.append(
            {
                "name": name,
                "dose": dose[:100] if dose else None,
                "route": infer_route(name, dose, _clean_item(t.get("details"))),
                "frequency": frequency[:100] if frequency else None,
            }
        )
    red_flags = _unique(item for item in symptoms + diagnoses if _RED_FLAG_RE.search(item))
    return {
        "symptoms": symptoms,
        "diagnoses": diagnoses,
        "medications": medications[:MAX_ITEMS],
        "red_flags": red_flags,
    }


# --------------------------------------------------------------------------------------------
# Per-task formatters
# --------------------------------------------------------------------------------------------
def _example(
    rec: SourceRecord,
    source_key: str,
    task: str,
    licence: str,
    messages: list[dict[str, str]],
    target: str,
    metadata: dict[str, Any],
) -> Example:
    return Example(
        record_id=f"{source_key}:{rec.source_id}",
        source=source_key,
        source_id=rec.source_id,
        task=task,
        licence=licence,
        messages=[*messages, {"role": "assistant", "content": target}],
        metadata=metadata,
    )


def format_extraction(rec: SourceRecord, source_key: str, licence: str) -> Example | Drop:
    note = rec.fields.get("note") or ""
    summary = rec.fields.get("summary")
    if not note:
        return Drop("empty_input")
    if not isinstance(summary, Mapping):
        return Drop("summary_unparsable")
    payload = map_summary_to_extraction(summary)
    if not any(payload[k] for k in ("symptoms", "diagnoses", "medications")):
        return Drop("extraction_empty_target")
    try:
        validated = ClinicalExtraction.model_validate(payload)
    except ValidationError:
        return Drop("extraction_schema_invalid")
    target = dumps_canonical(validated.model_dump(mode="json"))
    return _example(
        rec,
        source_key,
        "extraction",
        licence,
        build_extraction_messages(note),
        target,
        {"label_type": "silver:mapped_from_structured_summary"},
    )


def format_soap(rec: SourceRecord, source_key: str, licence: str) -> Example | Drop:
    dialogue, soap = rec.fields.get("dialogue") or "", rec.fields.get("soap") or ""
    if not dialogue or not soap:
        return Drop("empty_input")
    if not all(re.search(rf"(^|\n)\s*{s}\s*:", soap) for s in "SOAP"):
        return Drop("soap_missing_sections")
    return _example(rec, source_key, "soap", licence, build_soap_messages(dialogue), soap, {})


def format_qa(rec: SourceRecord, source_key: str, licence: str) -> Example | Drop:
    question = rec.fields.get("question") or ""
    contexts = [c for c in rec.fields.get("contexts") or [] if c]
    long_answer = rec.fields.get("long_answer") or ""
    decision = rec.fields.get("final_decision")
    if not question or not contexts or not long_answer:
        return Drop("empty_input")
    if decision not in {"yes", "no", "maybe"}:
        return Drop("qa_missing_decision")
    target = f"{long_answer}\n\nAnswer: {decision}"
    return _example(
        rec,
        source_key,
        "qa",
        licence,
        build_qa_messages(question, contexts),
        target,
        {"pubid": rec.source_id, "contexts": contexts, "final_decision": decision},
    )


def format_instruction(rec: SourceRecord, source_key: str, licence: str) -> Example | Drop:
    question, answer = rec.fields.get("input") or "", rec.fields.get("output") or ""
    if not question or not answer:
        return Drop("empty_input")
    return _example(
        rec, source_key, "instruction_mix", licence, build_general_messages(question), answer, {}
    )


FORMATTERS: dict[str, Callable[[SourceRecord, str, str], Example | Drop]] = {
    "extraction": format_extraction,
    "soap": format_soap,
    "qa": format_qa,
    "instruction_mix": format_instruction,
}


def extraction_target(example: Example) -> ClinicalExtraction:
    """Parse + validate the assistant target of an extraction example (raises if invalid)."""
    content = next(m["content"] for m in example.messages if m["role"] == "assistant")
    return ClinicalExtraction.model_validate_json(content)
