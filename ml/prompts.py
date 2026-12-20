"""Task prompt templates — the single source shared by data formatting, eval and serving.

Day 2 only needs the extraction prompt for the base-model smoke baseline; Day 3 extends this
module with SOAP and grounded-QA templates used to build the ChatML training sets.
"""

from __future__ import annotations

import hashlib
import json

EXTRACTION_PROMPT_VERSION = "extraction-v1"

_EXTRACTION_EXAMPLE = {
    "symptoms": ["chest pain", "shortness of breath"],
    "diagnoses": ["acute coronary syndrome"],
    "medications": [
        {"name": "aspirin", "dose": "300 mg", "route": "oral", "frequency": "once"},
    ],
    "red_flags": ["chest pain radiating to left arm"],
}

EXTRACTION_SYSTEM_PROMPT = (
    "You are a clinical information extraction system. Read the clinical note and return "
    "ONLY a single JSON object with exactly these keys:\n"
    '  "symptoms": list of strings,\n'
    '  "diagnoses": list of strings,\n'
    '  "medications": list of objects with keys "name", "dose", "route", "frequency" '
    "(use null when not stated),\n"
    '  "red_flags": list of strings (findings needing urgent attention).\n'
    "Use empty lists when nothing applies. Do not add other keys, comments or prose. "
    "Only include information stated in the note.\n"
    f"Example output format: {json.dumps(_EXTRACTION_EXAMPLE)}"
)


def build_extraction_messages(note: str) -> list[dict[str, str]]:
    """OpenAI/ChatML-style messages for the extraction task."""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Clinical note:\n{note.strip()}"},
    ]


def prompt_sha256(text: str = EXTRACTION_SYSTEM_PROMPT) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
