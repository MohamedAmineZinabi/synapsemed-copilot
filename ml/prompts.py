"""Task prompt templates — the single source shared by data formatting, eval and serving.

Every task exposes `build_<task>_messages(...)` returning the prompt-side ChatML messages
(system + user). Training examples append the assistant target (ml/data/format.py); eval and
serving send the prompt-side messages as-is, so train/serve prompts can never drift.

The extraction prompt is unchanged since Day 2 (`extraction-v1`) so the untrained baseline stays
comparable with every later model.
"""

from __future__ import annotations

import hashlib
import json

EXTRACTION_PROMPT_VERSION = "extraction-v1"
SOAP_PROMPT_VERSION = "soap-v1"
QA_PROMPT_VERSION = "qa-v1"
GENERAL_PROMPT_VERSION = "general-v1"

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

SOAP_SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. Summarize the doctor-patient dialogue as a "
    "SOAP note with four sections, each starting on its own line with its label:\n"
    "S: (Subjective) symptoms, chief complaint and relevant history as reported by the patient.\n"
    "O: (Objective) examination findings, vital signs, test and imaging results.\n"
    "A: (Assessment) diagnoses or differential diagnoses with brief reasoning.\n"
    "P: (Plan) treatment, medications, follow-up and patient education.\n"
    "Use standard medical terminology. Only include information stated in the dialogue."
)

QA_SYSTEM_PROMPT = (
    "You are a clinical evidence assistant. Answer the question using ONLY the numbered "
    "context passages. Explain the answer in a few sentences grounded in the passages, then end "
    "with a final line 'Answer: yes', 'Answer: no' or 'Answer: maybe'. If the passages do not "
    "contain enough evidence, say so and answer 'maybe'."
)

GENERAL_SYSTEM_PROMPT = (
    "You are a careful medical knowledge assistant. Answer accurately and concisely using "
    "standard medical terminology. This information is educational and not medical advice."
)

SYSTEM_PROMPTS: dict[str, tuple[str, str]] = {
    # task -> (prompt version, system prompt)
    "extraction": (EXTRACTION_PROMPT_VERSION, EXTRACTION_SYSTEM_PROMPT),
    "soap": (SOAP_PROMPT_VERSION, SOAP_SYSTEM_PROMPT),
    "qa": (QA_PROMPT_VERSION, QA_SYSTEM_PROMPT),
    "instruction_mix": (GENERAL_PROMPT_VERSION, GENERAL_SYSTEM_PROMPT),
}


def build_extraction_messages(note: str) -> list[dict[str, str]]:
    """OpenAI/ChatML-style messages for the extraction task."""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Clinical note:\n{note.strip()}"},
    ]


def build_soap_messages(dialogue: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SOAP_SYSTEM_PROMPT},
        {"role": "user", "content": f"Doctor-patient dialogue:\n{dialogue.strip()}"},
    ]


def build_qa_messages(question: str, contexts: list[str]) -> list[dict[str, str]]:
    passages = "\n".join(f"[{i}] {c.strip()}" for i, c in enumerate(contexts, start=1))
    return [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{passages}\n\nQuestion: {question.strip()}"},
    ]


def build_general_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]


def prompt_sha256(text: str = EXTRACTION_SYSTEM_PROMPT) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hashes() -> dict[str, dict[str, str]]:
    """Version + content hash of every task prompt (recorded in the data manifest)."""
    return {
        task: {"version": version, "sha256": prompt_sha256(text)}
        for task, (version, text) in sorted(SYSTEM_PROMPTS.items())
    }
