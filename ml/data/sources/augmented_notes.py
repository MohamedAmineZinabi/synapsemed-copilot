"""AGBonnet/augmented-clinical-notes — 30k PMC-Patients case notes + structured summaries.

Used for: structured extraction (note -> ClinicalExtraction, silver labels mapped from the
`summary` JSON on Day 3) and as realistic notes for the Day 2 base-model smoke baseline.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ml.data.sources.base import (
    DEFAULT_RAW_DIR,
    LoadResult,
    RowFetcher,
    SourceInfo,
    SourceRecord,
    clean_text,
    hf_fetch_rows,
    load_source,
)

INFO = SourceInfo(
    name="augmented_notes",
    hf_repo="AGBonnet/augmented-clinical-notes",
    hf_config=None,
    split="train",
    revision="c1cb55e3fb2a08bef749c0de59500ef97ca582b6",
    license="MIT (dataset card); notes derived from PMC-Patients case reports",
    homepage="https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes",
    tasks=("extraction", "soap"),
    data_file="augmented_notes_30K.jsonl",
    file_format="jsonl",
    citation="Bonnet & Boulenger, 'MediNote: Automated Clinical Notes', 2023.",
    notes="Source text contains some mojibake (e.g. 'â') — fixed in Day 3 cleaning.",
)


def _parse_summary(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def normalize(row: Mapping[str, Any]) -> SourceRecord | None:
    note = clean_text(row.get("note"))
    if not note:
        return None
    return SourceRecord(
        source=INFO.name,
        source_id=clean_text(row.get("idx")),
        fields={
            "note": note,
            "conversation": clean_text(row.get("conversation")),
            "summary": _parse_summary(row.get("summary")),
        },
    )


def load(
    limit: int | None = None,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    refresh: bool = False,
    fetch_rows: RowFetcher = hf_fetch_rows,
) -> LoadResult:
    return load_source(
        INFO, normalize, limit=limit, raw_dir=raw_dir, refresh=refresh, fetch_rows=fetch_rows
    )
