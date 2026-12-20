"""omi-health/medical-dialogue-to-soap-summary — 10k synthetic dialogues + GPT-4 SOAP notes.

Used for: SOAP summarization (dialogue -> S/O/A/P). Splits: train 9250 / validation 500 /
test 250. Synthetic (generated from NoteChat / PMC case reports), so no real PHI.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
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
    name="soap_dialogue",
    hf_repo="omi-health/medical-dialogue-to-soap-summary",
    hf_config=None,
    split="train",
    revision="9d5d62558de21193e9ba4a7500f42edfe94027c3",
    license=(
        "No SPDX licence on card; card permits use 'for any purpose' subject to permission "
        "from the NoteChat authors for further use — portfolio/research use only"
    ),
    homepage="https://huggingface.co/datasets/omi-health/medical-dialogue-to-soap-summary",
    tasks=("soap",),
    data_file="{split}.json",  # JSON Lines despite the .json extension
    file_format="jsonl",
    notes="Synthetic data. Licence terms must be re-checked before any commercial use.",
)
SPLITS = ("train", "validation", "test")


def normalize(row: Mapping[str, Any]) -> SourceRecord | None:
    dialogue = clean_text(row.get("dialogue"))
    soap = clean_text(row.get("soap"))
    if not dialogue or not soap:
        return None
    # No native id column: derive a stable content hash (deterministic across re-downloads).
    source_id = hashlib.sha256(dialogue.encode("utf-8")).hexdigest()[:16]
    return SourceRecord(
        source=INFO.name,
        source_id=source_id,
        fields={"dialogue": dialogue, "soap": soap},
    )


def load(
    limit: int | None = None,
    *,
    split: str = "train",
    raw_dir: Path = DEFAULT_RAW_DIR,
    refresh: bool = False,
    fetch_rows: RowFetcher = hf_fetch_rows,
) -> LoadResult:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return load_source(
        replace(INFO, split=split),
        normalize,
        limit=limit,
        raw_dir=raw_dir,
        refresh=refresh,
        fetch_rows=fetch_rows,
    )
