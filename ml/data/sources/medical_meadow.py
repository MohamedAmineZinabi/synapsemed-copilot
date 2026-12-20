"""medalpaca Medical Meadow — lightweight instruction subsets for general medical knowledge.

Used for: a capped (<= 20%) instruction mix that limits catastrophic narrowing during
fine-tuning. Only small, clean subsets are supported.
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

# subset -> (hf_repo, pinned revision, data file — a JSON array)
SUBSETS: dict[str, tuple[str, str, str]] = {
    "wikidoc": (
        "medalpaca/medical_meadow_wikidoc",
        "976bce16fd66f55e6828422b71249a7405a11aa4",
        "medical_meadow_wikidoc.json",
    ),
    "flashcards": (
        "medalpaca/medical_meadow_medical_flashcards",
        "7597b32036d67c731cb91bae4f49717fcfe5d5f0",
        "medical_meadow_wikidoc_medical_flashcards.json",
    ),
}

INFO = SourceInfo(
    name="medical_meadow_wikidoc",
    hf_repo=SUBSETS["wikidoc"][0],
    hf_config=None,
    split="train",
    revision=SUBSETS["wikidoc"][1],
    license="CC (card states 'cc'; WikiDoc content CC BY-SA 3.0) — attribution required",
    homepage="https://github.com/kbressem/medAlpaca",
    tasks=("instruction_mix",),
    data_file=SUBSETS["wikidoc"][2],
    file_format="json",
    citation="Han et al., 'MedAlpaca', 2023.",
)


def normalize(row: Mapping[str, Any], *, source: str = INFO.name) -> SourceRecord | None:
    question = clean_text(row.get("input"))
    answer = clean_text(row.get("output"))
    if not question or not answer:
        return None
    source_id = hashlib.sha256(f"{question}\n{answer}".encode()).hexdigest()[:16]
    return SourceRecord(
        source=source,
        source_id=source_id,
        fields={
            "instruction": clean_text(row.get("instruction")),
            "input": question,
            "output": answer,
        },
    )


def load(
    limit: int | None = None,
    *,
    subset: str = "wikidoc",
    raw_dir: Path = DEFAULT_RAW_DIR,
    refresh: bool = False,
    fetch_rows: RowFetcher = hf_fetch_rows,
) -> LoadResult:
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {tuple(SUBSETS)}")
    repo, revision, data_file = SUBSETS[subset]
    info = replace(
        INFO,
        name=f"medical_meadow_{subset}",
        hf_repo=repo,
        revision=revision,
        data_file=data_file,
    )
    return load_source(
        info,
        lambda row: normalize(row, source=info.name),
        limit=limit,
        raw_dir=raw_dir,
        refresh=refresh,
        fetch_rows=fetch_rows,
    )
