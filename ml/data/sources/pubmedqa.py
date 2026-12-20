"""qiaojin/PubMedQA — biomedical yes/no/maybe QA over PubMed abstracts.

Used for: grounded clinical Q&A. `pqa_labeled` (1k expert-labelled) is the default; its
`contexts` also seed the RAG knowledge base so RAGAS has ground-truth contexts (Day 7-8).
"""

from __future__ import annotations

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
    name="pubmedqa",
    hf_repo="qiaojin/PubMedQA",
    hf_config="pqa_labeled",
    split="train",
    revision="9001f2853fb87cab8d220904e0de81ac6973b318",
    license="MIT",
    homepage="https://pubmedqa.github.io/",
    tasks=("qa", "rag_corpus"),
    data_file="{config}/train-00000-of-00001.parquet",
    file_format="parquet",
    citation="Jin et al., 'PubMedQA: A Dataset for Biomedical Research Question Answering', 2019.",
)
CONFIGS = ("pqa_labeled", "pqa_artificial", "pqa_unlabeled")
DECISIONS = frozenset({"yes", "no", "maybe"})


def normalize(row: Mapping[str, Any]) -> SourceRecord | None:
    question = clean_text(row.get("question"))
    context = row.get("context") or {}
    contexts = [clean_text(c) for c in context.get("contexts", []) if clean_text(c)]
    if not question or not contexts:
        return None
    decision = clean_text(row.get("final_decision")).lower() or None
    return SourceRecord(
        source=INFO.name,
        source_id=clean_text(row.get("pubid")),
        fields={
            "question": question,
            "contexts": contexts,
            "context_labels": list(context.get("labels", [])),
            "meshes": list(context.get("meshes", [])),
            "long_answer": clean_text(row.get("long_answer")),
            "final_decision": decision if decision in DECISIONS else None,
        },
    )


def load(
    limit: int | None = None,
    *,
    config: str = "pqa_labeled",
    raw_dir: Path = DEFAULT_RAW_DIR,
    refresh: bool = False,
    fetch_rows: RowFetcher = hf_fetch_rows,
) -> LoadResult:
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}")
    return load_source(
        replace(INFO, hf_config=config),
        normalize,
        limit=limit,
        raw_dir=raw_dir,
        refresh=refresh,
        fetch_rows=fetch_rows,
    )
