"""Public dataset source loaders with provenance & licence metadata."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType

from ml.data.sources import augmented_notes, medical_meadow, pubmedqa, soap_dialogue
from ml.data.sources.base import LoadResult, SourceInfo, SourceRecord

SOURCES: dict[str, ModuleType] = {
    "soap_dialogue": soap_dialogue,
    "augmented_notes": augmented_notes,
    "pubmedqa": pubmedqa,
    "medical_meadow": medical_meadow,
}


def get_loader(name: str) -> Callable[..., LoadResult]:
    try:
        loader: Callable[..., LoadResult] = SOURCES[name].load
    except KeyError as exc:
        raise KeyError(f"unknown source {name!r}; choose from {sorted(SOURCES)}") from exc
    return loader


__all__ = ["SOURCES", "LoadResult", "SourceInfo", "SourceRecord", "get_loader"]
