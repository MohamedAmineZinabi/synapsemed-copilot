"""Byte-reproducible dataset manifest.

Rules that make `manifest.json` byte-identical across runs:
  * no wall-clock timestamps or absolute paths (paths are repo-relative, POSIX style),
  * all mappings serialised with sorted keys, all file lists sorted,
  * floats rounded to fixed precision,
  * UTF-8, LF newlines, trailing newline.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def rel_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def file_entry(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": rel_path(path, root),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "records": count_lines(path),
    }


def percentile(sorted_values: Sequence[int], pct: float) -> int:
    """Nearest-rank percentile on pre-sorted integers."""
    if not sorted_values:
        return 0
    rank = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return int(sorted_values[rank - 1])


def token_stats(lengths: Iterable[int], edges: Sequence[int]) -> dict[str, Any]:
    values = sorted(int(v) for v in lengths)
    histogram: dict[str, int] = {}
    bounds = list(edges)
    for lo, hi in zip(bounds, bounds[1:], strict=False):
        histogram[f"{lo:05d}-{hi:05d}"] = sum(1 for v in values if lo <= v < hi)
    histogram[f">={bounds[-1]:05d}"] = sum(1 for v in values if v >= bounds[-1])
    return {
        "count": len(values),
        "min": values[0] if values else 0,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": values[-1] if values else 0,
        "mean": round(sum(values) / len(values), 2) if values else 0.0,
        "total": sum(values),
        "histogram": histogram,
    }


def render_manifest(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_manifest(manifest: dict[str, Any], path: Path) -> str:
    text = render_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
