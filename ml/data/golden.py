"""Frozen golden evaluation set, sampled ONLY from the test split.

Per task, test examples are ordered by (preferred-source rank, stable hash rank) and the first
`size` are taken. The JSONL files under ml/eval/golden/ are committed: once written they are
FROZEN — a later pipeline run that would produce different content fails loudly instead of
silently changing the benchmark (pass `rebuild=True` / `--rebuild-golden` to bump it on purpose).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.data.format import Example, extraction_target
from ml.data.split import stable_rank

GOLDEN_TASKS = ("soap", "extraction", "qa")


class GoldenSetError(RuntimeError):
    """The golden set cannot be built, or would change while frozen."""


@dataclass(frozen=True)
class GoldenResult:
    files: dict[str, Path]  # task -> path
    counts: dict[str, int]
    status: str  # "created" | "verified" | "rebuilt"


def select_golden(
    test: Sequence[Example],
    sizes: Mapping[str, int],
    seed: int,
    prefer_sources: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[Example]]:
    prefer_sources = prefer_sources or {}
    selected: dict[str, list[Example]] = {}
    for task in GOLDEN_TASKS:
        size = int(sizes.get(task, 0))
        if size <= 0:
            continue
        pool = [e for e in test if e.task == task]
        if any(e.split != "test" for e in pool):
            raise GoldenSetError("golden candidates must come exclusively from the test split")
        if len(pool) < size:
            raise GoldenSetError(f"golden {task}: need {size} test examples, only {len(pool)}")
        preferred = list(prefer_sources.get(task, ()))

        def order(e: Example, preferred: list[str] = preferred) -> tuple[int, str]:
            rank = preferred.index(e.source) if e.source in preferred else len(preferred)
            return rank, stable_rank(e.record_id, seed, f"golden-{e.task}")

        chosen = sorted(pool, key=order)[:size]
        if task == "extraction":
            for e in chosen:
                extraction_target(e)  # raises if any reference is not schema-valid
        selected[task] = chosen
    return selected


def golden_record(task: str, index: int, example: Example) -> dict[str, Any]:
    record = example.to_record()
    record["golden_id"] = f"{task}-{index:03d}"
    if task == "extraction":
        record["reference"] = extraction_target(example).model_dump(mode="json")
    return record


def render_golden(selected: Mapping[str, Sequence[Example]]) -> dict[str, str]:
    return {
        task: "".join(
            json.dumps(golden_record(task, i, ex), ensure_ascii=False, sort_keys=True) + "\n"
            for i, ex in enumerate(examples, start=1)
        )
        for task, examples in selected.items()
    }


def write_golden(
    selected: Mapping[str, Sequence[Example]], out_dir: Path, *, rebuild: bool = False
) -> GoldenResult:
    rendered = render_golden(selected)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {task: out_dir / f"{task}.jsonl" for task in rendered}
    existing = {t: p.read_text(encoding="utf-8") for t, p in paths.items() if p.exists()}

    if existing and not rebuild:
        changed = sorted(t for t, text in rendered.items() if existing.get(t) not in (None, text))
        if changed:
            raise GoldenSetError(
                f"frozen golden set would change for {changed}; inputs or config drifted. "
                "Re-run with --rebuild-golden only if the benchmark version is being bumped."
            )
        missing = [t for t in rendered if t not in existing]
        for t in missing:
            paths[t].write_text(rendered[t], encoding="utf-8", newline="\n")
        status = "verified" if not missing else "created"
    else:
        for t, text in rendered.items():
            paths[t].write_text(text, encoding="utf-8", newline="\n")
        status = "rebuilt" if existing else "created"

    counts = {t: len(selected[t]) for t in rendered}
    return GoldenResult(files=paths, counts=counts, status=status)
