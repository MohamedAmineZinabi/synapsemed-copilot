"""Deterministic hash-based train/val/test assignment and the instruction-mix cap.

`bucket = int(sha256(f"{source_id}:{seed}").hexdigest(), 16) % 100`
  bucket < train_lt -> train, < val_lt -> val, else test.

Assignment depends only on (source_id, seed): it is stable when sources grow, independent of
record order, and identical on every machine.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

from ml.data.format import Example

SPLITS = ("train", "val", "test")


def bucket(source_id: str, seed: int) -> int:
    return int(hashlib.sha256(f"{source_id}:{seed}".encode()).hexdigest(), 16) % 100


def assign_split(source_id: str, seed: int, train_lt: int = 90, val_lt: int = 95) -> str:
    b = bucket(source_id, seed)
    if b < train_lt:
        return "train"
    if b < val_lt:
        return "val"
    return "test"


def split_examples(
    examples: Iterable[Example], seed: int, train_lt: int = 90, val_lt: int = 95
) -> dict[str, list[Example]]:
    out: dict[str, list[Example]] = {s: [] for s in SPLITS}
    for ex in sorted(examples, key=lambda e: e.record_id):
        ex.split = assign_split(ex.source_id, seed, train_lt, val_lt)
        out[ex.split].append(ex)
    return out


def stable_rank(record_id: str, seed: int, salt: str) -> str:
    """Deterministic pseudo-random ordering key (used for capping and golden sampling)."""
    return hashlib.sha256(f"{salt}:{record_id}:{seed}".encode()).hexdigest()


def cap_task_share(
    train: list[Example], task: str, max_share: float, seed: int
) -> tuple[list[Example], list[Example]]:
    """Downsample `task` in train so it is <= max_share of the final train mix.

    Returns (kept, dropped). Keeps the `allowed` lowest stable ranks, so the cap is reproducible.
    """
    capped = [e for e in train if e.task == task]
    others = [e for e in train if e.task != task]
    allowed = (
        math.floor(max_share * len(others) / (1 - max_share)) if max_share < 1 else len(capped)
    )
    ranked = sorted(capped, key=lambda e: stable_rank(e.record_id, seed, "mix-cap"))
    keep_ids = {e.record_id for e in ranked[:allowed]}
    kept = [e for e in train if e.task != task or e.record_id in keep_ids]
    dropped = [e for e in capped if e.record_id not in keep_ids]
    return kept, dropped
