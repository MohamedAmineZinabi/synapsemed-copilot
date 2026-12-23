"""Text normalisation, token-length measurement and deterministic deduplication.

Dedup strategy (all deterministic, pure Python + numpy — no pandas):
  1. Exact: SHA-256 of a canonical form (lower-cased, whitespace-collapsed) of the dedupe text.
  2. Near: MinHash (word k-shingles, `num_perm` universal hashes) + LSH banding to propose
     candidate pairs, then EVERY candidate is confirmed with the exact Jaccard similarity of the
     shingle sets. MinHash only affects recall (~99% at J=0.85 with 16x8 bands), never the
     decision itself, so results are reproducible across machines.
Records are processed in canonical `(source, source_id)` order and the FIRST occurrence wins,
so tie-breaking is deterministic.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------------------------
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f​-‍﻿]")
_SPACES_RE = re.compile(r"[ \t  -   　]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: str | None) -> str:
    """Repair mojibake, NFC-normalise, drop control chars and collapse whitespace.

    Idempotent: normalize_text(normalize_text(x)) == normalize_text(x).
    """
    if not text:
        return ""
    import ftfy  # pure Python; fixes UTF-8-decoded-as-cp1252/latin-1 (e.g. 'â\x80\x93' -> '–')

    text = ftfy.fix_text(text, normalization="NFC")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return unicodedata.normalize("NFC", text.strip())


def canonical_key(text: str) -> str:
    """Case/whitespace-insensitive form used for exact dedupe."""
    return " ".join(text.lower().split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------
# Token counting
# --------------------------------------------------------------------------------------------
EncodeBatch = Callable[[list[str]], list[int]]


@dataclass
class TokenCounter:
    """Counts ChatML example tokens: sum(content tokens) + template overheads."""

    encode_lengths: EncodeBatch
    overhead_per_message: int = 5
    overhead_per_example: int = 3
    name: str = "custom"
    fingerprint: str = ""

    def count_messages(self, batch: Sequence[Sequence[dict[str, str]]]) -> list[int]:
        flat = [m["content"] for messages in batch for m in messages]
        lengths = self.encode_lengths(flat) if flat else []
        out: list[int] = []
        i = 0
        for messages in batch:
            n = len(messages)
            out.append(
                sum(lengths[i : i + n]) + self.overhead_per_message * n + self.overhead_per_example
            )
            i += n
        return out


def hf_token_counter(
    repo: str,
    revision: str,
    filename: str = "tokenizer.json",
    overhead_per_message: int = 5,
    overhead_per_example: int = 3,
) -> TokenCounter:
    """Token counter backed by the target model's fast tokenizer at a pinned revision."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = Path(hf_hub_download(repo, filename, revision=revision))
    tokenizer = Tokenizer.from_file(str(path))
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()

    def encode_lengths(texts: list[str]) -> list[int]:
        return [len(enc.ids) for enc in tokenizer.encode_batch(texts, add_special_tokens=False)]

    return TokenCounter(
        encode_lengths,
        overhead_per_message,
        overhead_per_example,
        name=f"{repo}@{revision}",
        fingerprint=fingerprint,
    )


def whitespace_token_counter() -> TokenCounter:
    """Deterministic offline stand-in (tests / no network): 1 token per whitespace word."""
    return TokenCounter(
        lambda texts: [len(t.split()) for t in texts], name="whitespace", fingerprint="whitespace"
    )


# --------------------------------------------------------------------------------------------
# MinHash LSH
# --------------------------------------------------------------------------------------------
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MERSENNE_61 = np.uint64((1 << 61) - 1)


def shingles(text: str, k: int = 3) -> np.ndarray:
    """Sorted unique 32-bit hashes of lower-cased word k-grams (whole text if < k words)."""
    words = _WORD_RE.findall(text.lower())
    if not words:
        return np.empty(0, dtype=np.uint64)
    grams = (
        [" ".join(words)]
        if len(words) < k
        else [" ".join(words[i : i + k]) for i in range(len(words) - k + 1)]
    )
    hashes = {
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
        for g in grams
    }
    return np.array(sorted(hashes), dtype=np.uint64)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 and b.size == 0:
        return 1.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / (a.size + b.size - inter)


@dataclass
class MinHasher:
    num_perm: int = 128
    seed: int = 42
    a: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)  # PCG64: identical streams on every platform
        self.a = rng.integers(1, int(_MERSENNE_61), size=self.num_perm, dtype=np.uint64)
        self.b = rng.integers(0, int(_MERSENNE_61), size=self.num_perm, dtype=np.uint64)

    def signature(self, shingle_hashes: np.ndarray) -> np.ndarray:
        if shingle_hashes.size == 0:
            return np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        # (a*x + b) mod 2^64 (wrapping), reduced mod p: a fixed universal-style hash family.
        with np.errstate(over="ignore"):
            values = (np.outer(shingle_hashes, self.a) + self.b) % _MERSENNE_61
        signature: np.ndarray = values.min(axis=0)
        return signature


@dataclass(frozen=True)
class DedupeDoc:
    key: str  # canonical id, e.g. "augmented_notes:155216"
    text: str


@dataclass
class DedupeResult:
    kept: list[str]
    exact_dups: dict[str, str]  # dropped key -> kept key
    near_dups: dict[str, tuple[str, float]]  # dropped key -> (kept key, jaccard)


class NearDuplicateIndex:
    """LSH index over kept documents; queries are confirmed with exact Jaccard."""

    def __init__(
        self, *, shingle_size: int, num_perm: int, bands: int, threshold: float, seed: int
    ) -> None:
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.k = shingle_size
        self.rows = num_perm // bands
        self.bands = bands
        self.threshold = threshold
        self.hasher = MinHasher(num_perm, seed)
        self.buckets: dict[tuple[int, bytes], list[str]] = defaultdict(list)
        self.shingles: dict[str, np.ndarray] = {}

    def _band_keys(self, sig: np.ndarray) -> list[tuple[int, bytes]]:
        return [(i, sig[i * self.rows : (i + 1) * self.rows].tobytes()) for i in range(self.bands)]

    def query(self, text: str) -> tuple[str, float] | None:
        """Best (lowest-key on ties) indexed doc with Jaccard >= threshold, if any."""
        sh = shingles(text, self.k)
        return self._query(sh, self._band_keys(self.hasher.signature(sh)))

    def _query(
        self, sh: np.ndarray, band_keys: list[tuple[int, bytes]]
    ) -> tuple[str, float] | None:
        candidates = sorted({c for bk in band_keys for c in self.buckets.get(bk, ())})
        best: tuple[str, float] | None = None
        for cand in candidates:
            sim = jaccard(sh, self.shingles[cand])
            if sim >= self.threshold and (best is None or sim > best[1]):
                best = (cand, sim)
        return best

    def add(self, key: str, text: str) -> tuple[str, float] | None:
        """Add `text` unless it near-duplicates an indexed doc; returns the match if dropped."""
        sh = shingles(text, self.k)
        band_keys = self._band_keys(self.hasher.signature(sh))
        match = self._query(sh, band_keys)
        if match is not None:
            return match
        self.shingles[key] = sh
        for bk in band_keys:
            self.buckets[bk].append(key)
        return None


def index_from_config(params: dict[str, Any]) -> NearDuplicateIndex:
    return NearDuplicateIndex(
        shingle_size=int(params["shingle_size"]),
        num_perm=int(params["num_perm"]),
        bands=int(params["bands"]),
        threshold=float(params["jaccard_threshold"]),
        seed=int(params["seed"]),
    )


def deduplicate(docs: Iterable[DedupeDoc], params: dict[str, Any]) -> DedupeResult:
    """Exact then near dedupe in canonical key order; first occurrence wins."""
    ordered = sorted(docs, key=lambda d: d.key)
    seen_exact: dict[str, str] = {}
    exact_dups: dict[str, str] = {}
    near_dups: dict[str, tuple[str, float]] = {}
    kept: list[str] = []
    index = index_from_config(params)
    for doc in ordered:
        digest = sha256_text(canonical_key(doc.text))
        if digest in seen_exact:
            exact_dups[doc.key] = seen_exact[digest]
            continue
        seen_exact[digest] = doc.key
        match = index.add(doc.key, doc.text)
        if match is not None:
            near_dups[doc.key] = (match[0], round(match[1], 4))
            continue
        kept.append(doc.key)
    return DedupeResult(kept=kept, exact_dups=exact_dups, near_dups=near_dups)


def cross_overlap(
    reference: Iterable[DedupeDoc], queries: Iterable[DedupeDoc], params: dict[str, Any]
) -> dict[str, int]:
    """Count exact and near (J >= threshold) overlaps of `queries` against `reference`."""
    reference = list(reference)
    exact_ref = {sha256_text(canonical_key(d.text)) for d in reference}
    index = index_from_config(params)
    for doc in sorted(reference, key=lambda d: d.key):
        sh = shingles(doc.text, index.k)
        index.shingles[doc.key] = sh
        for bk in index._band_keys(index.hasher.signature(sh)):
            index.buckets[bk].append(doc.key)
    exact = near = 0
    for doc in queries:
        if sha256_text(canonical_key(doc.text)) in exact_ref:
            exact += 1
        elif index.query(doc.text) is not None:
            near += 1
    return {"exact": exact, "near": near}
