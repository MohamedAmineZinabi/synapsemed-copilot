"""Shared machinery for public dataset source loaders.

Each loader module declares a `SourceInfo` (provenance + licence) and a pure `normalize(row)`
function. Fetching, sample mode (`limit`) and raw caching live here so loaders stay ~30 lines
and are testable offline by injecting `fetch_rows`.

Raw cache layout (gitignored, consumed by the Day 3 pipeline):
    ml/data/artifacts/raw/<source>/<config>__<split>__<n|all>.jsonl
    ml/data/artifacts/raw/<source>/<config>__<split>__<n|all>.meta.json
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "raw"

RowFetcher = Callable[["SourceInfo", int | None], Iterable[Mapping[str, Any]]]


@dataclass(frozen=True)
class SourceInfo:
    """Provenance and licence metadata, copied into every cache file and manifest."""

    name: str
    hf_repo: str
    hf_config: str | None
    split: str
    revision: str
    license: str
    homepage: str
    tasks: tuple[str, ...]
    # Raw file inside the HF repo; `{split}` / `{config}` placeholders are substituted.
    data_file: str = ""
    file_format: Literal["jsonl", "json", "parquet"] = "jsonl"
    citation: str = ""
    notes: str = ""


@dataclass(frozen=True)
class SourceRecord:
    """A normalized raw record. `fields` keeps task-relevant columns, untouched."""

    source: str
    source_id: str
    fields: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> SourceRecord:
        data = json.loads(line)
        return cls(source=data["source"], source_id=str(data["source_id"]), fields=data["fields"])


@dataclass(frozen=True)
class LoadResult:
    info: SourceInfo
    records: list[SourceRecord]
    cache_path: Path
    from_cache: bool
    sha256: str


def data_file_for(info: SourceInfo) -> str:
    return info.data_file.format(split=info.split, config=info.hf_config or "default")


def _stream_jsonl(
    info: SourceInfo, filename: str, limit: int, max_retries: int = 5
) -> Iterator[Mapping[str, Any]]:
    """Read only the first `limit` lines of a remote JSONL file (no full download).

    Resilient to dropped connections: on a transport error it reconnects with an HTTP Range
    request starting at the first byte not yet consumed, so no row is skipped or repeated.
    """
    import time

    import httpx
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(info.hf_repo, filename, repo_type="dataset", revision=info.revision)
    offset = 0  # bytes of complete lines already consumed
    count = 0
    attempt = 0
    buffer = b""
    while True:
        headers = build_hf_headers()
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with httpx.stream(
                "GET", url, headers=headers, follow_redirects=True, timeout=60.0
            ) as response:
                response.raise_for_status()
                if offset and response.status_code != 206:
                    raise RuntimeError("server ignored Range request; cannot resume safely")
                buffer = b""
                for chunk in response.iter_bytes():
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        offset += len(line) + 1
                        if not line.strip():
                            continue
                        yield json.loads(line)
                        count += 1
                        if count >= limit:
                            return
                if buffer.strip():  # last line without trailing newline
                    yield json.loads(buffer)
                return
        except (httpx.TransportError, httpx.RemoteProtocolError) as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            logger.warning(
                "%s: stream interrupted at row %d (%s); retry %d/%d",
                info.name,
                count,
                exc,
                attempt,
                max_retries,
            )
            time.sleep(min(2**attempt, 30))


def _stream_parquet(info: SourceInfo, filename: str, limit: int) -> Iterator[Mapping[str, Any]]:
    """Read only the leading row groups of a remote Parquet file via HTTP range requests."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    path = f"datasets/{info.hf_repo}@{info.revision}/{filename}"
    with HfFileSystem().open(path, "rb", block_size=4 * 1024 * 1024) as fh:
        count = 0
        for batch in pq.ParquetFile(fh).iter_batches(batch_size=min(limit, 1000)):
            for row in batch.to_pylist():
                yield row
                count += 1
                if count >= limit:
                    return


def _iter_local_file(path: Path, file_format: str) -> Iterator[Mapping[str, Any]]:
    if file_format == "jsonl":
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif file_format == "json":
        data = json.loads(path.read_text(encoding="utf-8"))
        yield from (data if isinstance(data, list) else data.get("data", []))
    elif file_format == "parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()
    else:  # pragma: no cover - guarded by SourceInfo declarations
        raise ValueError(f"unsupported file format {file_format!r}")


def hf_fetch_rows(info: SourceInfo, limit: int | None) -> Iterator[Mapping[str, Any]]:
    """Fetch rows from the Hugging Face Hub at the PINNED revision.

    Deliberately avoids `datasets`/pandas (heavy, and pandas' native DLLs are blocked by
    application-control policies on some corporate Windows hosts). JSONL sources are streamed
    so sample mode downloads only `limit` rows; JSON/Parquet files are fetched once into the
    standard HF cache (`hf_hub_download`) and iterated with pyarrow.
    """
    filename = data_file_for(info)
    if info.file_format == "jsonl" and limit is not None:
        yield from _stream_jsonl(info, filename, limit)
        return
    if info.file_format == "parquet" and limit is not None:
        yield from _stream_parquet(info, filename, limit)
        return

    from huggingface_hub import hf_hub_download

    local = Path(
        hf_hub_download(info.hf_repo, filename, repo_type="dataset", revision=info.revision)
    )
    rows = _iter_local_file(local, info.file_format)
    yield from (islice(rows, limit) if limit is not None else rows)


def cache_path_for(info: SourceInfo, limit: int | None, raw_dir: Path) -> Path:
    config = info.hf_config or "default"
    size = str(limit) if limit is not None else "all"
    return raw_dir / info.name / f"{config}__{info.split}__{size}.jsonl"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source(
    info: SourceInfo,
    normalize: Callable[[Mapping[str, Any]], SourceRecord | None],
    *,
    limit: int | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    refresh: bool = False,
    fetch_rows: RowFetcher = hf_fetch_rows,
) -> LoadResult:
    """Load a source from the raw cache, or fetch → normalize → cache it.

    `normalize` may return None to drop unusable rows (they are counted in the meta file).
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer")

    path = cache_path_for(info, limit, raw_dir)
    meta_path = path.with_suffix(".meta.json")

    if path.exists() and not refresh:
        # Split on "\n" only: str.splitlines() also breaks on U+2028/U+0085/etc., which occur
        # unescaped inside records (to_json keeps UTF-8) and would corrupt the JSONL framing.
        cached = [
            SourceRecord.from_json(line)
            for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        logger.info("Loaded %d %s records from cache %s", len(cached), info.name, path)
        return LoadResult(info, cached, path, True, _sha256_file(path))

    records: list[SourceRecord] = []
    dropped = 0
    for row in fetch_rows(info, limit):
        record = normalize(row)
        if record is None:
            dropped += 1
            continue
        records.append(record)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(record.to_json() + "\n")
    sha = _sha256_file(path)
    meta = {
        "source": asdict(info),
        "limit": limit,
        "n_records": len(records),
        "n_dropped": dropped,
        "sha256": sha,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info("Fetched %d %s records (dropped %d) -> %s", len(records), info.name, dropped, path)
    return LoadResult(info, records, path, False, sha)


def clean_text(value: Any) -> str:
    """Coerce to str and strip; None -> ''. Deep cleaning (mojibake, dedupe) is Day 3."""
    return "" if value is None else str(value).strip()
