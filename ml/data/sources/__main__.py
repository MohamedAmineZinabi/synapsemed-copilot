"""Fetch + cache a source sample:  uv run python -m ml.data.sources pubmedqa --limit 50"""

from __future__ import annotations

import argparse
import logging

from ml.data.sources import SOURCES, get_loader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and cache a public dataset source.")
    parser.add_argument("source", choices=sorted(SOURCES))
    parser.add_argument("--limit", type=int, default=None, help="Sample mode: first N rows.")
    parser.add_argument("--refresh", action="store_true", help="Ignore the raw cache.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    result = get_loader(args.source)(limit=args.limit, refresh=args.refresh)
    info = result.info
    origin = "cache" if result.from_cache else f"hf:{info.hf_repo}@{info.revision[:8]}"
    print(
        f"{args.source}: {len(result.records)} records from {origin}\n"
        f"  licence: {result.info.license}\n  cache:   {result.cache_path}\n"
        f"  sha256:  {result.sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
