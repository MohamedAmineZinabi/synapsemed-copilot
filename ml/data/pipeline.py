"""Dataset curation pipeline (Day 3).

    uv run python -m ml.data.pipeline --config ml/configs/data.yaml [--log-mlflow]

Stages:
  fetch (pinned revisions, raw cache) -> normalise -> exact + MinHash near dedupe
  -> PHI scrub hook (pluggable; no-op until Day 4) -> ChatML format + schema validation
  -> token-length filter -> deterministic hash split -> instruction-mix cap
  -> write {train,val,test}.jsonl -> build/verify frozen golden set -> leakage + schema audits
  -> byte-reproducible manifest.json (+ optional MLflow run in synapsemed/data)
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.data.clean import (
    DedupeDoc,
    TokenCounter,
    cross_overlap,
    deduplicate,
    hf_token_counter,
    normalize_text,
)
from ml.data.config import REPO_ROOT, DataConfig, SourceSpec, load_config, resolve
from ml.data.format import FORMATTERS, Drop, Example, extraction_target
from ml.data.golden import GoldenResult, select_golden, write_golden
from ml.data.manifest import (
    MANIFEST_VERSION,
    file_entry,
    rel_path,
    render_manifest,
    token_stats,
    write_manifest,
)
from ml.data.sources import SOURCES
from ml.data.sources.base import LoadResult, RowFetcher, SourceRecord
from ml.data.split import SPLITS, cap_task_share, split_examples
from ml.prompts import prompt_hashes
from ml.schemas.clinical_extraction import SCHEMA_VERSION, schema_sha256

logger = logging.getLogger("ml.data.pipeline")

# --------------------------------------------------------------------------------------------
# PHI scrubbing hook — Day 4 registers a Presidio-backed ScrubFn here; nothing else changes.
# --------------------------------------------------------------------------------------------
ScrubFn = Callable[[str], str]


def noop_scrub(text: str) -> str:
    """Identity scrubber. Sources are public / de-identified / synthetic (see DATA_CARD)."""
    return text


SCRUBBERS: dict[str, ScrubFn] = {"none": noop_scrub}


def map_strings(value: Any, fn: Callable[[str], str]) -> Any:
    """Apply `fn` to every string inside nested dict/list structures (keys untouched)."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [map_strings(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: map_strings(v, fn) for k, v in value.items()}
    return value


def dedupe_text(task: str, rec: SourceRecord) -> str:
    """The model-input text a record contributes (what must never leak across splits)."""
    f = rec.fields
    if task == "extraction":
        return str(f.get("note") or "")
    if task == "soap":
        return str(f.get("dialogue") or "")
    if task == "qa":
        return "\n".join([str(f.get("question") or ""), *[str(c) for c in f.get("contexts") or []]])
    return str(f.get("input") or "")


@dataclass
class PipelineResult:
    manifest: dict[str, Any]
    manifest_path: Path
    manifest_sha256: str
    split_files: dict[str, Path]
    golden: GoldenResult
    histogram_path: Path


# --------------------------------------------------------------------------------------------
def fetch_sources(
    cfg: DataConfig,
    fetchers: Mapping[str, RowFetcher] | None,
    raw_dir: Path,
    refresh: bool = False,
) -> list[tuple[SourceSpec, LoadResult]]:
    loaded = []
    for spec in cfg.sources:
        module = SOURCES[spec.loader]
        kwargs: dict[str, Any] = dict(spec.options)
        kwargs.update(limit=spec.limit, raw_dir=raw_dir, refresh=refresh)
        if fetchers and spec.key in fetchers:
            kwargs["fetch_rows"] = fetchers[spec.key]
        result: LoadResult = module.load(**kwargs)
        if result.info.revision != spec.revision:
            raise ValueError(
                f"{spec.key}: config pins {spec.revision[:12]} but loader uses "
                f"{result.info.revision[:12]} — update one so they agree"
            )
        logger.info(
            "%-26s %6d records (%s)",
            spec.key,
            len(result.records),
            "cache" if result.from_cache else "fetched",
        )
        loaded.append((spec, result))
    return loaded


def run_pipeline(
    cfg: DataConfig,
    *,
    token_counter: TokenCounter | None = None,
    scrub_fn: ScrubFn | None = None,
    fetchers: Mapping[str, RowFetcher] | None = None,
    raw_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    golden_dir: Path | None = None,
    rebuild_golden: bool = False,
    git_sha: str | None = None,
    refresh: bool = False,
) -> PipelineResult:
    artifacts_dir = artifacts_dir or cfg.artifacts_dir()
    golden_dir = golden_dir or cfg.golden_dir()
    raw_dir = raw_dir or artifacts_dir / "raw"
    scrub = scrub_fn or SCRUBBERS[cfg.scrubber]
    if token_counter is None:
        tk = cfg.tokenizer
        token_counter = hf_token_counter(
            tk["repo"],
            tk["revision"],
            tk.get("file", "tokenizer.json"),
            int(tk.get("overhead_per_message", 5)),
            int(tk.get("overhead_per_example", 3)),
        )
    if git_sha is None:
        from ml.tracking import git_sha as _git_sha

        git_sha = _git_sha()

    drops: dict[str, Counter[str]] = defaultdict(Counter)
    source_meta: dict[str, dict[str, Any]] = {}

    # 1. fetch ----------------------------------------------------------------------------
    loaded = fetch_sources(cfg, fetchers, raw_dir, refresh)

    # 2. normalise + collect dedupe docs ----------------------------------------------------
    records: dict[str, tuple[SourceSpec, SourceRecord]] = {}
    docs: list[DedupeDoc] = []
    for spec, result in loaded:
        info = result.info
        source_meta[spec.key] = {
            "loader": spec.loader,
            "task": spec.task,
            "hf_repo": info.hf_repo,
            "hf_config": info.hf_config,
            "split": info.split,
            "revision": info.revision,
            "licence": info.license,
            "homepage": info.homepage,
            "limit": spec.limit,
            "options": spec.options,
            "raw_records": len(result.records),
            "raw_sha256": result.sha256,
        }
        for rec in result.records:
            key = f"{spec.key}:{rec.source_id}"
            if key in records:
                drops[spec.key]["duplicate_source_id"] += 1
                continue
            normalized = SourceRecord(
                rec.source, rec.source_id, map_strings(rec.fields, normalize_text)
            )
            text = dedupe_text(spec.task, normalized)
            if not text.strip():
                drops[spec.key]["empty_after_normalize"] += 1
                continue
            records[key] = (spec, normalized)
            docs.append(DedupeDoc(key, text))

    # 3. dedupe (exact + near), canonical order ----------------------------------------------
    dd = deduplicate(docs, cfg.dedupe)
    for key in dd.exact_dups:
        drops[records[key][0].key]["exact_duplicate"] += 1
    for key in dd.near_dups:
        drops[records[key][0].key]["near_duplicate"] += 1
    logger.info(
        "dedupe: %d kept, %d exact, %d near", len(dd.kept), len(dd.exact_dups), len(dd.near_dups)
    )

    # 4. PHI scrub hook + 5. format & validate -----------------------------------------------
    examples: list[Example] = []
    for key in dd.kept:
        spec, rec = records[key]
        scrubbed = SourceRecord(rec.source, rec.source_id, map_strings(rec.fields, scrub))
        out = FORMATTERS[spec.task](scrubbed, spec.key, source_meta[spec.key]["licence"])
        if isinstance(out, Drop):
            drops[spec.key][out.reason] += 1
        else:
            examples.append(out)

    # 6. token-length filter -----------------------------------------------------------------
    lengths = token_counter.count_messages([e.messages for e in examples])
    min_tok, max_tok = int(cfg.filters["min_tokens"]), int(cfg.filters["max_tokens"])
    kept_examples: list[Example] = []
    for ex, n in zip(examples, lengths, strict=True):
        ex.n_tokens = n
        if n < min_tok:
            drops[ex.source]["too_short"] += 1
        elif n > max_tok:
            drops[ex.source]["too_long"] += 1
        else:
            kept_examples.append(ex)

    # 7. split + mix cap ---------------------------------------------------------------------
    sp = cfg.split
    splits = split_examples(kept_examples, sp["seed"], sp["train_lt"], sp["val_lt"])
    mix = cfg.mix
    mix_task = mix["instruction_mix_task"]
    splits["train"], capped = cap_task_share(
        splits["train"], mix_task, float(mix["instruction_mix_max_share"]), sp["seed"]
    )
    for ex in capped:
        drops[ex.source]["instruction_mix_cap"] += 1
    for key in sorted(drops):
        logger.info("drops %-26s %s", key, dict(sorted(drops[key].items())))
    for name in SPLITS:
        logger.info(
            "split %-5s %6d %s",
            name,
            len(splits[name]),
            dict(sorted(Counter(e.task for e in splits[name]).items())),
        )

    # 8. write splits ------------------------------------------------------------------------
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    split_files: dict[str, Path] = {}
    for name in SPLITS:
        path = artifacts_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for ex in sorted(splits[name], key=lambda e: e.record_id):
                fh.write(json.dumps(ex.to_record(), ensure_ascii=False, sort_keys=True) + "\n")
        split_files[name] = path

    # 9. golden set (test only) ----------------------------------------------------------------
    g = cfg.golden
    selected = select_golden(splits["test"], g["sizes"], int(g["seed"]), g.get("prefer_sources"))
    golden = write_golden(selected, golden_dir, rebuild=rebuild_golden)
    golden_examples = [e for task in selected for e in selected[task]]

    # 10. audits: schema validity + leakage -----------------------------------------------------
    extraction_checked = extraction_invalid = 0
    for ex in [*splits["train"], *splits["val"], *splits["test"], *golden_examples]:
        if ex.task == "extraction":
            extraction_checked += 1
            try:
                extraction_target(ex)
            except ValueError:
                extraction_invalid += 1
    if extraction_invalid:
        raise RuntimeError(f"{extraction_invalid} extraction targets failed schema validation")

    def as_docs(items: Sequence[Example]) -> list[DedupeDoc]:
        return [DedupeDoc(e.record_id, e.prompt_text()) for e in items]

    golden_ids = {e.record_id for e in golden_examples}
    leakage = {
        "train_vs_val": cross_overlap(as_docs(splits["train"]), as_docs(splits["val"]), cfg.dedupe),
        "train_vs_test": cross_overlap(
            as_docs(splits["train"]), as_docs(splits["test"]), cfg.dedupe
        ),
        "train_vs_golden": cross_overlap(
            as_docs(splits["train"]), as_docs(golden_examples), cfg.dedupe
        ),
        "val_vs_test": cross_overlap(as_docs(splits["val"]), as_docs(splits["test"]), cfg.dedupe),
        "golden_outside_test": len(golden_ids - {e.record_id for e in splits["test"]}),
    }
    leaks = sum(v["exact"] + v["near"] for k, v in leakage.items() if isinstance(v, dict))
    if leaks or leakage["golden_outside_test"]:
        raise RuntimeError(f"cross-split leakage detected: {leakage}")

    # 11. manifest ---------------------------------------------------------------------------
    edges = [int(e) for e in cfg.filters["histogram_edges"]]
    token_lengths: dict[str, dict[str, Any]] = {}
    for name in SPLITS:
        per_task: dict[str, Any] = {"_all": token_stats((e.n_tokens for e in splits[name]), edges)}
        for task in sorted({e.task for e in splits[name]}):
            per_task[task] = token_stats(
                (e.n_tokens for e in splits[name] if e.task == task), edges
            )
        token_lengths[name] = per_task
    histogram_path = artifacts_dir / "token_length_histogram.json"
    histogram_path.write_bytes(
        render_manifest(
            {
                name: {t: s["histogram"] for t, s in per.items()}
                for name, per in token_lengths.items()
            }
        ).encode("utf-8")
    )

    train_total = len(splits["train"])
    mix_count = sum(1 for e in splits["train"] if e.task == mix_task)
    target = mix["target_train_size"]
    for key, meta in source_meta.items():
        meta["drops"] = dict(sorted(drops[key].items()))
        meta["kept"] = sum(1 for n in SPLITS for e in splits[n] if e.source == key)

    def breakdown(items: Sequence[Example]) -> dict[str, Any]:
        return {
            "total": len(items),
            "by_task": dict(sorted(Counter(e.task for e in items).items())),
            "by_source": dict(sorted(Counter(e.source for e in items).items())),
        }

    root = REPO_ROOT if artifacts_dir.resolve().is_relative_to(REPO_ROOT) else artifacts_dir.parent
    files = sorted(
        [
            file_entry(p, root)
            for p in [*split_files.values(), histogram_path, *golden.files.values()]
        ],
        key=lambda f: f["path"],
    )
    total_drops = sum(sum(c.values()) for c in drops.values())
    total_raw = sum(m["raw_records"] for m in source_meta.values())
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": {"name": cfg.raw["dataset_name"], "version": cfg.raw["dataset_version"]},
        "config": {"path": rel_path(cfg.path, REPO_ROOT), "sha256": cfg.sha256()},
        "code": {"git_sha": git_sha},
        "schema": {
            "name": "ClinicalExtraction",
            "version": SCHEMA_VERSION,
            "sha256": schema_sha256(),
        },
        "prompts": prompt_hashes(),
        "tokenizer": {
            "name": token_counter.name,
            "sha256": token_counter.fingerprint,
            "overhead_per_message": token_counter.overhead_per_message,
            "overhead_per_example": token_counter.overhead_per_example,
        },
        "phi": {
            "scrubber": cfg.scrubber
            if scrub_fn is None
            else getattr(scrub_fn, "__name__", "custom")
        },
        "filters": cfg.filters,
        "dedupe": {
            "params": cfg.dedupe,
            "exact_removed": len(dd.exact_dups),
            "near_removed": len(dd.near_dups),
        },
        "split": {"method": "sha256(f'{source_id}:{seed}') % 100", **sp},
        "sources": dict(sorted(source_meta.items())),
        "counts": {
            "raw_records": total_raw,
            "dropped": total_drops,
            "drop_rate": round(total_drops / total_raw, 4) if total_raw else 0.0,
            "splits": {name: breakdown(splits[name]) for name in SPLITS},
        },
        "mix": {
            "task": mix_task,
            "max_share": mix["instruction_mix_max_share"],
            "train_count": mix_count,
            "train_share": round(mix_count / train_total, 4) if train_total else 0.0,
            "capped_out": len(capped),
            "train_total": train_total,
            "target_train_size": target,
            "train_size_within_target": int(target["min"]) <= train_total <= int(target["max"]),
        },
        "token_lengths": token_lengths,
        "golden": {
            "sizes": dict(sorted(golden.counts.items())),
            "source_split": "test",
            "seed": int(g["seed"]),
            "prefer_sources": g.get("prefer_sources") or {},
        },
        "audits": {
            "extraction_targets_checked": extraction_checked,
            "extraction_targets_invalid": extraction_invalid,
            "leakage": leakage,
        },
        "files": files,
    }
    manifest_path = artifacts_dir / "manifest.json"
    manifest_sha = write_manifest(manifest, manifest_path)
    logger.info("manifest %s sha256=%s", manifest_path, manifest_sha)
    return PipelineResult(
        manifest, manifest_path, manifest_sha, split_files, golden, histogram_path
    )


# --------------------------------------------------------------------------------------------
def log_to_mlflow(result: PipelineResult, cfg: DataConfig) -> dict[str, str]:
    import mlflow

    from ml.tracking import EXP_DATA, ensure_experiment, tracking_uri

    m = result.manifest
    counts = m["counts"]
    exp = ensure_experiment(EXP_DATA)
    run_name = f"{m['dataset']['name']}-v{m['dataset']['version']}"
    with mlflow.start_run(experiment_id=exp.experiment_id, run_name=run_name) as active:
        mlflow.set_tags(
            {
                "stage": "data_curation",
                "dataset_version": m["dataset"]["version"],
                "git_sha": m["code"]["git_sha"],
                "manifest_sha256": result.manifest_sha256,
            }
        )
        mlflow.log_params(
            {
                "config_sha256": m["config"]["sha256"],
                "split_seed": m["split"]["seed"],
                "train_lt": m["split"]["train_lt"],
                "val_lt": m["split"]["val_lt"],
                "max_tokens": m["filters"]["max_tokens"],
                "min_tokens": m["filters"]["min_tokens"],
                "dedupe_jaccard_threshold": m["dedupe"]["params"]["jaccard_threshold"],
                "tokenizer": m["tokenizer"]["name"],
                "phi_scrubber": m["phi"]["scrubber"],
                "schema_sha256": m["schema"]["sha256"],
                "manifest_sha256": result.manifest_sha256,
                "sources": ",".join(sorted(m["sources"])),
            }
        )
        metrics: dict[str, float] = {
            "raw_records": counts["raw_records"],
            "dropped": counts["dropped"],
            "drop_rate": counts["drop_rate"],
            "dedupe_exact_removed": m["dedupe"]["exact_removed"],
            "dedupe_near_removed": m["dedupe"]["near_removed"],
            "mix_train_share": m["mix"]["train_share"],
            "extraction_targets_invalid": m["audits"]["extraction_targets_invalid"],
        }
        for split, b in counts["splits"].items():
            metrics[f"n_{split}"] = b["total"]
            for task, n in b["by_task"].items():
                metrics[f"n_{split}_{task}"] = n
            stats = m["token_lengths"][split]["_all"]
            for stat in ("p50", "p95", "max", "mean"):
                metrics[f"tokens_{split}_{stat}"] = stats[stat]
        for task, n in m["golden"]["sizes"].items():
            metrics[f"n_golden_{task}"] = n
        for name, value in m["audits"]["leakage"].items():
            if isinstance(value, dict):
                metrics[f"leak_{name}"] = value["exact"] + value["near"]
        for key, meta in m["sources"].items():
            raw = meta["raw_records"] or 1
            metrics[f"drop_rate_{key}"] = round(1 - meta["kept"] / raw, 4)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(result.manifest_path))
        mlflow.log_artifact(str(result.histogram_path))
        run_id = active.info.run_id
        artifact_uri = mlflow.get_artifact_uri()
    return {
        "run_id": run_id,
        "experiment_id": exp.experiment_id,
        "artifact_uri": artifact_uri,
        "tracking_uri": tracking_uri(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the versioned SFT dataset + golden set.")
    parser.add_argument("--config", default="ml/configs/data.yaml")
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument(
        "--rebuild-golden",
        action="store_true",
        help="Overwrite the frozen golden set (bumps the benchmark).",
    )
    parser.add_argument("--refresh", action="store_true", help="Ignore raw caches and refetch.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(resolve(args.config))
    result = run_pipeline(cfg, rebuild_golden=args.rebuild_golden, refresh=args.refresh)
    m = result.manifest
    print("\n=== Dataset summary ===")
    for split, b in m["counts"]["splits"].items():
        print(f"{split:<5}: {b['total']:>6}  {b['by_task']}")
    print(
        f"mix  : {m['mix']['task']} = {m['mix']['train_count']} / {m['mix']['train_total']} "
        f"train ({m['mix']['train_share']:.1%}, cap {m['mix']['max_share']:.0%})"
    )
    print(
        f"dedupe: exact={m['dedupe']['exact_removed']} near={m['dedupe']['near_removed']}  "
        f"drop_rate={m['counts']['drop_rate']:.1%}"
    )
    print(f"golden: {m['golden']['sizes']} ({result.golden.status})")
    print(
        f"audits: extraction invalid={m['audits']['extraction_targets_invalid']}/"
        f"{m['audits']['extraction_targets_checked']}  leakage={m['audits']['leakage']}"
    )
    print(f"manifest: {result.manifest_path}  sha256={result.manifest_sha256}")
    if args.log_mlflow:
        info = log_to_mlflow(result, cfg)
        print(f"mlflow run: {info['run_id']}  ({info['artifact_uri']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
