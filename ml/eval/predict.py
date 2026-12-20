"""Minimal prediction runner: run a served model over clinical notes and score JSON quality.

Day 2 scope: `--task extraction` against any OpenAI-compatible endpoint (Ollama on the host by
default), deterministic decoding, JSON metrics, optional MLflow logging (experiment
`synapsemed/eval`, artifacts proxied by the tracking server into MinIO).

Example (untrained base-model smoke baseline):
    uv run python -m ml.eval.predict --model ollama:qwen2.5:3b --task extraction \
        --limit 20 --log-mlflow
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

import ml
from ml.data.sources import augmented_notes
from ml.data.sources.base import SourceRecord
from ml.eval.metrics.json_metrics import PredictionEval, aggregate, evaluate_prediction
from ml.prompts import EXTRACTION_PROMPT_VERSION, build_extraction_messages, prompt_sha256
from ml.schemas.clinical_extraction import SCHEMA_PATH, SCHEMA_VERSION, schema_sha256

logger = logging.getLogger("ml.eval.predict")

DEFAULT_BASE_URL = "http://localhost:11434/v1"
SUPPORTED_PROVIDERS = ("ollama", "openai")  # both speak the OpenAI /v1 chat API
FALLBACK_NOTES = Path(__file__).with_name("fixtures") / "fallback_notes.jsonl"
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("artifacts") / "runs"


class ModelNotAvailableError(RuntimeError):
    """The requested model is not present on the serving endpoint."""


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    name: str

    @property
    def uri(self) -> str:
        return f"{self.provider}:{self.name}"


def parse_model(spec: str) -> ModelSpec:
    """'ollama:qwen2.5:3b' -> ModelSpec('ollama', 'qwen2.5:3b') (split on the FIRST colon)."""
    provider, sep, name = spec.partition(":")
    if not sep or not name or provider not in SUPPORTED_PROVIDERS:
        raise ValueError(f"--model must look like '<{'|'.join(SUPPORTED_PROVIDERS)}>:<name>'")
    return ModelSpec(provider, name)


def ollama_root(base_url: str) -> str:
    url = base_url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def check_ollama_model(client: httpx.Client, base_url: str, model: str) -> None:
    """Fail fast (never auto-pull) if the model tag is not installed."""
    response = client.get(f"{ollama_root(base_url)}/api/tags")
    response.raise_for_status()
    installed = {m["name"] for m in response.json().get("models", [])}
    aliases = installed | {n.removesuffix(":latest") for n in installed}
    if model not in aliases:
        raise ModelNotAvailableError(
            f"model {model!r} not installed in Ollama; installed: {sorted(installed)}"
        )


@dataclass(frozen=True)
class NoteBatch:
    records: list[SourceRecord]
    data_source: str  # "hf:<repo>@<rev>" | "hf-cache:..." | "fallback:<file>"
    used_real_data: bool
    sha256: str


def load_notes(limit: int, *, allow_fallback: bool = True) -> NoteBatch:
    try:
        result = augmented_notes.load(limit=limit)
        info = result.info
        origin = "hf-cache" if result.from_cache else "hf"
        return NoteBatch(
            result.records[:limit],
            f"{origin}:{info.hf_repo}@{info.revision[:12]}",
            True,
            result.sha256,
        )
    except Exception as exc:  # noqa: BLE001 — any download/parse failure triggers fallback
        if not allow_fallback:
            raise
        logger.warning("HF download failed (%s); using synthetic fallback notes", exc)
        lines = FALLBACK_NOTES.read_text(encoding="utf-8").splitlines()
        records = [SourceRecord.from_json(line) for line in lines if line.strip()][:limit]
        sha = hashlib.sha256(FALLBACK_NOTES.read_bytes()).hexdigest()
        return NoteBatch(records, f"fallback:{FALLBACK_NOTES.name}", False, sha)


@dataclass(frozen=True)
class Completion:
    text: str | None
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    error: str | None = None

    @property
    def tokens_per_s(self) -> float | None:
        if self.completion_tokens and self.latency_s > 0:
            return self.completion_tokens / self.latency_s
        return None


def chat_completion(
    client: httpx.Client,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    seed: int,
    max_tokens: int,
) -> Completion:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    start = time.perf_counter()
    try:
        response = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        response.raise_for_status()
        body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return Completion(None, time.perf_counter() - start, None, None, None, error=repr(exc))
    latency = time.perf_counter() - start
    choice = body["choices"][0]
    usage = body.get("usage") or {}
    return Completion(
        text=choice["message"].get("content"),
        latency_s=latency,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        finish_reason=choice.get("finish_reason"),
    )


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (deterministic, no numpy)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_metrics(completions: list[Completion]) -> dict[str, float]:
    ok = [c for c in completions if c.error is None]
    lat = [c.latency_s for c in ok]
    tps = [t for c in ok if (t := c.tokens_per_s) is not None]
    return {
        "latency_mean_s": sum(lat) / len(lat) if lat else 0.0,
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "tokens_per_s_mean": sum(tps) / len(tps) if tps else 0.0,
        "request_error_rate": (len(completions) - len(ok)) / len(completions)
        if completions
        else 0.0,
        "truncated_output_rate": sum(c.finish_reason == "length" for c in ok) / len(completions)
        if completions
        else 0.0,
    }


def _prediction_record(
    idx: int, rec: SourceRecord, note: str, truncated: bool, comp: Completion, ev: PredictionEval
) -> dict[str, Any]:
    return {
        "idx": idx,
        "source": rec.source,
        "source_id": rec.source_id,
        "input_sha256": hashlib.sha256(note.encode("utf-8")).hexdigest(),
        "input_chars": len(note),
        "input_truncated": truncated,
        "output": comp.text,
        "latency_s": round(comp.latency_s, 4),
        "prompt_tokens": comp.prompt_tokens,
        "completion_tokens": comp.completion_tokens,
        "finish_reason": comp.finish_reason,
        "request_error": comp.error,
        "eval": ev.to_record(),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    spec = parse_model(args.model)
    notes = load_notes(args.limit, allow_fallback=not args.no_fallback)
    if not notes.records:
        raise RuntimeError("no input notes loaded")

    started = datetime.now(UTC)
    out_dir = Path(args.output_dir) / (
        f"{started:%Y%m%dT%H%M%SZ}_{spec.name.replace(':', '-').replace('/', '-')}_{args.task}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"

    completions: list[Completion] = []
    evals: list[PredictionEval] = []
    with httpx.Client(timeout=args.timeout) as client:
        if spec.provider == "ollama":
            check_ollama_model(client, args.base_url, spec.name)
        if args.warmup:  # load weights into RAM so the first sample's latency is not skewed
            chat_completion(
                client,
                args.base_url,
                spec.name,
                [{"role": "user", "content": "Reply OK."}],
                temperature=0.0,
                seed=args.seed,
                max_tokens=4,
            )

        with predictions_path.open("w", encoding="utf-8", newline="\n") as fh:
            for idx, rec in enumerate(notes.records):
                full_note = str(rec.fields.get("note", ""))
                note = full_note[: args.max_note_chars]
                comp = chat_completion(
                    client,
                    args.base_url,
                    spec.name,
                    build_extraction_messages(note),
                    temperature=args.temperature,
                    seed=args.seed,
                    max_tokens=args.max_tokens,
                )
                ev = evaluate_prediction(comp.text)
                completions.append(comp)
                evals.append(ev)
                record = _prediction_record(idx, rec, note, len(full_note) > len(note), comp, ev)
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                logger.info(
                    "[%d/%d] %s latency=%.1fs json=%s schema=%s cov=%.2f%s",
                    idx + 1,
                    len(notes.records),
                    rec.source_id,
                    comp.latency_s,
                    ev.json_valid,
                    ev.schema_valid,
                    ev.field_coverage,
                    f" err={ev.error}" if ev.error else "",
                )

    metrics = {**aggregate(evals), **latency_metrics(completions)}
    params: dict[str, Any] = {
        "model": spec.uri,
        "provider": spec.provider,
        "model_role": "base",
        "base_url": args.base_url,
        "task": args.task,
        "temperature": args.temperature,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "max_note_chars": args.max_note_chars,
        "limit": args.limit,
        "n_samples": len(notes.records),
        "constrained_decoding": False,
        "warmup": args.warmup,
        "data_source": notes.data_source,
        "used_real_data": notes.used_real_data,
        "data_sha256": notes.sha256,
        "schema_version": SCHEMA_VERSION,
        "schema_sha256": schema_sha256(),
        "prompt_version": EXTRACTION_PROMPT_VERSION,
        "prompt_sha256": prompt_sha256(),
        "ml_version": ml.__version__,
    }
    summary: dict[str, Any] = {
        "started_at": started.isoformat(timespec="seconds"),
        "params": params,
        "metrics": metrics,
        "predictions_path": str(predictions_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.log_mlflow:
        summary["mlflow"] = log_to_mlflow(spec, params, metrics, out_dir, args.run_name)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return summary


def log_to_mlflow(
    spec: ModelSpec,
    params: dict[str, Any],
    metrics: dict[str, float],
    out_dir: Path,
    run_name: str | None,
) -> dict[str, str]:
    import mlflow

    from ml.tracking import EXP_EVAL, ensure_experiment, git_sha, tracking_uri

    exp = ensure_experiment(EXP_EVAL)
    name = run_name or f"smoke-baseline-{spec.name}-{params['task']}"
    with mlflow.start_run(experiment_id=exp.experiment_id, run_name=name) as active:
        mlflow.set_tags(
            {
                "stage": "smoke_baseline",
                "model_role": params["model_role"],
                "task": params["task"],
                "git_sha": git_sha(),
                "used_real_data": str(params["used_real_data"]).lower(),
            }
        )
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out_dir / "predictions.jsonl"))
        mlflow.log_artifact(str(out_dir / "summary.json"))
        mlflow.log_artifact(str(SCHEMA_PATH), artifact_path="schema")
        run_id = active.info.run_id
        artifact_uri = mlflow.get_artifact_uri()
    logger.info("MLflow run %s logged to %s (%s)", run_id, tracking_uri(), artifact_uri)
    return {
        "run_id": run_id,
        "experiment_id": exp.experiment_id,
        "artifact_uri": artifact_uri,
        "tracking_uri": tracking_uri(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a model over clinical notes and score it.")
    parser.add_argument("--model", required=True, help="e.g. ollama:qwen2.5:3b")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("PREDICT_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible base URL (default: host Ollama).",
    )
    parser.add_argument("--task", choices=["extraction"], default="extraction")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--max-note-chars",
        type=int,
        default=6000,
        help="Truncate notes so prompt+output fit a 4k context on CPU.",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout (s).")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--no-fallback", action="store_true", help="Fail if HF data is missing.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--run-name", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    if args.limit <= 0:
        print("--limit must be positive", file=sys.stderr)
        return 2
    try:
        summary = run(args)
    except ModelNotAvailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    params, metrics = summary["params"], summary["metrics"]
    print("\n=== Prediction summary ===")
    print(f"model        : {params['model']}  (task={params['task']}, n={params['n_samples']})")
    real = "REAL Hugging Face data" if params["used_real_data"] else "SYNTHETIC FALLBACK data"
    print(f"data         : {params['data_source']}  -> {real}")
    for key in (
        "json_validity_rate",
        "raw_json_validity_rate",
        "fenced_rate",
        "schema_pass_rate",
        "field_coverage",
        "latency_mean_s",
        "latency_p50_s",
        "latency_p95_s",
        "tokens_per_s_mean",
        "request_error_rate",
        "truncated_output_rate",
    ):
        print(f"{key:<23}: {metrics[key]:.4f}")
    print(f"predictions  : {summary['predictions_path']}")
    if "mlflow" in summary:
        run_info = summary["mlflow"]
        print(f"mlflow run   : {run_info['run_id']}  ({run_info['artifact_uri']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
