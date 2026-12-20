"""Offline tests for the prediction runner (mocked OpenAI-compatible endpoint)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from ml.data.sources.base import SourceRecord
from ml.eval import predict
from ml.eval.predict import (
    Completion,
    ModelNotAvailableError,
    NoteBatch,
    check_ollama_model,
    latency_metrics,
    ollama_root,
    parse_model,
    percentile,
)

GOOD_JSON = json.dumps(
    {"symptoms": ["cough"], "diagnoses": ["bronchitis"], "medications": [], "red_flags": []}
)


def test_parse_model_splits_on_first_colon() -> None:
    spec = parse_model("ollama:qwen2.5:3b")
    assert (spec.provider, spec.name, spec.uri) == ("ollama", "qwen2.5:3b", "ollama:qwen2.5:3b")


@pytest.mark.parametrize("bad", ["qwen2.5", "ollama:", "hf:qwen", ":x"])
def test_parse_model_rejects_bad_specs(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_model(bad)


def test_ollama_root() -> None:
    assert ollama_root("http://localhost:11434/v1/") == "http://localhost:11434"
    assert ollama_root("http://h:1") == "http://h:1"


def _tags_client(names: list[str]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": n} for n in names]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_check_ollama_model_accepts_installed_and_latest_alias() -> None:
    check_ollama_model(_tags_client(["qwen2.5:3b"]), "http://x/v1", "qwen2.5:3b")
    check_ollama_model(_tags_client(["llama3:latest"]), "http://x/v1", "llama3")


def test_check_ollama_model_never_pulls_missing_model() -> None:
    with pytest.raises(ModelNotAvailableError):
        check_ollama_model(_tags_client(["qwen2.5:3b"]), "http://x/v1", "qwen2.5:3b-instruct")


def test_percentile_nearest_rank() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert percentile([float(i) for i in range(1, 21)], 95) == 19.0


def test_latency_metrics_ignore_failed_requests() -> None:
    comps = [
        Completion("x", 2.0, 10, 20, "stop"),
        Completion("x", 4.0, 10, 40, "length"),
        Completion(None, 9.0, None, None, None, error="timeout"),
    ]
    m = latency_metrics(comps)
    assert m["latency_mean_s"] == 3.0
    assert m["tokens_per_s_mean"] == 10.0
    assert m["request_error_rate"] == pytest.approx(1 / 3)
    assert m["truncated_output_rate"] == pytest.approx(1 / 3)


def test_run_end_to_end_with_mock_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = iter(["OK", GOOD_JSON, f"```json\n{GOOD_JSON}\n```", "I cannot do that."])
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": next(outputs)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        predict.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    records = [
        SourceRecord("augmented_notes", str(i), {"note": f"note {i} " + "x" * 50}) for i in range(3)
    ]

    def fake_load_notes(limit: int, allow_fallback: bool = True) -> NoteBatch:
        return NoteBatch(records[:limit], "hf:test@abc", True, "f" * 64)

    monkeypatch.setattr(predict, "load_notes", fake_load_notes)

    args = predict.build_parser().parse_args(
        [
            "--model",
            "ollama:qwen2.5:3b",
            "--limit",
            "3",
            "--output-dir",
            str(tmp_path),
            "--max-note-chars",
            "20",
        ]
    )
    summary = predict.run(args)

    assert seen[1]["temperature"] == 0.0 and seen[1]["seed"] == 42  # deterministic decoding
    assert seen[1]["messages"][0]["role"] == "system"
    metrics = summary["metrics"]
    assert metrics["json_validity_rate"] == pytest.approx(2 / 3)
    assert metrics["raw_json_validity_rate"] == pytest.approx(1 / 3)
    assert metrics["schema_pass_rate"] == pytest.approx(2 / 3)
    assert summary["params"]["used_real_data"] is True
    assert len(summary["params"]["schema_sha256"]) == 64

    lines = Path(summary["predictions_path"]).read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert len(lines) == 3 and first["input_truncated"] is True and first["input_chars"] == 20
    assert first["eval"]["schema_valid"] is True


def test_load_notes_falls_back_when_hf_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_: Any) -> Any:
        raise ConnectionError("offline")

    monkeypatch.setattr(predict.augmented_notes, "load", boom)
    batch = predict.load_notes(3)
    assert not batch.used_real_data and batch.data_source.startswith("fallback:")
    assert len(batch.records) == 3 and all(r.fields["note"] for r in batch.records)
    with pytest.raises(ConnectionError):
        predict.load_notes(3, allow_fallback=False)
