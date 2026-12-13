"""Unit tests for ai-service health endpoints and configuration loading."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.config import Settings


def test_settings_defaults() -> None:
    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert cfg.llm_backend == "ollama"
    assert cfg.llm_base_url == "http://host.docker.internal:11434/v1"
    assert cfg.mongo_db == "synapsemed"


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BACKEND", "vllm")
    monkeypatch.setenv("LLM_BASE_URL", "http://vllm:8000/v1")
    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert cfg.llm_backend == "vllm"
    assert cfg.llm_base_url == "http://vllm:8000/v1"


def test_health_endpoint() -> None:
    app = app_main.create_app(Settings(_env_file=None))  # type: ignore[call-arg]
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "ai-service"
    assert body["ml_version"] == "0.1.0"


def test_ready_endpoint_all_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_main, "check_mongo", AsyncMock(return_value={"status": "ok"}))
    monkeypatch.setattr(app_main, "check_chroma", AsyncMock(return_value={"status": "ok"}))
    monkeypatch.setattr(app_main, "check_rabbitmq", AsyncMock(return_value={"status": "ok"}))

    app = app_main.create_app(Settings(_env_file=None))  # type: ignore[call-arg]
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["components"]["mongodb"]["status"] == "ok"
    assert body["components"]["chromadb"]["status"] == "ok"
    assert body["components"]["rabbitmq"]["status"] == "ok"


def test_ready_endpoint_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_main, "check_mongo", AsyncMock(return_value={"status": "ok"}))
    monkeypatch.setattr(
        app_main,
        "check_chroma",
        AsyncMock(return_value={"status": "error", "detail": "connection refused"}),
    )
    monkeypatch.setattr(app_main, "check_rabbitmq", AsyncMock(return_value={"status": "ok"}))

    app = app_main.create_app(Settings(_env_file=None))  # type: ignore[call-arg]
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["components"]["chromadb"]["status"] == "error"
