"""FastAPI application entry point for SynapseMed ai-service."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aio_pika
import httpx
import ml
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from motor.motor_asyncio import AsyncIOMotorClient

from app.config import Settings, get_settings
from app.logging_config import configure_logging

logger = logging.getLogger("ai-service")


async def check_mongo(client: AsyncIOMotorClient[Any], timeout: float) -> dict[str, str]:
    try:
        await asyncio.wait_for(client.admin.command("ping"), timeout=timeout)
        return {"status": "ok"}
    except Exception as exc:  # noqa: BLE001
        logger.warning("MongoDB readiness check failed: %s", exc)
        return {"status": "error", "detail": str(exc)}


async def check_chroma(
    http_client: httpx.AsyncClient, chroma_url: str, timeout: float
) -> dict[str, str]:
    url = f"{chroma_url.rstrip('/')}/api/v1/heartbeat"
    try:
        response = await http_client.get(url, timeout=timeout)
        response.raise_for_status()
        return {"status": "ok"}
    except Exception as exc:  # noqa: BLE001
        logger.warning("ChromaDB readiness check failed: %s", exc)
        return {"status": "error", "detail": str(exc)}


async def check_rabbitmq(rabbitmq_url: str, timeout: float) -> dict[str, str]:
    try:
        connection = await aio_pika.connect_robust(rabbitmq_url, timeout=timeout)
        await connection.close()
        return {"status": "ok"}
    except Exception as exc:  # noqa: BLE001
        logger.warning("RabbitMQ readiness check failed: %s", exc)
        return {"status": "error", "detail": str(exc)}


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory for ai-service."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting ai-service (env=%s, llm_backend=%s, llm_base_url=%s, ml_version=%s)",
            cfg.app_env,
            cfg.llm_backend,
            cfg.llm_base_url,
            ml.__version__,
        )
        mongo_client: AsyncIOMotorClient[Any] = AsyncIOMotorClient(
            cfg.mongo_uri,
            serverSelectionTimeoutMS=int(cfg.readiness_timeout_seconds * 1000),
        )
        http_client = httpx.AsyncClient(timeout=cfg.readiness_timeout_seconds)

        app.state.settings = cfg
        app.state.mongo_client = mongo_client
        app.state.http_client = http_client

        try:
            yield
        finally:
            logger.info("Shutting down ai-service")
            await http_client.aclose()
            mongo_client.close()

    app = FastAPI(
        title="SynapseMed AI Service",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "ai-service",
            "ml_version": ml.__version__,
            "llm_backend": cfg.llm_backend,
        }

    @app.get("/ready", tags=["health"])
    async def ready() -> JSONResponse:
        timeout = cfg.readiness_timeout_seconds
        mongo_res, chroma_res, rabbit_res = await asyncio.gather(
            check_mongo(app.state.mongo_client, timeout),
            check_chroma(app.state.http_client, cfg.chroma_url, timeout),
            check_rabbitmq(cfg.rabbitmq_url, timeout),
        )
        components = {
            "mongodb": mongo_res,
            "chromadb": chroma_res,
            "rabbitmq": rabbit_res,
        }
        all_ok = all(item["status"] == "ok" for item in components.values())
        http_status = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(
            status_code=http_status,
            content={
                "status": "ready" if all_ok else "degraded",
                "service": "ai-service",
                "components": components,
            },
        )

    return app


app = create_app()
