# syntax=docker/dockerfile:1.7

FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /workspace

# Copy workspace metadata and package sources
COPY pyproject.toml ./
COPY ml ./ml
COPY services/ai-service ./services/ai-service

# Install shared ml package and ai-service into an isolated venv (non-editable, CPU-only wheels)
RUN uv venv /opt/venv && \
    VIRTUAL_ENV=/opt/venv uv pip install \
      --no-sources \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      --index-strategy unsafe-best-match \
      ./ml ./services/ai-service && \
    /opt/venv/bin/python -c "import ml, app; print('Verified:', ml.__file__, app.__file__)"

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --gid 10001 appgroup && \
    useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /workspace/services/ai-service/app ./app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
