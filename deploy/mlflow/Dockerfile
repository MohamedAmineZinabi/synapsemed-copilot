# syntax=docker/dockerfile:1.7
# MLflow tracking server + Model Registry (Postgres backend store, MinIO/S3 artifact store).
# Keep MLFLOW_VERSION in lockstep with the `mlflow-skinny` client pin in ml/pyproject.toml.

FROM python:3.11-slim

ARG MLFLOW_VERSION=3.18.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

RUN pip install \
      "mlflow==${MLFLOW_VERSION}" \
      "psycopg2-binary==2.9.10" \
      "boto3==1.35.99" && \
    groupadd --gid 10001 mlflow && \
    useradd --uid 10001 --gid mlflow --shell /usr/sbin/nologin --create-home mlflow

COPY --chown=mlflow:mlflow init_experiments.py init_bucket.py /opt/mlflow/

USER mlflow
WORKDIR /home/mlflow

EXPOSE 5000

HEALTHCHECK --interval=10s --timeout=5s --retries=12 --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)"
