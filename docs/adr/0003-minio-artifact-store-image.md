# ADR-0003 — S3 artifact store for MLflow: RustFS instead of MinIO

- **Status:** Accepted (owner decision, 2026-12-13)
- **Date:** 2026-12-13
- **Context:** Day 2 (MLflow stack)

## Context

The blueprint named MinIO as MLflow's S3-compatible artifact store (API `:9000`, console `:9001`).
Upstream MinIO stopped publishing community builds in late 2025. As of 2026-12-13:

| Option | Status |
|---|---|
| `minio/minio`, `minio/mc` on Docker Hub | Repositories removed (404 / pull access denied) |
| `quay.io/minio/*` | 401 Unauthorized |
| `dl.min.io` release binaries (archive) | HTTP 410 Gone |
| `pgsty/minio` (community rebuild of MinIO) | Available, but a third-party rebuild — **rejected** |
| Build MinIO from GitHub source | Possible; slow, ~1 GB build context, we'd own the build — **rejected** |
| `rustfs/rustfs` (independent Apache-2.0 S3-compatible server, official project image) | Available, same `:9000`/`:9001` layout — **chosen** |

## Decision

Use the **official RustFS image**, pinned by tag and digest:
`rustfs/rustfs:1.0.7@sha256:69bd3c4d8d79b74723bfd68c9fbd9085155d4d4b44a5a136d87502f3075cc68c`.

- The compose service is named `s3` (vendor-neutral); the image is overridable via `S3_IMAGE`.
- Credentials: `RUSTFS_ACCESS_KEY` / `RUSTFS_SECRET_KEY`, fed from `S3_ACCESS_KEY` / `S3_SECRET_KEY`.
- Console enabled on `:9001` (`RUSTFS_CONSOLE_ENABLE=true`), served at
  `http://localhost:9001/rustfs/console/` (the bare `/` returns 403). Healthcheck: `GET /health/ready`.
- The `mlflow-artifacts` bucket is created by `deploy/mlflow/init_bucket.py` (boto3, first-party
  `synapsemed-mlflow` image), so no vendor CLI image is needed.
- RustFS serves **path-style** S3 only (no `RUSTFS_SERVER_DOMAINS`), so boto3 clients use
  `addressing_style="path"` and the MLflow server sets `MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE=path`.
- MLflow proxies all artifact traffic (`--serve-artifacts --artifacts-destination s3://mlflow-artifacts`);
  host-side clients only need `MLFLOW_TRACKING_URI`, never S3 credentials.

## Consequences

- Swapping the store again (e.g. to AWS S3 or another S3 server) is a `.env` change plus the
  endpoint URL; nothing outside `deploy/` knows which server runs.
- The digest pin must be bumped deliberately when upgrading RustFS.
- Docs and the blueprint still say "MinIO" in places; read that as "the S3 artifact store".
