"""Idempotently create the MLflow artifact bucket in the S3 store (one-shot `s3-init` service).

Works against any S3-compatible server (RustFS today). Uses boto3 from the MLflow image, so no
vendor-specific CLI image is required. Path-style addressing: RustFS has no virtual-host routing
unless RUSTFS_SERVER_DOMAINS is configured.
"""

from __future__ import annotations

import os
import sys
import time

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


def main() -> int:
    bucket = os.environ.get("MLFLOW_ARTIFACT_BUCKET", "mlflow-artifacts")
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://s3:9000"),
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 3},
        ),
    )
    for attempt in range(30):
        try:
            existing = {b["Name"] for b in s3.list_buckets().get("Buckets", [])}
            break
        except (BotoCoreError, ClientError) as exc:
            print(f"[s3-init] waiting for S3 store ({attempt + 1}/30): {exc}")
            time.sleep(2)
    else:
        print("[s3-init] S3 store never became reachable", file=sys.stderr)
        return 1

    if bucket in existing:
        print(f"[s3-init] bucket exists: {bucket}")
    else:
        s3.create_bucket(Bucket=bucket)
        print(f"[s3-init] created bucket: {bucket}")
    try:
        s3.put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
        print(f"[s3-init] versioning enabled on {bucket}")
    except ClientError as exc:  # versioning is a nice-to-have, not a startup blocker
        print(f"[s3-init] WARNING: could not enable versioning: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
