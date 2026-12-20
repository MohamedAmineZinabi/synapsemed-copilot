"""Idempotently create the standard SynapseMed MLflow experiments.

Runs as the one-shot `mlflow-init` compose service once the tracking server is healthy.
Experiment names follow the blueprint taxonomy: synapsemed/{data,train,eval,gate}.
Keep the list in sync with `ml.tracking.EXPERIMENTS` (asserted by ml/tests/test_tracking.py).
"""

from __future__ import annotations

import os
import sys
import time

import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENTS: dict[str, str] = {
    "synapsemed/data": "Dataset curation runs: counts, token stats, manifests.",
    "synapsemed/train": "QLoRA fine-tuning runs: hyper-params, loss curves, adapters.",
    "synapsemed/eval": "Evaluation runs: base vs fine-tuned metrics on golden sets.",
    "synapsemed/gate": "CI quality-gate decisions and model promotions.",
}


def main() -> int:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    for attempt in range(30):
        try:
            client.search_experiments(max_results=1)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[mlflow-init] waiting for tracking server ({attempt + 1}/30): {exc}")
            time.sleep(2)
    else:
        print("[mlflow-init] tracking server never became reachable", file=sys.stderr)
        return 1

    for name, description in EXPERIMENTS.items():
        existing = client.get_experiment_by_name(name)
        if existing is None:
            exp_id = client.create_experiment(
                name, tags={"project": "synapsemed-copilot", "mlflow.note.content": description}
            )
            print(f"[mlflow-init] created {name} (id={exp_id})")
        elif existing.lifecycle_stage == "deleted":
            client.restore_experiment(existing.experiment_id)
            print(f"[mlflow-init] restored {name} (id={existing.experiment_id})")
        else:
            print(f"[mlflow-init] exists  {name} (id={existing.experiment_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
