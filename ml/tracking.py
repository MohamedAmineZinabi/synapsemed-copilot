"""MLflow conventions shared by every SynapseMed pipeline stage.

`mlflow` is imported lazily so modules that only need the constants stay dependency-free.
"""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from mlflow.entities import Experiment

DEFAULT_TRACKING_URI = "http://localhost:5000"

EXP_DATA = "synapsemed/data"
EXP_TRAIN = "synapsemed/train"
EXP_EVAL = "synapsemed/eval"
EXP_GATE = "synapsemed/gate"
EXPERIMENTS: tuple[str, ...] = (EXP_DATA, EXP_TRAIN, EXP_EVAL, EXP_GATE)


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def ensure_experiment(name: str) -> Experiment:
    """Return the experiment, creating it if missing (idempotent)."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        mlflow.create_experiment(name, tags={"project": "synapsemed-copilot"})
        exp = mlflow.get_experiment_by_name(name)
    assert exp is not None
    return exp


def git_sha() -> str:
    """Short git SHA of the working tree (suffixed with -dirty), or 'unknown'."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"
