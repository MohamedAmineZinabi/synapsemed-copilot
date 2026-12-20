"""Tests for the Ollama Modelfile template and MLflow naming conventions."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from ml.serving.ollama.render import render
from ml.tracking import EXPERIMENTS

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_base_modelfile_renders_deterministic_params() -> None:
    text = render(BASE_MODEL="qwen2.5:3b", TAG="qwen2.5-3b")
    lines = {line.strip() for line in text.splitlines()}
    assert "FROM qwen2.5:3b" in lines
    assert "PARAMETER temperature 0" in lines
    assert "PARAMETER seed 42" in lines
    assert "PARAMETER num_ctx 4096" in lines
    assert "${" not in text  # no unrendered placeholders


def test_base_modelfile_requires_base_model() -> None:
    with pytest.raises(KeyError):
        render(TAG="x")


def test_init_script_experiments_match_ml_tracking() -> None:
    """deploy/mlflow/init_experiments.py is standalone; keep its list in sync."""
    source = (REPO_ROOT / "deploy" / "mlflow" / "init_experiments.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "EXPERIMENTS":
            assert isinstance(node.value, ast.Dict)
            names = [str(k.value) for k in node.value.keys if isinstance(k, ast.Constant)]
    assert tuple(names) == EXPERIMENTS
