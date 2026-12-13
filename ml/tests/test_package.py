"""Basic smoke test for the shared ml package."""

import ml


def test_ml_package_version() -> None:
    assert ml.__version__ == "0.1.0"
