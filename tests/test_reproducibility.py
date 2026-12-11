"""Determinism test: same prompt + seed must produce identical bytes.

Requires a working backend and downloaded weights, so it is skipped by
default. Run it on a provisioned machine with::

    EC_RUN_BACKEND_TESTS=1 python -m pytest tests/test_reproducibility.py
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("EC_RUN_BACKEND_TESTS") != "1",
    reason="needs a loaded backend and weights; set EC_RUN_BACKEND_TESTS=1")


def test_same_seed_same_output():
    from modules.job_runner.runner_simple import execute_task

    out1 = execute_task("generate", "A blue cube", seed=123)
    out2 = execute_task("generate", "A blue cube", seed=123)
    with open(out1, "rb") as f1, open(out2, "rb") as f2:
        assert f1.read() == f2.read()
