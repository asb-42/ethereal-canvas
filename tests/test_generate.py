"""End-to-end generation test.

Requires a working backend and downloaded weights, so it is skipped by
default. Run it on a provisioned machine with::

    EC_RUN_BACKEND_TESTS=1 python -m pytest tests/test_generate.py
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("EC_RUN_BACKEND_TESTS") != "1",
    reason="needs a loaded backend and weights; set EC_RUN_BACKEND_TESTS=1")


def test_basic_generate():
    from modules.job_runner.runner_simple import execute_task

    out = execute_task("generate", "A red bicycle on a beach", seed=42)
    assert out.endswith(".png")
