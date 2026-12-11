"""Input-validation tests for the job runner (GPU-free).

These exercise the fail-fast checks in ``runner_simple.execute_task``. They
must not touch a backend, weights or a GPU: an invalid request is rejected
before any model is loaded.
"""

import pytest

from modules.job_runner.runner_simple import execute_task


def test_empty_prompt():
    with pytest.raises(ValueError):
        execute_task("generate", "", seed=42)


def test_whitespace_only_prompt():
    with pytest.raises(ValueError):
        execute_task("generate", "   \n ", seed=42)


def test_invalid_image():
    with pytest.raises(FileNotFoundError):
        execute_task("edit", "A red bicycle", seed=42,
                     input_path="nonexistent.jpg")


def test_edit_without_input_path():
    with pytest.raises(ValueError):
        execute_task("edit", "A red bicycle", seed=42)


def test_invalid_task_type():
    with pytest.raises(ValueError):
        execute_task("invalid", "test", seed=42)


def test_device_falls_back_to_cpu_without_cuda():
    """The backend must pick CPU when CUDA is not available.

    Construction only (no ``load()``), so nothing is downloaded. Skipped on a
    real CUDA box, where the CPU fallback is not exercised.
    """
    try:
        import torch
        if torch.cuda.is_available():
            pytest.skip("CUDA available; CPU fallback not exercised")
    except ImportError:
        pass

    from modules.backends.text_to_image import TextToImageBackend

    assert TextToImageBackend().device == "cpu"
