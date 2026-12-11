#!/usr/bin/env python3
"""
Launcher for Ethereal Canvas.

One process serves the whole application: the REST/SSE API (``/v1``,
``/health``, ``/docs``) and the committed Vue build at ``/``
(``frontend/dist``). There is no Gradio anymore; Node.js is only needed to
*rebuild* the frontend, never to run it.

Startup fails fast if the API dependencies are missing. Model weights are not
required to launch: they load lazily on first use.
"""

import os
import socket
import sys
import warnings
from datetime import datetime
from pathlib import Path

# Set CUDA environment variables BEFORE any heavy imports.
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
# torch's native Triton override of aten::bmm needs Python.h, which is absent
# on some boxes; disabling the native JIT avoids that path entirely.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

warnings.filterwarnings("ignore", message=".*UserWarning: CUDA is not available.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*is deprecated.*")
warnings.filterwarnings("ignore", message=".*Getötet.*")


def log_message(message: str, level: str = "INFO") -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {level}: {message}", flush=True)


def setup_sequential_downloads() -> None:
    """Environment for sequential, resilient Hugging Face downloads."""
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DOWNLOAD_RETRY"] = "3"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HUGGINGFACE_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_HUB_DISABLE_PROGRESS_BARS"] = "1"


def check_dependencies() -> bool:
    """The API needs fastapi/uvicorn; the ML stack loads lazily, not here."""
    missing = []
    for module in ("fastapi", "uvicorn", "yaml"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        log_message(f"Missing dependencies: {', '.join(missing)}", "ERROR")
        log_message("Install them with: pip install -r requirements.txt", "ERROR")
        return False
    setup_sequential_downloads()
    return True


def check_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("localhost", port))
            return True
        except OSError:
            return False


def _resolve_port() -> int:
    """$PORT > config/server_config.yaml > 7860."""
    env_port = os.environ.get("PORT")
    if env_port:
        try:
            return int(env_port)
        except ValueError:
            log_message(f"Ignoring non-numeric PORT={env_port!r}", "WARN")
    config_path = Path(__file__).parent / "config" / "server_config.yaml"
    if config_path.is_file():
        try:
            import yaml

            cfg = yaml.safe_load(config_path.read_text()) or {}
            if cfg.get("port"):
                return int(cfg["port"])
        except Exception as exc:
            log_message(f"Could not read port from {config_path}: {exc}", "WARN")
    return 7860


def main() -> None:
    log_message("🚀 Starting Ethereal Canvas...")
    if not check_dependencies():
        sys.exit(1)

    sys.path.insert(0, str(Path(__file__).parent))

    port = _resolve_port()
    if not check_port_available(port):
        log_message(f"Port {port} is busy, trying alternatives...")
        for alt in range(port + 1, port + 10):
            if check_port_available(alt):
                port = alt
                log_message(f"Using port {port}")
                break
        else:
            log_message("No available ports found", "ERROR")
            sys.exit(1)

    try:
        import uvicorn

        from modules.api.server import app

        dist = Path(__file__).parent / "frontend" / "dist"
        if dist.is_dir():
            log_message(f"Serving UI from {dist} at http://0.0.0.0:{port}/")
        else:
            log_message(
                "frontend/dist is missing: API only. Build it with "
                "'./scripts/frontend.sh build'.", "WARN")

        uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
    except KeyboardInterrupt:
        log_message("👋 Shutting down Ethereal Canvas...")
    except Exception as exc:  # noqa: BLE001  (top-level launcher)
        log_message(f"Failed to launch: {exc}", "ERROR")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
