#!/usr/bin/env bash
# Start the Ethereal Canvas programmatic API (for AI/agentic users).
#
# Usage:
#   EC_API_TOKEN=secret EC_PYTHON=$PWD/.venv-qi21/bin/python ./scripts/run_api.sh
#   EC_API_TOKEN=secret EC_API_PORT=7861 ./scripts/run_api.sh
#
# Env:
#   EC_API_TOKEN  Bearer token the API requires (empty = open, warns at startup)
#   EC_API_HOST   bind address (default 127.0.0.1; use 0.0.0.0 only with a token)
#   EC_API_PORT   port (default 7861, so the Gradio UI on 7860 is untouched)
#   EC_PYTHON     interpreter (default .venv-qi21, same weights env as run.sh)
set -eu pipefail

APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_ROOT"

PYTHON="${EC_PYTHON:-$APP_ROOT/.venv-qi21/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
    echo "No usable interpreter at: $PYTHON" >&2
    echo "Create it with scripts/setup_qi21_env.sh, or point EC_PYTHON at one with requirements_qi21.txt installed." >&2
    exit 1
fi

if [[ -z "${EC_API_TOKEN:-}" ]]; then
    echo "WARNING: EC_API_TOKEN is unset, the API will accept unauthenticated requests." >&2
fi

HOST="${EC_API_HOST:-127.0.0.1}"
PORT="${EC_API_PORT:-7861}"

exec "$PYTHON" -m uvicorn modules.api.server:app --host "$HOST" --port "$PORT"
