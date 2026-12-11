#!/usr/bin/env bash
# Frontend helper: install, dev, build or test the Vue SPA.
#
#   ./scripts/frontend.sh install   # npm ci (exact locked deps)
#   ./scripts/frontend.sh dev       # dev server on :5173 (proxies /v1 to :7861)
#   ./scripts/frontend.sh build     # build to frontend/dist (commit the result)
#   ./scripts/frontend.sh test      # vitest unit tests
#
# Node >= 22 is required to *rebuild*; running the app does not need Node,
# because frontend/dist is committed and served by FastAPI.
set -euo pipefail

APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FE="$APP_ROOT/frontend"
cd "$FE"

if ! command -v npm >/dev/null 2>&1; then
    echo "npm not found: install Node.js >= 22 to rebuild the frontend" >&2
    exit 1
fi

case "${1:-build}" in
    install) npm ci ;;
    dev) npm run dev ;;
    build) npm run build ;;
    test) npm run test ;;
    typecheck) npm run typecheck ;;
    *)
        echo "usage: $0 {install|dev|build|test|typecheck}" >&2
        exit 1
        ;;
esac
