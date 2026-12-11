# Ethereal Canvas — Frontend

Vue 3 + TypeScript + PrimeVue + Vite SPA for Ethereal Canvas.
Backend: the FastAPI control plane in `modules/api` (see `docs/api.md`).

## Requirements

- Node.js ≥ 22 (see `.nvmrc`) to *rebuild* this app.
- Running the app does **not** need Node: `frontend/dist` is committed and
  served by FastAPI as a static directory.

## Commands

```bash
npm ci            # install exactly the locked dependencies
npm run dev       # dev server on :5173, proxies /v1 to the API on :7861
npm run build     # build to frontend/dist (commit the result)
npm run test      # vitest unit tests
npm run typecheck # vue-tsc
```

Run the API alongside the dev server:

```bash
EC_API_TOKEN=secret EC_PYTHON=$PWD/.venv-qi21/bin/python ../scripts/run_api.sh
```

## Layout

```
src/api/         typed client + types for the FastAPI endpoints
src/stores/      Pinia stores (models, jobs)
src/composables/ useJobStream (SSE)
src/components/  ModelPicker, TextEncoderPicker, DynamicParameterForm, ProgressPanel
src/views/       Generate, Edit, Jobs, Models, Settings, placeholders
```

The model form is **schema-driven**: `DynamicParameterForm` renders whatever
the selected model declares in `parameters_schema`, so adding a model needs no
new UI (docs/plans/02-frontend-migration.md §4.1).

## Serving

FastAPI mounts `frontend/dist` at `/` when the directory exists
(`modules/api/server.py`). Hash-based routing is used, so no server rewrite is
needed. If `frontend/dist` is absent, the API still runs and the Gradio UI
(`scripts/run.sh`) remains available.
