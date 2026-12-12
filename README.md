# Ethereal Canvas

A modular, Unix-style image **generation and editing** platform: a Vue 3
interface, a FastAPI control plane, a declarative model/component registry, a
content-addressed asset library, and Qwen-Image 2.1 as the default backend.
Video (MiniMax H3) is scaffolded and treated as a first-class modality.

## What it does

- **Text-to-image and image editing** (single to multi-reference), one shared
  pipeline, seeded reproducibility.
- **A real web UI** (Vue 3 + TypeScript + PrimeVue) with schema-driven model
  forms, so adding a model needs no new UI.
- **A queued job API** with live progress over Server-Sent Events and
  cancellation (`POST /v1/jobs`, `/v1/jobs/{id}/events`).
- **A component stack**: refiner, alternate VAE and LoRA/LyCORIS, validated
  before anything loads and recorded for reproducibility.
- **Abliterated models** as a first-class, never-silent option (e.g. the
  Heretic text encoder).
- **Video (T2V/I2V) and audio** on the same job/asset path (MiniMax H3; a
  deterministic stub is available for UI/tests).
- **An asset library that scales**: content-addressed, sharded, indexed,
  searchable by generation parameters, with lineage and reproduce/modify.

## Requirements

- NVIDIA GPU around ~120 GiB (GB10 class) for the full Qwen-Image 2.1
  pipeline; see `docs/user_guide.md`.
- The pinned `.venv-qi21` environment: `./scripts/setup_qi21_env.sh`.
- Upstream weight licences accepted per machine. The **Models** and
  **Components** screens show each upstream licence and its terms and offer
  *Accept*; **Model Manager** links weights that are already on the machine
  (Hugging Face cache, ComfyUI, …) by symlink instead of downloading them.
  `scripts/accept_model_license.py` and `scripts/download_models.py` remain
  available for headless setups. Weights are fetched separately and never
  redistributed here.
- Node.js ≥ 22 only to **rebuild** the frontend; the committed
  `frontend/dist` runs without it.

## Run

```bash
# UI + API on http://<host>:7860 (serves the Vue build and /v1 endpoints)
EC_PYTHON=$PWD/.venv-qi21/bin/python ./scripts/run.sh
```

Headless API only (for AI/agentic clients):

```bash
EC_API_TOKEN=secret EC_PYTHON=$PWD/.venv-qi21/bin/python ./scripts/run_api.sh
# REST/SSE on :7861; docs at /docs
```

### Development

```bash
# FastAPI + CLI tests (no GPU/weights needed)
python -m pytest tests/ -q            # or: pip install -r requirements-dev.txt

# Frontend dev server with proxy to the API on :7861
./scripts/frontend.sh dev             # http://localhost:5173

# Rebuild the committed bundle after frontend changes
./scripts/frontend.sh build

# End-to-end (starts the API with deterministic stub engines)
cd frontend && EC_PYTHON=$PWD/../.venv-qi21/bin/python npm run e2e
```

## Layout

```
frontend/  Vue 3 + TypeScript + PrimeVue SPA (dist/ is committed)
config/    registry overrides, server config
modules/   api, registry, engine, composition, assets, backends,
           job_runner, memory, prompt_engine, runtime, logging
docs/      architecture, user guide, developer guide, api, plans/, archive/
scripts/   run, run_api, setup_qi21_env, accept_model_license, frontend, ...
tests/     Python suite (backend, API, assets, engine, composition)
```

## Documentation

- `docs/architecture.md` — how the current system is put together.
- `docs/user_guide.md` — operation, costs, troubleshooting.
- `docs/developer_guide.md` — module map and how to extend.
- `docs/api.md` — the REST/SSE API for AI/agentic clients.
- `docs/model_manager.md` — reusing weights that already exist on the machine.
- `docs/plans/` — the implementation plan and status (M0–M6).

## License

This application's code is **GNU AGPL v3** (or later) — see `LICENSE`. That
covers **this code only**. Model weights are fetched separately by the operator
under their own upstream terms; nothing here grants them, and per-user
acceptance is enforced before any download. AGPL section 13 applies over the
network: serve a modified copy and you owe its users the source.
