# Developer Guide

## Principles

Small, focused modules with explicit interfaces; determinism and auditability
first; no hidden global state. See `docs/architecture.md` for the layered
picture and `docs/plans/` for the design decisions behind it.

## Module map

| Module | Notes |
|---|---|
| `modules/api/` | FastAPI app (`server.py`), `jobs.py` (queued `JobManager`), `events.py` (SSE bus) |
| `modules/registry/` | `schema.py` (descriptors), `store.py` (load/validate/merge), `builtin.yaml` |
| `modules/engine/` | `protocol.py`, `hardware.py`, `__init__.py` (`EngineManager`), `diffusers_engine.py`, `stub.py` |
| `modules/composition/` | `spec.py` (validate), `pipeline.py` (`apply_components`) |
| `modules/assets/` | `store.py`, `index.py` (SQLite), `cli.py` |
| `modules/backends/` | concrete loaders: `image_21.py` (Qwen 2.1), legacy pair, `video.py` |
| `modules/runtime/` | `paths.py`, `model_access.py` (licence gate), `uploads.py` |
| `frontend/` | Vue 3 SPA; `dist/` is committed |

## Add a model (no code)

Add a descriptor to `modules/registry/builtin.yaml`, or better, to a local
override `config/registry.local.yaml` (start from
`config/registry.local.example.yaml`). An **enabled** entry must name a licence
known in `modules/runtime/model_access.py`. The UI renders the model's form
from `parameters_schema`; no new screen is needed. Adding a genuinely new
architecture also needs an engine loader (below).

## Add an engine

Implement `modules/engine/protocol.py:EngineProtocol` (`available`, `load`,
`unload`, `run`, `describe`, plus `key`, `capabilities`, `auto_selectable`) and
register it in `modules/engine/__init__.py:default_manager`. Set
`auto_selectable = False` for engines that must only be chosen explicitly
(like the deterministic stub).

## Add a component (LoRA / VAE / refiner)

Add a registry entry (`kind`, `compatible_families`, `license_key`,
`scale_range`). It appears in the component stack editor for those families.
Application is in `modules/composition/pipeline.py:apply_components`; refiner
chaining is not implemented yet and raises a clear `CompositionError`.

## Contracts

- **Backends** return payloads/bytes; the runtime persists them. No backend
  writes files or logs directly (`docs/model_backend_spec.md` §7 still holds).
- **Jobs**: `JobManager.submit(spec, task=...)`; one job runs at a time;
  progress is published via `EventBus` and stored in `job.events`.
- **Assets**: `AssetStore.ingest_bytes(...)`; files + sidecars are the source
  of truth, the SQLite index is rebuildable.

## Testing

```bash
pip install -r requirements-dev.txt      # fastapi, uvicorn, httpx2, pillow, ...
python -m pytest tests/ -q               # GPU-free: API, assets, engine, composition
./scripts/frontend.sh test               # vitest
./scripts/frontend.sh typecheck          # vue-tsc
./scripts/frontend.sh build              # rebuild frontend/dist (commit it)
cd frontend && EC_PYTHON=... npm run e2e # Playwright against EC_ENGINE=stub
```

Tests that need a GPU/weights are gated (`EC_RUN_BACKEND_TESTS=1`) or skip when
`torch`/`diffusers` are absent. CI (`.github/workflows/ci.yml`) runs the Python
suite, the frontend typecheck/unit/build with a committed-`dist` drift check,
an OpenAPI schema drift check, and the E2E suite.

## Frontend build & serve

`frontend/dist` is committed so the Python runtime needs no Node. FastAPI
mounts it at `/` when present. After changing the frontend, run
`./scripts/frontend.sh build` and commit the result: CI fails on drift, and
`npm run gen:api` regenerates `src/api/schema.gen.ts` from `/openapi.json`.

## Conventions

- All code, docs and commit messages are English; commits are small and atomic
  (`docs/OPENCODE_RULES.md`).
- No generated binaries are committed **except** `frontend/dist`, which is a
  deliberate exception (documented in `docs/OPENCODE_RULES.md`).

## Known limitations

- `apply_components` (LoRA/VAE) is implemented and unit-tested against a fake
  pipeline but not yet wired into the live `DiffusersEngine` (needs weights);
  refiner chaining is unimplemented.
- Video (MiniMax H3) has a real scaffold and a deterministic stub; the H3
  runtime and the abliterated Qwen3-VL-32B encoder are pending (see
  `docs/plans/m3-video-spikes.md`).
- TensorFold is an R&D discovery track, not implemented
  (`docs/plans/04-engine-and-hardware.md`).
