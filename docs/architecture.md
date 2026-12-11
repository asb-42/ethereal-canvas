# Architecture Overview

Ethereal Canvas follows the Unix philosophy: small modules, single
responsibility, explicit interfaces. This document describes the **current**
system. The formal specifications in this directory (`architecture_spec.md`,
`model_backend_spec.md`, `data_flow.md`, `operations_spec.md`,
`design_rationale.md`) predate the Vue/API/asset work and are partially
superseded — where they disagree, this document and `docs/plans/` win.

## Layers

```
┌───────────────────────────────────────────────────────────────────────┐
│ UI — Vue 3 + TypeScript + PrimeVue (frontend/, built to frontend/dist) │
│ Generate · Edit · Video · Jobs · Models · Components · Assets · Settings│
└───────────────▲───────────────────────────────────────────────────────┘
                │ REST + Server-Sent Events (same origin)
┌───────────────┴───────────────────────────────────────────────────────┐
│ Control plane — FastAPI (modules/api)                                  │
│ JobManager (queued, one running) · EventBus (SSE) · auth · static UI   │
└───────────────▲───────────────────────────────────────────────────────┘
                │ spec -> engine
┌───────────────┴───────────────────────────────────────────────────────┐
│ Inference — modules/engine (EngineManager) + modules/backends          │
│ DiffusersEngine (torch/diffusers) · StubEngine (tests) · video backend │
└───────────────▲───────────────────────────────────────────────────────┘
                │
┌───────────────┴───────────────────────────────────────────────────────┐
│ Domain — registry · composition · prompt_engine · assets · img_read/write
└───────────────▲───────────────────────────────────────────────────────┘
                │
┌───────────────┴───────────────────────────────────────────────────────┐
│ Persistence & audit — asset store (blobs + sidecars + SQLite), runlog, │
│ Git                                                                    │
└───────────────────────────────────────────────────────────────────────┘
```

## Module map

| Module | Responsibility |
|---|---|
| `frontend/` | Vue 3 SPA; `dist/` is committed and served by the API |
| `modules/api/` | FastAPI app, job queue (`jobs.py`), SSE event bus (`events.py`), asset endpoints |
| `modules/registry/` | declarative model/component descriptors (`builtin.yaml` + local override) |
| `modules/engine/` | engine protocol, hardware probe, `EngineManager`, diffusers + stub engines |
| `modules/composition/` | `CompositionSpec`, validation, component application |
| `modules/assets/` | content-addressed store, SQLite index, lineage, gc, export/import, CLI |
| `modules/backends/` | the concrete model loaders (Qwen 2.1, legacy pair, video) |
| `modules/runtime/` | paths, model access/licence gate, uploads |
| `modules/memory/`, `modules/logging/`, `modules/prompt_engine/`, `modules/img_*` | memory strategies, audit log, prompt/seed, image IO |

## Key flows

**Job lifecycle.** `POST /v1/jobs` validates a spec against the registry and
licence gate, then enqueues it. `JobManager` runs exactly one job at a time
(single resident pipeline) in a worker thread; progress is published on an SSE
stream (`/v1/jobs/{id}/events`). `POST /v1/generate` and `/v1/edit` are
blocking sugar over the same queue.

**Asset ingestion.** Every produced file (image, video, audio) is ingested into
the content-addressed library: the blob is written under a two-level hash
fan-out, a JSON sidecar records it, and the SQLite index is updated. Files +
sidecars are the source of truth; the index is rebuildable
(`python -m modules.assets.cli rebuild`).

**Composition.** A `CompositionSpec` (base model + ordered LoRA/VAE/refiner
stack) is validated *before* anything loads, and `apply_components()` applies
LoRA/LyCORIS/VAE to a duck-typed pipeline. The stack is recorded in every
asset's parameters, so a job reproduces from provenance.

## Invariants

- **Determinism:** same prompt + seed + model + components ⇒ same output; the
  full reproducibility set is stored per asset.
- **Licence gating:** no weight is fetched without a recorded acceptance
  (`modules/runtime/model_access.py`); an enabled registry entry must name a
  known licence.
- **Abliterated support:** safety variants are first-class and never silently
  substituted (`docs/plans/06-abliterated-support.md`).
- **Single resident pipeline; queued concurrency:** one job runs at a time.
- **Audit:** runlog + Git commits remain authoritative; the SQLite index is a
  derived cache.
- **Unified-memory first:** the target is DGX Spark / Mac Studio, not small
  discrete GPUs; CPU offload is off by default.

## Extension points

- **Add a model** — add a descriptor to the registry (or a local override);
  the UI renders its form from `parameters_schema`. No new UI.
- **Add a component** (LoRA/VAE/refiner) — a registry entry; the composition
  editor shows it for compatible families.
- **Add an engine** — implement `EngineProtocol` and register it with
  `EngineManager`. See `docs/plans/04-engine-and-hardware.md`.
