# Ethereal Canvas — Extension Plan (v4)

This directory holds the normative plan for turning Ethereal Canvas from a
single-model Gradio application into a multi-model, multi-engine image **and
video** generation/editing platform with a TypeScript frontend.

It is a *plan*, not the implementation. Nothing here changes runtime
behaviour; the documents below are the agreed direction that follow-up work
implements in small, auditable steps (see `docs/OPENCODE_RULES.md`).

## Why this plan exists

The current application works, but it is boxed in by four decisions that this
plan revisits:

1. **Gradio owns the UI.** `modules/ui_gradio/ui.py` hard-codes the entire
   layout in one 680-line file. There is no place for an asset browser, a
   component (LoRA/VAE/refiner) stack editor, a video timeline, or a
   composition canvas.
2. **One model, two roles.** `BackendAdapter` (`modules/backends/adapter.py`)
   routes text-to-image and editing to `QwenImage21Backend`
   (`modules/backends/image_21.py`). Adding a second model family means
   touching the adapter, the job runner, the config and the UI.
3. **No component layer.** There is no first-class notion of a refiner, an
   alternate VAE, or a LoRA stack; each is a code branch waiting to happen.
4. **No asset layer.** Outputs land in `runtime/outputs/` with a metadata
   sidecar and a Markdown log, but nothing indexes, searches, tags, or traces
   them.

At the same time there are hard-won invariants this plan must *preserve*, not
trade away:

- **Determinism & reproducibility** (`docs/architecture_spec.md` §2.2): same
  prompt + seed + model + components ⇒ same pixels, recorded in metadata.
- **Auditability**: Markdown run log + Git commits (`modules/logging`).
- **Model-agnostic backends** behind a strict interface (`docs/model_backend_spec.md`).
- **Licence gating**: no weight is fetched without a recorded acceptance
  (`modules/runtime/model_access.py`).
- **Abliterated-model support**: the Heretic text encoder is a first-class
  feature, not a hack — and it must stay that way.
- **Single resident pipeline on one large GPU**: the GB10/121.6 GiB box (one
  readable review of the *current* code context lives in `docs/user_guide.md`).

## Goals (from the request)

| # | Goal | Document |
|---|------|----------|
| G1 | Replace Gradio with TypeScript + Vue 3 + PrimeVue | `02-frontend-migration.md` |
| G2 | Support more models, incl. MiniMax H3/H3-Image **and video** | `03-models-video-components.md` |
| G3 | Refiner, VAE and LoRA support | `03-models-video-components.md` |
| G4 | Asset management for generated files | `05-asset-management.md` |
| G5 | TensorFold as inference engine & hardware binding | `04-engine-and-hardware.md` |
| G6 | Keep focus on generator + editor combinations | all documents |
| G7 | Keep abliterated-model support consistent | `06-abliterated-support.md` |

## Target shape in one picture

```
  Browser (Vue 3 + TS + PrimeVue + Vite)
        │  REST + Server-Sent Events
        ▼
  Backend control plane (FastAPI, extends modules/api)
        │  JobSpec / CompositionSpec
        ▼
  ModelRuntime ── EngineManager ──┬─ DiffusersEngine  (DiT/VAE/video samplers, torch)
        │                         ├─ TensorFoldEngine (LLM parts: encoders, rewriters, VLMs)
        │                         └─ (future) other engines
        ▼
  AssetStore (content-addressed files + SQLite index + provenance)
        │
        ▼
  Audit: metadata sidecars · Markdown runlog · Git commits
```

The current Gradio UI and `BackendAdapter` keep working during the whole
migration; the new UI and API are additive until parity is proven.

## Document map

| File | Contents |
|------|----------|
| `01-target-architecture.md` | Target layers, new module map, core contracts (models, components, jobs, assets), determinism/licence invariants, old→new mapping |
| `02-frontend-migration.md` | Gradio → Vue 3 + TypeScript + PrimeVue, screens, parity matrix, streaming, build/serve, testing, strangler migration |
| `03-models-video-components.md` | Model registry & capability model, MiniMax H3/H3-Image, video path, composition (base + refiner + VAE + LoRA), compatibility validation |
| `04-engine-and-hardware.md` | Engine abstraction, hardware/device abstraction, TensorFold integration and its honest scope, fallback policy |
| `05-asset-management.md` | Content-addressed asset store, SQLite index, provenance/lineage, API + UI, retention/GC, migration of existing outputs |
| `06-abliterated-support.md` | Policy and design for abliterated/uncensored models as a first-class, never-silent feature |
| `07-delivery-roadmap.md` | Phases M0–M6, workstreams, exit criteria, testing strategy, risks, effort estimate, open questions |

## Cross-cutting decisions (decision log)

| ID | Decision | Status |
|----|----------|--------|
| D1 | Keep Python/FastAPI as the backend control plane; the UI becomes a separate SPA. | Proposed |
| D2 | Introduce an explicit **model registry** (declarative capability descriptors) as the single source of truth for what can be run. | Proposed |
| D3 | Introduce a **composition layer** so refiner/VAE/LoRA are data, not code branches. | Proposed |
| D4 | Introduce **async jobs** (submit → poll/stream) as the primary API shape; synchronous helpers remain as sugar. | Proposed |
| D5 | Introduce a **content-addressed asset store** with a provenance graph. | Proposed |
| D6 | TensorFold is integrated as an **engine for language-model components** and hardware discovery, not (yet) as a diffusion sampler. See `04` for the honest scope. | Needs confirmation |
| D7 | Abliterated models are modelled as **safety variants** in the registry; selection is always explicit and recorded. | Proposed |
| D8 | Gradio is retained until full parity, then moved behind an opt-in flag and eventually removed. | Proposed |

## Assumptions & open questions

- **A1 — TensorFold scope.** TensorFold (the Zig engine, Metal/CUDA/HIP/XPU,
  OpenAI-compatible API) today serves large *language* models; it has no
  diffusion or video sampler. This plan therefore uses it for the LLM
  components (text encoders where feasible, prompt rewriters, VLM captioning)
  and hardware binding, and keeps the diffusion/video path on diffusers/torch
  behind the same engine interface. **If the intent is to replace the whole
  inference stack with TensorFold, say so and `04` needs an R&D track first.**
- **A2 — Target hardware.** The plan assumes a single large-memory accelerator
  (GB10-class, ~120 GiB) as the primary target and keeps small-VRAM offload
  paths as secondary.
- **A3 — MiniMax licence.** H3/H3-Image weights ship under the MiniMax
  community licence; they enter the app only through the existing
  `model_access` gate and never redistributed.
- **A4 — Node/build toolchain.** The frontend requires Node.js + a package
  manager in the build environment; this is a new build dependency and is
  called out in `02`.
- **Q1** Should video generation be in scope for the first frontend release, or
  follow after image parity? (Recommendation: follow, `07` phases it.)
- **Q2** Is multi-user concurrency still a non-goal, or should the job model be
  built for more than one seat? (Recommendation: keep single-user, single
  resident pipeline; the job queue is serial.)
- **Q3** Which abliterated *base/image* models (not just text encoders) are in
  scope? `06` generalises the mechanism and lists candidates.
