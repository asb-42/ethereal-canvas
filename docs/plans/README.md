# Ethereal Canvas — Extension Plan (v4)

This directory holds the plan for turning Ethereal Canvas from a
single-model Gradio application into a multi-model, multi-engine, **image and
video** generation/editing platform with a TypeScript frontend and a
scalable asset library.

It is a *plan*, not the implementation. Nothing here changes runtime
behaviour; the documents below are the agreed direction that follow-up work
implements in small, auditable steps (see `docs/OPENCODE_RULES.md`).

## Why this plan exists

The current application works, but it is boxed in by four decisions that this
plan revisits:

1. **Gradio owns the UI.** `modules/ui_gradio/ui.py` hard-codes the entire
   layout in one 680-line file. There is no place for an asset browser, a
   component (LoRA/VAE/refiner) stack editor, a video panel, or a
   composition canvas — and no way to add a model without hand-writing UI.
2. **One model, two roles.** `BackendAdapter` (`modules/backends/adapter.py`)
   routes text-to-image and editing to `QwenImage21Backend`
   (`modules/backends/image_21.py`). Adding a second model family means
   touching the adapter, the job runner, the config and the UI.
3. **No component layer.** There is no first-class notion of a refiner, an
   alternate VAE, or a LoRA stack; each is a code branch waiting to happen.
4. **No asset library.** Outputs land in `runtime/outputs/` with a metadata
   sidecar and a Markdown log, but nothing indexes, sorts, searches, or traces
   them — and a flat directory does not scale.

At the same time there are hard-won invariants this plan must *preserve*:

- **Determinism & reproducibility** (`docs/architecture_spec.md` §2.2): same
  prompt + seed + model + components ⇒ same pixels, recorded in metadata.
- **Auditability**: Markdown run log + Git commits (`modules/logging`).
- **Model-agnostic backends** behind a strict interface (`docs/model_backend_spec.md`).
- **Licence gating**: no weight is fetched without a recorded acceptance
  (`modules/runtime/model_access.py`).
- **Abliterated-model support**: the Heretic text encoder is a first-class
  feature, not a hack — and it must stay that way.
- **One resident pipeline on one large unified-memory box**: DGX Spark
  (GB10, ~128 GB unified) today, Mac Studio (~256–512 GB unified) as the
  perspective target (`docs/user_guide.md`).

## Goals (from the request)

| # | Goal | Document |
|---|------|----------|
| G1 | Replace Gradio with TypeScript + Vue 3 + PrimeVue | `02-frontend-migration.md` |
| G2 | Support more models, incl. MiniMax H3/H3-Image; **T2V and I2V equal to T2I and I2I** | `03-models-video-components.md` |
| G3 | Refiner, VAE and LoRA support | `03-models-video-components.md` |
| G4 | Asset library that **scales, sorts, and finds** assets (incl. by generation parameters) | `05-asset-management.md` |
| G5 | Evaluate TensorFold; keep an engine abstraction early, integration deferred | `04-engine-and-hardware.md` |
| G6 | Keep focus on generator + editor combinations (now also video) | all documents |
| G7 | Keep abliterated-model support consistent and first-class | `06-abliterated-support.md` |

### Clarified priorities (this revision)

- **Video is not a later add-on.** T2V and I2V are first-class siblings of
  T2I and I2I from the start: same job model, same asset treatment, same UI
  weight. Audio is a first-class output modality.
- **TensorFold is a discovery track, not a commitment.** The motivation is to
  understand what Imagination Studio does with TensorFold and whether that is
  useful *for us*. It is therefore lower priority, **but** the engine
  abstraction is worth defining early precisely so this (and future engines)
  can be evaluated without re-architecting.
- **Model extensibility means "no new UI per model."** A model must be
  addable by a registry descriptor; the frontend renders its parameter form
  from that descriptor. Capabilities (T2I/I2I/T2V/I2V/inpaint/compose) drive
  which controls appear.
- **Asset management is a library, not a workspace.** No "last 400 files"
  window; no flat directory. It must scale to large collections, sort cleanly,
  and let a user retrieve *all* generation parameters years later to
  **reproduce or modify** a generation.
- **`frontend/dist` is committed** so the Python app never requires Node at
  runtime.

## Hardware targets (this is not a small-VRAM app)

The app targets **large unified-memory workstations**, not GPUs with 8 GB
VRAM:

| Tier | Hardware | Memory | Role |
|---|---|---|---|
| Primary | **DGX Spark (GB10)** | ~128 GB unified (~120 GiB usable) | current development + main target |
| Perspective | **Mac Studio** (Apple Silicon, Metal/MPS) | ~256–512 GB unified | next target; same large-resident-model philosophy |
| Explicit non-target | small discrete GPUs | 8–24 GB VRAM | not designed for; offload paths are **not** the priority |

Consequences that override older assumptions:

- **Unified memory, not discrete VRAM.** CPU/GPU share one pool, so
  `enable_model_cpu_offload` / sequential offload does not free device memory
  (measured: same peak, ~6× slower). It stays **off** by default; the memory
  planner optimises residency and unloading, not offload.
- **Big models may stay resident**, but not all at once: Qwen-Image 2.1 and a
  33B MiniMax H3 family still cannot co-reside in 128 GB, so the runtime
  unloads one family before loading another.
- **Apple Silicon is a first-class future path**, which is another reason the
  engine abstraction stays device-agnostic (`metal`/`mps` is a device kind).
- **Clustering multiple Sparks is explicitly out of scope for this expansion**
  (see non-goals); no multi-node scheduling is designed in.

## Target shape in one picture

```
  Browser (Vue 3 + TS + PrimeVue + Vite; schema-driven model forms)
        │  REST + Server-Sent Events
        ▼
  Backend control plane (FastAPI, extends modules/api)
        │  JobSpec / CompositionSpec
        ▼
  ModelRuntime ── EngineManager ──┬─ DiffusersEngine (DiT/VAE + video/audio samplers)
        │                         ├─ (experimental) TensorFold / other LLM engines
        │                         └─ stub engine (tests)
        ▼
  AssetLibrary (sharded content-addressed blobs + SQLite index + provenance)
        │
        ▼
  Audit: metadata sidecars · Markdown runlog · Git commits
```

The current Gradio UI and `BackendAdapter` keep working during the whole
migration; the new UI and API are additive until parity is proven.

## Document map

| File | Contents |
|------|----------|
| `01-target-architecture.md` | Target layers, new module map, core contracts (models, components, queued jobs, assets), determinism/licence invariants, old→new mapping |
| `02-frontend-migration.md` | Gradio → Vue 3 + TypeScript + PrimeVue, screens, schema-driven forms, parity matrix, streaming, build/serve, testing, strangler migration |
| `03-models-video-components.md` | Model registry & capability model, MiniMax H3/H3-Image (incl. Qwen3-VL-32B text encoder), T2V/I2V as first-class, composition (base + refiner + VAE + LoRA), extensibility |
| `04-engine-and-hardware.md` | Engine abstraction, hardware/device abstraction, TensorFold discovery track and its honest scope, fallback policy |
| `05-asset-management.md` | Sharded content-addressed store, SQLite index, parameter-level search/sort, provenance/lineage, reproduce/modify, audio/video, retention/GC |
| `06-abliterated-support.md` | Policy and design for abliterated/uncensored models as a first-class, never-silent feature (text encoders incl. GGUF) |
| `07-delivery-roadmap.md` | Phases M0–M6, workstreams, exit criteria, testing strategy, risks, effort estimate, decisions |

## Cross-cutting decisions (decision log)

| ID | Decision | Status |
|----|----------|--------|
| D1 | Keep Python/FastAPI as the backend control plane; the UI becomes a separate SPA. | Accepted |
| D2 | Introduce an explicit **model registry** (declarative capability + parameter descriptors) as the single source of truth; the UI renders forms from it. | Accepted |
| D3 | Introduce a **composition layer** so refiner/VAE/LoRA are data, not code branches. | Accepted |
| D4 | Introduce a **queued job list** (many submitted, one running) as the primary API shape; synchronous helpers remain as sugar. | Accepted |
| D5 | Introduce a **sharded, content-addressed asset library** with a parameter-rich index and a provenance graph. | Accepted |
| D6 | Define the **engine abstraction early**; treat **TensorFold as a lower-priority discovery track** to evaluate Imagination Studio's usage and usefulness. | Accepted |
| D7 | Abliterated models are modelled as **safety variants** in the registry; selection is always explicit and recorded. | Accepted |
| D8 | Gradio is retained until full parity, then moved behind an opt-in flag and eventually removed. | Accepted |
| D9 | **T2V/I2V are equal-priority siblings of T2I/I2I**, not a follow-up phase. | Accepted |
| D10 | **Commit `frontend/dist`**; the Python runtime has no Node dependency. | Accepted (see note) |
| D11 | `frontend/dist` is a generated artifact; committing it is an explicit exception to the "no generated binaries" rule, documented in `docs/OPENCODE_RULES.md`. | Accepted |

## Assumptions & open questions

- **A1 — TensorFold's role is unknown until investigated.** Publicly it is an
  LLM-serving engine (Metal/CUDA/HIP/XPU, OpenAI-compatible). The concrete
  question is which role *Imagination Studio* gives it — plausibly serving
  large text encoders (e.g. a GGUF Qwen3-VL-32B) and/or prompt/vision
  helpers. `04` keeps this as a time-boxed discovery track; the engine
  boundary exists early so the answer can be acted on cheaply.
- **A2 — Target hardware.** Large **unified-memory** boxes: DGX Spark
  (GB10, ~128 GB) primary, Mac Studio (~256–512 GB) perspective; small-VRAM
  discrete GPUs are not a target (see "Hardware targets" above).
- **A5 — Clustering is out of scope.** Multi-Spark clustering is acknowledged
  as a future/complex direction but is not designed or built in this
  expansion stage.
- **A3 — MiniMax licence.** H3/H3-Image weights and the abliterated text
  encoder enter only through the `model_access` gate and are never
  redistributed.
- **A4 — Node toolchain.** Needed only to rebuild `frontend/`; the committed
  `frontend/dist` makes it optional for operators.

Resolved from the previous revision:

- ~~Q1 video in first release?~~ → Yes; T2V/I2V equal priority (D9).
- ~~Q2 concurrency?~~ → Queued job list, one running at a time (D4).
- ~~Q3 which abliterated models?~~ → First concrete target is the MiniMax H3
  `Qwen3-VL-32B` text encoder, incl. the abliterated GGUF variant (`06`).
- ~~Q5 commit dist?~~ → Yes (D10/D11).

Still open:

- **Q4** Exact TensorFold role/benefit after the discovery spike (`04` §4).
- **Q5** Which additional model families beyond Qwen-Image and MiniMax H3 are
  wanted first (registry makes this cheap, but the H3 loader is the pilot).