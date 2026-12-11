# 01 — Target Architecture

## 1. Current state (baseline)

What exists today, so the migration is traceable:

| Concern | Current implementation |
|---|---|
| UI | `modules/ui_gradio/ui.py` (Gradio `Blocks`, 680 lines, inline handlers) |
| Entry point | `launch_ethereal_canvas.py` → `modules.ui_gradio.launch_ui` |
| HTTP API | `modules/api/server.py` (FastAPI, Bearer token, `/v1/generate`, `/v1/edit`, `/v1/files`, port 7861) |
| Routing | `modules/backends/adapter.py:BackendAdapter` (lazy t2i/edit/inpaint, shared 2.1 pipeline) |
| Model | `modules/backends/image_21.py:QwenImage21Backend` (generate + edit + encoder swap + rewriter) |
| Legacy models | `modules/backends/text_to_image.py`, `image_edit.py`, `image_inpaint.py` |
| Base contract | `modules/models/base.py:GenerationBackend` |
| Orchestration | `modules/job_runner/runner_simple.py` (global adapter, ad-hoc) |
| Prompt/seed | `modules/prompt_engine/{engine,seed,templates}.py` (thin) |
| Paths | `modules/runtime/paths.py` (`REPO_ROOT`, `runtime/*`, model cache) |
| Licence gate | `modules/runtime/model_access.py` (`MODEL_LICENSES`, acceptances JSON) |
| Memory | `modules/memory/manager.py`, `profiler.py` (retry/OOM strategies) |
| Images | `modules/img_read/reader.py` (`ImageData`), `modules/img_write/writer.py` |
| Audit | `modules/logging/logger.py` (Markdown `logs/runlog.md` + Git commits) |
| Config | `config/model_config.yaml`, `server_config.yaml`, `ui_config.yaml` |

The seams are already good (adapters, paths, licence gate, memory layer). The
plan mostly *names* those seams and widens them rather than rewriting.

## 2. Target layers

```
┌──────────────────────────────────────────────────────────────────────┐
│ L5  Frontend — Vue 3 + TS + PrimeVue (frontend/)                      │
│     Generate · Edit · Compose · Inpaint · Video · Components ·        │
│     Assets · Models · Jobs · Settings                                 │
└───────────────▲──────────────────────────────────────────────────────┘
                │ REST (OpenAPI) + SSE job events
┌───────────────┴──────────────────────────────────────────────────────┐
│ L4  Control plane — FastAPI (modules/api)                             │
│     /v1/jobs  /v1/models  /v1/components  /v1/assets  /v1/engines      │
│     JobManager (queued, one running) · EventBus (SSE) · auth          │
└───────────────▲──────────────────────────────────────────────────────┘
                │ JobSpec / CompositionSpec
┌───────────────┴──────────────────────────────────────────────────────┐
│ L3  ModelRuntime (modules/runtime_v2 or modules/runtime/runtime.py)   │
│     resolves registry → composition → engine, applies determinism     │
│     + provenance, owns the single resident pipeline                   │
└───────▲───────────────────────────────▲──────────────────────────────┘
        │ EngineProtocol                │ EngineProtocol
┌───────┴──────────────┐        ┌───────┴──────────────────────────────┐
│ DiffusersEngine      │        │ TensorFoldEngine (modules/engine/     │
│ (torch; DiT+VAE+video│        │ tensorfold.py) — LLM components +     │
│ samplers)            │        │ hardware probe                        │
└──────────────────────┘        └──────────────────────────────────────┘
                │
┌───────────────┴──────────────────────────────────────────────────────┐
│ L2  Domain — modules/assets (AssetStore) · modules/registry ·         │
│     modules/prompt_engine · modules/img_read · modules/img_write      │
└───────────────▲──────────────────────────────────────────────────────┘
                │
┌───────────────┴──────────────────────────────────────────────────────┐
│ L1  Persistence & audit — sidecars · SQLite index · runlog · Git      │
└──────────────────────────────────────────────────────────────────────┘
```

Each layer may depend only on layers below it (carried over from
`docs/architecture_spec.md` §3). The old `BackendAdapter` is not deleted; it
becomes the legacy implementation of the DiffusersEngine's model loader
during the transition (see §8).

## 3. New module map (proposed)

```
modules/
  registry/            # NEW  declarative model & component registry
    __init__.py
    schema.py          # ModelDescriptor, ComponentDescriptor, Capability
    store.py           # load/validate/merge registry YAML + overrides
    builtin.yaml       # shipped descriptors (Qwen 2.1, MiniMax H3, ...)
  engine/              # NEW  inference engines behind one protocol
    __init__.py        # EngineManager, EngineProtocol, select()
    protocol.py
    diffusers_engine.py
    tensorfold.py
    hardware.py        # probe() -> HardwareProfile
  composition/         # NEW  base + refiner + VAE + LoRA -> runnable
    __init__.py
    spec.py            # CompositionSpec
    pipeline.py        # validate + materialise against an engine
  assets/              # NEW  content-addressed store + SQLite index
    __init__.py
    store.py
    index.py
    lineage.py
    gc.py
  runtime/
    runtime.py         # NEW  ModelRuntime (replaces job_runner's globals)
    ...                # existing paths.py, model_access.py, uploads.py kept
  api/
    server.py          # extended
    jobs.py            # NEW  JobManager
    events.py          # NEW  SSE EventBus
    models.py          # NEW  registry endpoints
    assets.py          # NEW  asset endpoints
    engines.py         # NEW  engine/hardware endpoints
  (ui_gradio/)         # retained, deprecated after parity
  backends/            # retained; wrapped by diffusers_engine during transition
```

`frontend/` lives at the repo root (see `02-frontend-migration.md`).

## 4. Core domain contracts

These are the interfaces everything else speaks. They are deliberately
plain data (dataclasses / pydantic models), serialisable, and immutable once
handed to the runtime.

### 4.1 ModelDescriptor

```python
@dataclass(frozen=True)
class ModelDescriptor:
    id: str                      # "Qwen/Qwen-Image-2.1"
    name: str
    family: str                  # "qwen-image-2.1", "minimax-h3", ...
    tasks: frozenset[str]        # {"text_to_image","edit","inpaint","video",...}
    modalities: frozenset[str]   # {"text","image","video","audio"}
    engine: str                  # preferred engine key, e.g. "diffusers"
    weights_layout: str          # "diffusers" | "transformers" | "single_file" | ...
    license_key: str             # key into model_access.MODEL_LICENSES
    safety_variants: dict        # {"encoders": ["stock","heretic"], ...}
    default_components: dict     # vae id, scheduler, recommended steps
    parameters_schema: dict      # declarative field list -> generic UI form
    ui: dict                     # capability panels, labels, grouping hints
    memory_profile: dict         # measured/estimated, per resolution
    notes: str
```

`parameters_schema` is the key to "no new UI per model": it declares the
fields, types, ranges and defaults (steps, guidance, duration, fps, reference
slots, …). The frontend renders a `DynamicParameterForm` from it
(`02-frontend-migration.md` §4), so adding a model is a registry change, not a
new Vue view.

### 4.2 ComponentDescriptor

```python
@dataclass(frozen=True)
class ComponentDescriptor:
    id: str                      # "lora/xxx", "vae/xxx", "refiner/xxx"
    kind: str                    # "lora" | "lycoris" | "vae" | "refiner"
                                 # | "text_encoder" | "controlnet" | "scheduler"
    compatible_families: tuple   # families it may attach to
    scale_range: tuple | None    # e.g. (0.0, 2.0) for LoRA weight
    license_key: str
    safety_variant: bool = False # True for abliterated/uncensored components
    source: str = ""             # HF repo / local path / URL
```

### 4.3 CompositionSpec

```python
@dataclass(frozen=True)
class CompositionSpec:
    base_model: str              # ModelDescriptor.id
    task: str                    # "text_to_image" | "edit" | ...
    components: tuple[AppliedComponent, ...]  # ordered refiner/VAE/LoRA stack
    parameters: dict             # steps, cfg, width/height, seed, references...

@dataclass(frozen=True)
class AppliedComponent:
    id: str                      # ComponentDescriptor.id
    enabled: bool
    weight: float | None         # LoRA scale
    order: int
```

### 4.4 JobSpec / Job / JobEvent

```python
@dataclass
class JobSpec:
    task: str
    composition: CompositionSpec
    prompt: str
    negative_prompt: str | None
    references: list[str]        # asset ids / uploads
    mask: str | None
    seed: int | None
    outputs_hint: dict           # n, format, resolution, duration...

# Job: { id, status, progress, created_at, finished_at, error, assets[], engine, provenance }
# JobEvent (SSE): { job, type: "queued|started|progress|log|asset|done|error|cancelled", data }
```

### 4.5 AssetRecord

See `05-asset-management.md` §3 for the full shape; the essential fields are
`id` (content hash), `kind` (`image`|`video`|`audio`|`mask`|`upload`), `path`,
`bytes`, `mime`, `width/height/duration`, `metadata` (prompt, seed, model,
components — the reproducibility set), `lineage` (parent asset ids), `tags`,
`created_at`.

### 4.6 EngineCapabilities / HardwareProfile

```python
@dataclass(frozen=True)
class EngineCapabilities:
    engine: str
    tasks: frozenset[str]        # what this engine can run
    modalities: frozenset[str]   # what it can consume/produce
    device_kinds: frozenset[str] # {"cuda","metal","hip","xpu","cpu"}

@dataclass(frozen=True)
class HardwareProfile:
    accelerators: list[dict]     # name, kind (cuda|metal|hip|xpu|cpu),
                                 # memory_total, memory_free, capability
    unified_memory: bool         # True on GB10 / Apple Silicon
    target_tier: str             # "dgx-spark" | "mac-studio" | "unknown"
    cpu_count: int
    system_ram_bytes: int
    disk_free_bytes: int
    notes: list[str]
```

The profile is **unified-memory-first**: on GB10 and Apple Silicon the CPU/GPU
pool is shared, so the memory planner reasons about total residency and
unload order rather than "move it to CPU to free VRAM". Single-node only;
multi-Spark clustering is out of scope (`§9`).

## 5. Job lifecycle (queued job list)

The control plane owns a **job list**: many jobs may be submitted, exactly one
runs at a time (one resident pipeline), the rest wait in a FIFO queue. This is
the accepted concurrency model (D4); it keeps the GB10 memory budget safe
while letting a user line up work and see it.

```
POST /v1/jobs  {JobSpec}
   → validate (registry, capabilities, licence, hardware budget)
   → AssetStore.resolve_references()
   → append to JobQueue (state: queued)
   → scheduler picks the next queued job when the runner is idle

GET /v1/jobs                 → list (queued / running / done / failed / cancelled)
GET /v1/jobs/{id}            → single job + provenance
GET /v1/jobs/{id}/events     → SSE: queued|started|progress(i,n)|log|asset|done|error|cancelled
POST /v1/jobs/{id}/cancel    → per-job cancel token (running or queued)
POST /v1/jobs/{id}/retry     → re-enqueue an unchanged spec (audited)
```

- **Single resident pipeline** is preserved: the queue serialises execution,
  and `ModelRuntime` only switches model families between jobs (unload/reload).
- **Queue controls** (settings): max queued jobs, optional per-job priority,
  pause/resume, and "cancel all queued". None of these change the one-at-a-time
  execution invariant.
- **Cancellation** generalises the existing `.abort_generation` flag into a
  per-job cancel token; a cancelled job never writes a partial asset.
- **Compatibility:** `POST /v1/generate` and `POST /v1/edit` remain as
  synchronous sugar over the job API (submit + await), so `docs/api.md` and the
  Gradio UI keep working unchanged.

## 6. Config evolution

Today: `model_config.yaml` holds model ids + generation defaults, read by
`runtime.paths.load_model_config()`.

Target: three co-operating files/sections, still YAML, still read-only at
runtime (`operations_spec.md` §5):

1. **Registry** (`modules/registry/builtin.yaml` + user override
   `config/registry.local.yaml`): what models and components *exist*.
2. **Profiles** (`config/profiles/*.yaml`): named presets ("fast 1024²",
   "card 2048²", "H3 video 5s") = a `CompositionSpec` seed. Replaces the
   ad-hoc `generation_defaults`.
3. **Server** (`config/server_config.yaml`): host/port/auth, job queue limits,
   asset root, engine selection hints.

`EC_MODEL_CONFIG` stays supported for the transition (points at a legacy
`model_config.yaml`, which a shim converts into registry + profile entries).

## 7. Determinism, provenance & invariants

Preserved and made explicit:

- **Seed authority** stays in `prompt_engine`; engines never invent seeds
  (`model_backend_spec.md` §5.2).
- Every job writes the full **reproducibility set** (model, components + order
  + weights, engine, seed, parameters, references) into the asset sidecar and
  the index. This is the contract that makes "same inputs ⇒ same output"
  auditable.
- **No hidden randomness**: engines report their engine + version in
  provenance; a diffusers upgrade is a provenance-visible change.
- **No silent substitution**: if a requested component/model/variant can't be
  loaded, the job fails loudly (this is what `06-abliterated-support.md`
  depends on).
- **Audit trail**: runlog + Git commits remain authoritative
  (`modules/logging`); the SQLite index is a *derived* cache and can be
  rebuilt from sidecars.

## 8. Backward compatibility during migration

| Legacy thing | During migration | End state |
|---|---|---|
| `BackendAdapter` | wrapped by `DiffusersEngine`; still routes t2i/edit/inpaint | folded into `ModelRuntime` + registry |
| `QwenImage21Backend` | used as the diffusers engine's Qwen loader | unchanged logic, called by engine |
| `runner_simple.py` | kept for the Gradio fallback path | removed once Gradio retires |
| `load_model_config()` | shimmed into registry entries | registry is source of truth |
| Gradio UI | default until Vue parity | opt-in flag, then removed |
| `POST /v1/generate`,`/v1/edit` | unchanged behaviour | kept as sugar |
| Heretic encoder switch | unchanged behaviour | generalised to safety variants (`06`) |

## 9. Non-goals (unchanged)

Carried over from `docs/design_rationale.md` unless explicitly revisited:

- No cloud/multi-node orchestration and **no multi-Spark clustering** in this
  expansion stage; no background workers beyond the job queue.
- No multi-user accounts; single-user execution, one running job (queued list).
- **No small-VRAM-first design.** Offload/quantisation paths are secondary;
  the target is large unified-memory workstations (DGX Spark, Mac Studio).
- No database for the *source of truth* (sidecars + Git); SQLite is a cache.
- No plugin marketplace in this version.

## 10. Acceptance criteria for this document

- A developer can name, for every new feature in `03`–`06`, the module and
  contract it plugs into without touching unrelated modules.
- The single-resident-pipeline and "queued, one running" invariants are
  explicit.
- The three legacy behaviours that must not regress (determinism, licence
  gating, abliterated encoder switching) each have a named mechanism above.
