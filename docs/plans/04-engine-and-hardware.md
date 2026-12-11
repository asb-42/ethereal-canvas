# 04 — Inference Engine Abstraction, Hardware Binding & TensorFold (Discovery)

## 1. Why an engine layer (and why early)

Today there is exactly one inference stack: PyTorch + `diffusers`/`transformers`
loaded in-process (`modules/backends/*`). Model choice, device choice and
loading strategy are scattered across backends, `modules/memory`, and env
flags (`EC_QI21_XFORMERS`, `EC_QI21_SEQUENTIAL_CPU_OFFLOAD`, ...).

The target introduces **one engine interface** so that:

- a model's *runtime* is a registry choice, not a code branch;
- hardware discovery and capability reporting live in one place;
- alternative engines can be evaluated without touching the UI or control
  plane.

**Priority note (D6).** TensorFold itself is a *lower-priority discovery
track*, not a committed dependency. But the **abstraction layer is cheap and
worth defining in M0**: it decouples "what runs a model" from "the app", and it
is what lets an experiment like TensorFold be tried (and abandoned) without
re-architecting. Define the seam early; fill it late.

## 2. EngineProtocol

```python
class EngineProtocol(Protocol):
    key: str                                  # "diffusers" | "tensorfold" | ...
    capabilities: EngineCapabilities          # tasks + modalities + device kinds

    def available(self) -> bool: ...          # real (imports/probe), not assumed
    def load(self, spec: CompositionSpec) -> LoadedModel: ...
    def unload(self, handle: LoadedModel) -> None: ...
    def run(self, handle, request: RunRequest,
            progress: ProgressCb, cancel: CancelToken) -> RunResult: ...
    def describe(self) -> dict:               # versions, device, memory note
```

`modules/engine/__init__.py` exposes `EngineManager.select(spec) ->
EngineProtocol` using a precedence rule:

1. an explicit `engine:` in the model descriptor wins;
2. otherwise the first registered engine whose `capabilities` cover the
   composition's `tasks`/`modalities` and whose hardware is present;
3. if none qualifies, the job fails with a clear "no engine can run X" error.

Selection is recorded in provenance — an engine switch is an auditable event,
not an invisible optimisation (`model_backend_spec.md` §9 forbids runtime
auto-switching; this makes the switch explicit and config-driven).

### 2.1 DiffusersEngine (the committed path)

`modules/engine/diffusers_engine.py` wraps the existing loaders
(`QwenImage21Backend`, and the legacy `TextToImageBackend`/`ImageEditBackend`/
`ImageInpaintBackend`). During migration it delegates to `BackendAdapter`,
preserving behaviour and keeping `docs/user_guide.md` accurate. It is the
engine for all image **and** video/audio samplers until another engine can do
better.

## 3. Hardware abstraction (the "hardware binding" half)

`modules/engine/hardware.py` produces a `HardwareProfile` (`01` §4.6):

- enumerate accelerators (CUDA via torch, and Metal/HIP/XPU where an engine
  reports them), memory total/free, compute capability, unified-memory flag;
- report system RAM, CPU count, disk headroom for the asset library;
- cache the probe; expose it via `GET /v1/engines/hardware`.

Engines and the memory planner read the profile instead of hard-coding device
logic. It also lets the UI warn *before* a run ("MiniMax H3 needs ~X GiB; 40
GiB free — Qwen 2.1 will be unloaded"). This part is useful regardless of
whether TensorFold is ever adopted, which is why it is in M0.

### 3.1 Deployment targets (unified memory first)

| Tier | Hardware | Memory | Device kind | Status |
|---|---|---|---|---|
| Primary | DGX Spark (GB10) | ~128 GB unified | `cuda` (unified) | current |
| Perspective | Mac Studio (Apple Silicon) | ~256–512 GB unified | `metal`/`mps` | next |
| Non-target | small discrete GPUs | 8–24 GB VRAM | `cuda` (discrete) | not designed for |

- **Unified memory changes the strategy.** CPU and GPU share one pool, so
  "offload to CPU" does not create headroom; the planner optimises *residency
  and unload order*, not offload. Sequential offload stays off by default.
- **Apple Silicon is a real future path**, so the engine protocol's device
  kinds include `metal`/`mps` and no engine may assume CUDA-only.
- **Single node only.** Clustering multiple Sparks is explicitly out of scope
  for this stage; the hardware layer reports one machine and the runtime is
  single-pipeline. Nothing is designed around multi-node scheduling.

## 4. TensorFold — a time-boxed discovery track

### 4.1 What we actually know

TensorFold is an open-source inference engine (Zig binary) that runs large
**language** models natively — Metal on Apple Silicon, CUDA on NVIDIA
(including the GB10 / DGX Spark that is this project's target box), with
HIP/XPU paths — and serves them over OpenAI-, Anthropic- and Ollama-compatible
HTTP APIs. Publicly it is LLM-/serving-focused; it is not a diffusion or video
sampler.

**The open question is not "can TensorFold replace diffusers?"** It is: *what
does Imagination Studio use TensorFold for, and is that useful to us?* The
plan does not assume an answer. It schedules the investigation and keeps the
seam ready.

### 4.2 Likely useful roles (hypotheses to test, not decisions)

| Hypothesis | Why it might matter | How to test |
|---|---|---|
| **Serve large GGUF text encoders** (e.g. H3's Qwen3-VL-32B, incl. the abliterated GGUF from `03` §2.1) | a 32B encoder is expensive to run; a fast local runner may beat in-process torch, and GGUF needs a GGUF runtime anyway | S6: does it expose embeddings (or a pipeline-consumable interface)? measure latency/memory |
| Prompt rewriter / planner (PE-T2I, PE-I2I) | pure text-in/text-out LLM — exactly TensorFold's job | compare against `prompt_rewriter.py` on a fixed set |
| VLM captioning / auto-tagging for the asset library | text-out over image input; enriches findability (`05`) | fixed image set; quality + latency |
| Hardware fingerprint / capability probe | TensorFold reports its own device/support matrix | compare with `hardware.py` |

### 4.3 Explicit non-goal for now

Running the DiT/VAE/video-sample loop on TensorFold. It has no such path
today. If that changes (or if Imagination Studio's pattern turns out to be
something else), the engine interface lets a new `tensorfold_*` engine drop in
without touching the control plane or UI.

### 4.4 TensorFoldEngine sketch (only if the discovery justifies it)

```
modules/engine/tensorfold.py
  - EngineClient: HTTP client for the OpenAI-compatible API
      POST /v1/chat/completions   (prompt rewrite, captioning)
      (embeddings endpoint only if the discovery confirms one)
  - model mapping: registry role -> TensorFold model tag
  - lifecycle: attach to EC_TENSORFOLD_URL or start/stop a local server
  - health: available() probes /v1/models
  - fallback: in-process transformers rewriter (current prompt_rewriter.py)
    with a logged, provenance-visible note
```

Config knobs (proposed, only relevant if adopted):

```
EC_ENGINE=tensorfold|diffusers|stub        # force/inspect (default: auto)
EC_TENSORFOLD_URL=http://127.0.0.1:11434   # attach to an existing server
EC_TENSORFOLD_BIN=/path/to/tensorfold      # else managed locally
EC_TENSORFOLD_MODEL=<tag>
```

### 4.5 Time box & exit

Discovery is capped (see `07` M6): one spike, a short written verdict
("useful for roles X; not useful for Y; adopt/defer/drop"), no production
dependency until the verdict says otherwise. The engine abstraction and the
hardware probe are delivered regardless.

## 5. Failure & fallback policy

- Engines never silently degrade. If a requested engine is unavailable, the job
  fails unless the *spec* named a fallback (`fallback_engine:` field), and the
  fallback is recorded in provenance.
- TensorFold being down degrades only the LLM roles (prompt rewrite becomes a
  no-op or in-process, logged), never image/video generation.
- `EC_ENGINE=stub` provides deterministic fake outputs for tests and the
  frontend E2E suite.

## 6. Acceptance criteria

- `EngineManager.select()` routes image/video jobs to `DiffusersEngine` and
  reports the engine + version in provenance.
- `GET /v1/engines/hardware` reports the active box (DGX Spark/GB10 now, Mac
  Studio/Metal as a supported device kind) — memory, unified-memory flag and
  target tier — independently of TensorFold.
- The engine abstraction exists and has a stub engine + tests in M0, so an
  alternative engine can be added without UI/control-plane changes.
- The TensorFold discovery produces a written verdict and, only if positive,
  an `EC_ENGINE=tensorfold` path for the LLM roles with in-process fallback.
- A TensorFold outage (if adopted) does not break image/video generation and
  is visible in logs.