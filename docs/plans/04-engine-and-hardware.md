# 04 — Inference Engine Abstraction, Hardware Binding & TensorFold

## 1. Why an engine layer

Today there is exactly one inference stack: PyTorch + `diffusers`/`transformers`
loaded in-process (`modules/backends/*`). Model choice, device choice and
loading strategy are scattered across backends, `modules/memory`, and env
flags (`EC_QI21_XFORMERS`, `EC_QI21_SEQUENTIAL_CPU_OFFLOAD`, ...).

The target introduces **one engine interface** so that:

- a model's *runtime* is a registry choice, not a code branch;
- hardware discovery and capability reporting live in one place;
- alternative engines (TensorFold, vendor runtimes, a future native diffusion
  engine) can be added without touching the UI or control plane.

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
    def describe(self) -> dict: ...           # versions, device, memory note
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

### 2.1 DiffusersEngine (the current path, wrapped)

`modules/engine/diffusers_engine.py` wraps the existing loaders
(`QwenImage21Backend`, and the legacy `TextToImageBackend`/`ImageEditBackend`/
`ImageInpaintBackend`). During migration it simply delegates to
`BackendAdapter`, preserving behaviour and keeping
`docs/user_guide.md` accurate. It is the engine for all DiT + VAE + video
samplers until/unless another engine can do better.

## 3. Hardware abstraction

`modules/engine/hardware.py` produces a `HardwareProfile` (`01` §4.6):

- enumerate accelerators (CUDA via torch, and Metal/HIP/XPU where the engine
  reports them), memory total/free, compute capability, unified-memory flag;
- report system RAM, CPU count, disk headroom for the asset store;
- cache the probe; expose it via `GET /v1/engines/hardware`.

This is the "hardware binding" half of the request: engines and the memory
planner read the profile instead of hard-coding device logic. It also lets the
UI warn *before* a run ("MiniMax H3 needs ~X GiB; 40 GiB free — Qwen 2.1 will
be unloaded").

## 4. TensorFold — honest scope

**What TensorFold is.** TensorFold is an open-source inference engine (Zig
binary) that runs large **language** models natively — Metal on Apple Silicon,
CUDA on NVIDIA (including the GB10 / DGX Spark that is this project's target
box), with HIP/XPU paths — and serves them over OpenAI-, Anthropic- and
Ollama-compatible HTTP APIs. It is LLM-/serving-focused; it is **not** a
diffusion or video sampler.

**Consequence.** TensorFold cannot (today) run the DiT/VAE/video stages that
produce the pixels. A plan that pretended otherwise would stall. So this plan
integrates TensorFold where it actually fits, through the same engine
interface, and keeps the diffusion path on `DiffusersEngine`:

| Role | Engine | Why |
|---|---|---|
| DiT denoise + VAE decode + video/audio synthesis | `DiffusersEngine` | diffusion/video sampler — TensorFold has no such path |
| Prompt rewriter / planner (PE-T2I, PE-I2I) | `TensorFoldEngine` (fallback: in-process transformers) | pure text-in/text-out LLM — exactly TensorFold's job |
| VLM captioning / auto-tagging for the AssetStore | `TensorFoldEngine` | text-out over image input |
| Hardware fingerprint / capability probe | `TensorFoldEngine.describe()` + `hardware.py` | TensorFold reports its device/support matrix |
| Text encoder | `DiffusersEngine` initially | see caveat below |

**Text-encoder caveat.** The diffusion pipeline consumes text-encoder
embeddings *in-process* (see `image_21.py:_ensure_text_encoder`, which swaps a
`Qwen3VLForConditionalGeneration` into `pipeline.text_encoder`). Routing that
through a TensorFold HTTP server is possible in principle but not free: it
requires either (a) a TensorFold-side endpoint that returns embeddings, or
(b) keeping the encoder in-process. Phase M5 starts with (b) and evaluates (a)
as an optimisation. The abliterated Heretic encoder (`06`) must remain a
drop-in either way.

### 4.1 TensorFoldEngine design

```
modules/engine/tensorfold.py
  - EngineClient: HTTP client for the OpenAI-compatible API
      POST /v1/chat/completions   (prompt rewrite, captioning)
  - model mapping: registry role -> TensorFold model tag
  - lifecycle: start/stop a local TensorFold server process, or attach to a
    remote one (EC_TENSORFOLD_URL)
  - health: available() probes /v1/models
  - fallback: if unavailable, prompt_engine uses the in-process transformers
    rewriter (current prompt_rewriter.py) with a logged, provenance-visible note
```

Config knobs (proposed):

```
EC_ENGINE=tensorfold|diffusers|stub        # force/inspect (default: auto)
EC_TENSORFOLD_URL=http://127.0.0.1:11434   # attach to an existing server
EC_TENSORFOLD_BIN=/path/to/tensorfold      # else managed locally
EC_TENSORFOLD_MODEL=<tag>                  # mapping for LLM roles
```

### 4.2 Open decision (D6)

If the intent is to run the **whole** pipeline (including diffusion/video) on
TensorFold, this plan needs an R&D track first, because the capability does not
exist today. Recommended first step: a small spike that (i) confirms the
GB10 support matrix, (ii) measures the prompt-rewriter/captioning roles
through TensorFold vs. the current in-process path, and (iii) asks TensorFold's
maintainers/vendor whether a diffusion sampler is on their roadmap. The engine
interface is deliberately shaped so a future `tensorfold_diffusion` engine
drops in without touching anything else.

## 5. Failure & fallback policy

- Engines never silently degrade. If a requested engine is unavailable, the job
  fails unless the *spec* named a fallback (`fallback_engine:` field), and the
  fallback is recorded in provenance.
- TensorFold being down degrades only the LLM roles (prompt rewrite becomes a
  no-op or in-process, logged), never image generation.
- `EC_ENGINE=stub` provides deterministic fake outputs for tests and the
  frontend E2E suite.

## 6. Acceptance criteria

- `EngineManager.select()` routes a Qwen-Image 2.1 job to `DiffusersEngine` and
  a prompt-rewrite role to `TensorFoldEngine` when available.
- `GET /v1/engines/hardware` reports the GB10 accelerators, memory, and
  unified-memory flag accurately.
- A TensorFold outage does not break image generation and is visible in logs.
- Engine + version appear in every job's provenance.
- The D6 decision is recorded (accepted as scoped, or an R&D spike is
  scheduled).
