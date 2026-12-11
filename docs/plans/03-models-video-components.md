# 03 — Model Expansion, Video, and the Component Stack

This document covers G2 (more models incl. MiniMax H3/H3-Image and video) and
G3 (refiner, VAE, LoRA). It assumes the contracts in
`01-target-architecture.md` (§4).

## 1. The model registry

Today a model is "the two ids in `model_config.yaml` that `BackendAdapter`
happens to read". The target makes models *data*:

- `modules/registry/builtin.yaml` ships descriptors for the models we support.
- `config/registry.local.yaml` (gitignored, optional) adds/overrides entries a
  user has locally.
- `modules/registry/store.py` validates and merges them into
  `ModelDescriptor` objects (`01` §4.1).
- A registry entry must name its `license_key`, which must exist in
  `model_access.MODEL_LICENSES`; an unknown key is an error, not a warning
  (this keeps the licence gate honest).

Adding a model becomes: write a descriptor + (if new) implement an engine
loader; nothing else changes. This is the concrete realisation of
`model_backend_spec.md` §10 ("no other module may require changes").

### 1.1 Capability model

Every descriptor declares `tasks` and `modalities`. The runtime refuses a job
whose task is not in `tasks` for the chosen model, with a clear message —
never a silent fallback.

Task vocabulary (initial): `text_to_image`, `edit`, `inpaint`, `compose`,
`text_to_video`, `image_to_video`, `reference_to_video`, `upscale`, `refine`.

### 1.2 Extensibility contract (no new UI per model)

A new model must require **only** a registry descriptor (plus an engine
loader if its architecture is genuinely new). The descriptor carries
`parameters_schema` and `ui` hints (`01` §4.1), so the frontend renders the
model's controls generically (`02` §4.1). The rule the implementation is held
to:

> Adding a model may add fields to a descriptor and a loader; it may not add a
> model-specific Vue view, endpoint, or config branch.

This is what turns "support more models" from an open-ended UI cost into a
bounded data change, and it is why the model registry lands in M0.

## 2. MiniMax H3 and H3-Image

MiniMax's H3 line (the "Hailuo 3.0" generation) is the headline model
expansion. As of this plan it is best understood as two related things:

- **MiniMax H3** — an omni-modal **video** model (33B). It takes text, images,
  video and audio as one unified context and produces 4–15 s clips at up to
  2K/24 fps with native stereo audio; up to 9 reference images, 3 video and 3
  audio clips per call. Open weights ship for the base module; a 2K
  *regenerate/upscale* module is API-only. Weights are under the MiniMax
  community licence.
- **H3-Image** — the sibling focused on high-resolution **image** generation
  and editing.

Neither is a drop-in for `QwenImage21Backend`. The plan treats them as a new
**family** with their own capability set:

| Descriptor id (proposed) | family | tasks | modalities | engine |
|---|---|---|---|---|
| `MiniMaxAI/MiniMax-H3` | `minimax-h3` | `text_to_video`, `image_to_video`, `reference_to_video` | text, image, video, audio → video+audio | `diffusers` (or vendor) |
| `MiniMaxAI/MiniMax-H3-Image` | `minimax-h3` | `text_to_image`, `edit`, `compose`, `upscale` | text, image → image | `diffusers` (or vendor) |

### 2.1 Text encoder: Qwen3-VL-32B (and its abliterated variant)

For MiniMax H3 the **text/conditioning encoder is Qwen3-VL-32B**. This is the
part the operator will actually want to vary, and it is where abliterated
support matters most for this family. It is modelled as a `text_encoder`
component with a `safety_variant` flag (`06`):

| Variant | id (proposed) | notes |
|---|---|---|
| stock | `MiniMaxAI/…Qwen3-VL-32B` (upstream) | default; the standard variant is known to sometimes add elements that were **not** prompted |
| abliterated | `pottokao/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-GGUF` | refusal behaviour removed; ships as **GGUF** (quantised); needs a GGUF-capable runner |

Consequences for the plan:

- **GGUF changes the engine story.** A GGUF encoder cannot be loaded by the
  in-process `transformers` path the way the Qwen-Image Heretic encoder is
  (`image_21.py:_ensure_text_encoder`). It needs a GGUF runtime
  (`llama.cpp`, `vLLM`, or possibly TensorFold). This is exactly the kind of
  question the TensorFold discovery track (`04`) should answer: whether a
  fast local runner can serve the encoder (ideally exposing embeddings, or a
  chat endpoint if the pipeline can consume it).
- **Quality is an empirical question.** Whether the abliterated encoder
  actually helps — and whether the stock one's unprompted additions are worse
  — can only be settled after implementation. The plan therefore treats it as
  an evaluation deliverable, not an assumption: a small fixed prompt set with
  "elements present / not prompted / instruction adherence" scoring, run for
  stock vs abliterated.
- **Never silent.** Selecting the abliterated encoder is explicit and recorded
  in provenance; see `06`.

Notes and constraints to resolve in the spike (see §6 and `07`):

- **Licence**: both go through `model_access` with their own `license_key`;
  the gate already supports "unknown ⇒ requires review" for exactly this.
- **Engine**: whether HF `diffusers` gains first-class H3 pipelines (as it did
  for Qwen-Image) or a vendor runtime is required is an open dependency.
  The engine abstraction (`04`) is designed so either can be added without
  touching the UI or control plane.
- **Memory**: a 33B omni-modal model plus its audio/2K path will not
  co-reside with the Qwen 2.1 pipeline on a 121.6 GiB box. The ModelRuntime
  must **unload one family before loading another** (a capability the current
  `adapter.shutdown()` half-has; `04` makes it explicit).

## 3. Video: T2V and I2V as first-class (equal to T2I/I2I)

Per D9, **text-to-video (T2V)** and **image-to-video (I2V)** are built and
prioritised **alongside** text-to-image and image-to-image, not as a later
phase. They use the same `JobSpec`/`CompositionSpec`, the same asset library,
the same progress/cancel model, and the same UI prominence.

- **Jobs**: `text_to_video`, `image_to_video`, `reference_to_video`; output is
  one or more video assets plus an optional audio track.
- **Audio is a first-class modality, not a side effect.** A video generator
  that produces sound (as H3 does) yields a paired `audio` asset (or an
  embedded audio stream) with its own metadata; the library indexes, plays,
  sorts and traces it like any other asset.
- **Asset kinds**: `video` (mp4/webm) and `audio` (m4a/wav) in the
  AssetLibrary (`05`), with `duration`, `fps`, `resolution`, `has_audio`,
  codec and sample rate in metadata.
- **Progress**: video is long; SSE `progress` events report frame/step and
  fractional completion; `JobsView` shows ETA from measured rates.
- **Determinism**: seed + frame count + fps + model + components are recorded;
  a vendor 2K *regenerate* stage that is not reproducible must be flagged in
  provenance rather than promised deterministic.
- **UI**: `VideoView` with prompt/reference slots (H3: up to 9 reference
  images, 3 video, 3 audio), duration (4–15 s) and resolution controls, a
  `<video>` preview with audio, a frame scrubber, "export frame as image
  asset", and "use frame/image as an I2I reference".
- **Config**: the `metadata.formats.video: "MP4"` hint already in
  `model_config.yaml` becomes real output handling rather than a comment.

The same registry-driven form mechanism (`02` §4.1) means a future video model
adds its duration/fps/reference fields via `parameters_schema`; `VideoView`
itself stays generic.

## 4. Component stack (refiner, VAE, LoRA)

G3 becomes a declarative `CompositionSpec` (`01` §4.3) that the engine
materialises. Conceptually:

```
base_model ──► [LoRA stack] ──► [Refiner] ──► [VAE decode] ──► asset
                   │              │              │
              load/fuse or     second-stage   swap VAE
              attach adapters  denoise pass
```

### 4.1 LoRA / LyCORIS

- Descriptor kind `lora` / `lycoris`, `compatible_families`, `scale_range`.
- Applied **in order** with per-item `weight`; provenance records id + weight
  + order (bit-for-bit reproducibility depends on it).
- Loading uses the diffusers adapter API
  (`pipeline.load_lora_weights(...)` / `set_adapters(...)`); for models whose
  runtime supports fusing, offer an optional "fuse for speed" toggle that is
  *recorded* because it can change numerics.
- Multi-LoRA: the engine validates compatibility against the base family and
  fails loudly on mismatch.

### 4.2 Alternate VAE

- Descriptor kind `vae`, `compatible_families`.
- Swapping `pipeline.vae` before decode; provenance records the VAE id.
- Typical uses: sharper/tiled VAE, fp16-fix VAEs, colour-faithful VAEs.
- Tiling (`enable_vae_tiling`) becomes a per-job toggle for large images.

### 4.3 Refiner

- Descriptor kind `refiner`, `compatible_families` (e.g. a same-family
  refinement checkpoint or a second-stage model).
- Represented as an ordered post-pass with its own `steps`, `strength`, and
  `scale`; the composition layer decides whether the refiner is part of the
  same pipeline or a separate pass with an intermediate image asset in
  lineage.
- If a family has no refiner, the option is simply absent for that model
  (registry-driven), which keeps the UI honest.

### 4.4 Text encoders (incl. abliterated)

- Kind `text_encoder`, with `safety_variant: true` for abliterated ones
  (`06-abliterated-support.md`). The current stock/heretic switch in
  `image_21.py` (`_ensure_text_encoder`, `TEXT_ENCODER_VARIANTS`,
  `HERETIC_MODEL_ID`) becomes the first entry of this kind.

### 4.5 Compatibility & validation

`modules/composition/pipeline.py` validates a `CompositionSpec` **before**
loading anything:

1. base model exists in the registry and supports the task;
2. every component's `compatible_families` contains the base family;
3. the licence gate passes for each model/component
   (`model_access.require`);
4. the composition fits the hardware budget (`04`) or the runtime states the
   unload/reload it will perform.

Failures are explicit and actionable (name the offending component and why).

## 5. Memory management implications

`modules/memory/manager.py` already offers load strategies and an OOM
fallback chain. The component layer multiplies the number of resident things
(base + adapter + refiner + VAE), so:

- The **provenance-visible** memory plan is produced before a run: which
  models load, which unload, expected peak. Reuse the measured table in
  `modules/memory/manager.py` and the calibration notes in `docs/user_guide.md`.
- **Target is unified memory**: DGX Spark (GB10, ~128 GB) primary, Mac Studio
  (~256–512 GB) perspective. Small-VRAM discrete GPUs are not a design target.
- **Sequential/CPU offload stays off on unified-memory boxes** (measured
  verdict in `image_21.py`: same peak, ~6× slower; the pool is shared). Keep
  that an explicit, recorded setting rather than a silent default.
- Family switching (Qwen 2.1 ↔ MiniMax H3) forces a full unload/reload; the
  control plane shows this as a distinct, cancellable "loading model" phase.
- **No clustering**: one box, one resident pipeline. Multi-Spark is a future
  direction, out of scope for this stage.

## 6. R&D spikes required

| Spike | Question | Exit artifact |
|---|---|---|
| S1 | Does `diffusers` (or a vendor runtime) load MiniMax H3/H3-Image under the pinned env? | runnable loader or documented blocker |
| S2 | H3 video memory/time on the GB10 at 768p and 2K for 5 s / 15 s | measured table + recommendation |
| S3 | Which LoRA/VAE/refiner formats are common for the current + target families | compatibility matrix in `builtin.yaml` |
| S4 | Does an alternate VAE or refiner change determinism? | golden test + note |
| S5 | H3 Qwen3-VL-32B text encoder: does stock inject unprompted elements, and does the abliterated variant improve adherence? | fixed prompt set + scoring sheet (stock vs abliterated) |
| S6 | Can a GGUF/quantised encoder run via `llama.cpp`/`vLLM`/**TensorFold** and feed the pipeline (embeddings or compatible endpoint)? | runtime decision + bridge design |

## 7. Acceptance criteria

- Adding a model is a descriptor + optional loader, with no edits to UI or
  control plane.
- A `CompositionSpec` with base + ≥2 LoRAs + alternate VAE + refiner runs
  end-to-end, and its provenance fully reproduces it.
- An incompatible component fails before any model loads.
- T2V and I2V run through the same job/asset path as T2I/I2I; a video job
  produces an `mp4` (+ audio) asset streamable in the UI, seeded and
  provenance-recorded (or flagged non-reproducible if the model is).
- The H3 text encoder (stock and abliterated GGUF) can be selected explicitly;
  the chosen variant is recorded in provenance; the S5/S6 evaluation is
  documented.
- No two large model families are resident at once.
