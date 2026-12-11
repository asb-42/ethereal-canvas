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
`video`, `image_to_video`, `reference_to_video`, `upscale`, `refine`.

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
| `MiniMaxAI/MiniMax-H3` | `minimax-h3` | `video`, `image_to_video`, `reference_to_video` | text, image, video, audio → video+audio | `diffusers` (or vendor) |
| `MiniMaxAI/MiniMax-H3-Image` | `minimax-h3` | `text_to_image`, `edit`, `compose`, `upscale` | text, image → image | `diffusers` (or vendor) |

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

## 3. Video support (new output modality)

Video is a new first-class output, not a bigger image:

- **Job type** `video` / `image_to_video` / `reference_to_video`; job output
  is one or more video assets (+ optional audio track).
- **Asset kind** `video` (mp4/webm) and `audio` (m4a/wav) in the AssetStore
  (`05`), with `duration`, `fps`, `resolution`, `has_audio` in metadata.
- **Progress**: video is long; SSE `progress` events report frame/step and
  fractional completion; the Jobs view shows ETA from measured rates.
- **Determinism**: seed + frame count + fps + model + components are recorded;
  note that some vendors' 2K regenerate stage is non-deterministic and must be
  flagged in provenance rather than promised reproducible.
- **UI**: `VideoView` with prompt/reference slots (9 image / 3 video / 3 audio),
  duration (4–15 s) + resolution controls, a `<video>` preview, a frame
  scrubber, and "export frames" / "use frame as image reference".
- **Config**: the `metadata.formats.video: "MP4"` hint already in
  `model_config.yaml` becomes real output handling rather than a comment.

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
- **Sequential offload stays off on unified-memory boxes** (measured verdict in
  `image_21.py`); keep that an explicit, recorded setting.
- Family switching (Qwen 2.1 ↔ MiniMax H3) forces a full unload/reload; the
  control plane shows this as a distinct, cancellable "loading model" phase.

## 6. R&D spikes required

| Spike | Question | Exit artifact |
|---|---|---|
| S1 | Does `diffusers` (or a vendor runtime) load MiniMax H3/H3-Image under the pinned env? | runnable loader or documented blocker |
| S2 | H3 video memory/time on the GB10 at 768p and 2K for 5 s / 15 s | measured table + recommendation |
| S3 | Which LoRA/VAE/refiner formats are common for the current + target families | compatibility matrix in `builtin.yaml` |
| S4 | Does an alternate VAE or refiner change determinism? | golden test + note |

## 7. Acceptance criteria

- Adding a model is a descriptor + optional loader, with no edits to UI or
  control plane.
- A `CompositionSpec` with base + ≥2 LoRAs + alternate VAE + refiner runs
  end-to-end, and its provenance fully reproduces it.
- An incompatible component fails before any model loads.
- A video job produces an `mp4` asset with audio metadata, streamable in the
  UI, seeded and provenance-recorded (or flagged non-reproducible if the model
  is).
- No two large model families are resident at once.
