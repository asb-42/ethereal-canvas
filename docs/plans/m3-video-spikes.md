# M3 — Video Spikes, Encoder Evaluation & Status

This note records what M3 implemented, and the state of the R&D items from
`03-models-video-components.md` §6 that cannot be settled without the MiniMax
H3 runtime and weights.

## 1. Implemented in M3 (runnable now)

- **Video job path**: `text_to_video`, `image_to_video`, `reference_to_video`
  run through the same queue/SSE path as images
  (`modules/api/jobs.py`, `modules/api/server.py:_run_video_job`).
- **Video backend boundary**: `modules/backends/video.py`
  - `StubVideoBackend` — deterministic, dependency-free output: a valid 1 s
    MP4 (H.264, `ftypisom`) plus a silent WAV, so the **audio path** is
    exercised. Selected only with `EC_ENGINE=stub`; never auto-selected.
  - `MiniMaxH3Backend` — the real target. Reports unavailable until an
    H3-capable runtime exists and **fails loudly** with an actionable message
    instead of fabricating a clip.
- **Reference upload for I2V**: `POST /v1/jobs/upload` (multipart `spec` JSON
  + optional `file`); the image path is passed to the runner.
- **Media files**: `/v1/files/{name}` now sets the media type from the suffix
  (`mp4`, `webm`, `wav`, `m4a`, `png`, …), so video/audio download correctly.
- **VideoView**: T2V/I2V mode toggle, prompt, duration/seed/encoder, optional
  start image, live progress/cancel, inline `<video>` playback, generated
  **audio player**, and "Export frame as PNG".
- **Tests**: `tests/test_video_backend.py` (stub validity/determinism, I2V
  reference requirement, H3-unavailable behaviour, backend selection).

### Exit-criteria status

| Criterion | Status |
|---|---|
| T2V and I2V use the same job/asset path as T2I/I2I | ✅ (same queue/SSE) |
| A seeded video job produces a playable mp4 (+audio) | ✅ with `EC_ENGINE=stub`; ⏳ real H3 pending |
| Video/audio streamable in the UI | ✅ |
| Abliterated encoder selectable and recorded | ⏳ registry entries exist (disabled/pending terms); selection UI present |
| No two large model families resident at once | ⏳ belongs to `ModelRuntime` (later milestone) |

## 2. Spike S1 — Does an H3 pipeline load under the pinned stack?

**Question:** does `diffusers` (or a vendor runtime) provide a MiniMax H3
pipeline that loads on the DGX Spark with the pinned environment?

**Current implementation:** `MiniMaxH3Backend.available()` checks for
`diffusers.MiniMaxH3Pipeline`. In this checkout it is absent, so the backend is
unavailable.

**To close:**
1. Confirm the upstream integration path (diffusers pipeline vs. vendor SDK).
2. Install it in an isolated env (as `.venv-qi21` did for Qwen-Image 2.1).
3. Record the exact version/commit in a lock file.
4. Measure 768p and 2K, 5 s and 15 s (memory/time) on the GB10 (S2).

## 3. Spike S5 — H3 text encoder quality (stock vs abliterated)

The H3 text encoder is **Qwen3-VL-32B**; the abliterated variant is
`pottokao/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-GGUF` (GGUF).

Observation to verify: the stock encoder sometimes adds elements that were not
prompted. The abliterated variant may or may not improve adherence.

**Protocol (to run once H3 loads):**

1. Fixed prompt set (e.g. 20 prompts, each naming exactly N objects and no
   others; a few negative-space/absence prompts).
2. Generate with stock and abliterated encoders, same seed.
3. Score, per image: (a) unprompted elements present, (b) requested elements
   missing, (c) overall instruction adherence, (d) refusal/empty output.
4. Record encoder id, quantisation and runtime in provenance (already
   required by the registry/engine design).

**No preference is assumed.** The plan commits to measuring; the result may be
"stock is better for these prompts" or "abliterated reduces refusals at the
cost of added elements".

## 4. Spike S6 — GGUF encoder runtime / embeddings bridge

A GGUF encoder cannot be loaded by the in-process `transformers` path. It
needs a GGUF runner (`llama.cpp`, `vLLM`, or possibly TensorFold). The open
question is whether that runner can supply the pipeline with **embeddings**
(or a compatible interface), not just chat completions.

**To close:** test the candidate runner, measure latency/memory, and confirm
the encoder→pipeline handoff. This is also the concrete hypothesis behind the
TensorFold discovery track (`04-engine-and-hardware.md` §4).

## 5. Not done (explicitly)

- Real H3 inference, because the runtime and weights are not present and the
  licence terms are still `review-required` in `model_access`.
- Audio conditioning from reference audio clips (the job/asset shape supports
  it; the H3 backend does not yet).
- Deterministic video provenance for a vendor-only 2K regenerate stage; such a
  stage must be flagged non-reproducible in provenance when it lands.