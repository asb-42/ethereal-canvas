# 07 — Delivery Roadmap

This is the execution plan for `01`–`06`. Every milestone is a set of small,
atomic commits (per `docs/OPENCODE_RULES.md`), each leaving the application
runnable. The current Gradio UI and `BackendAdapter` keep working until M6.

## Implementation status (living)

| Milestone | Status |
|---|---|
| M0 Foundations | ✅ registry, engine protocol/hardware, composition, tests |
| M1 Control plane | ✅ queued jobs, SSE, cancel/retry, sugar endpoints |
| M2 Frontend (image) | ✅ Vue SPA, schema forms, Generate/Edit/Jobs/Models/Video, `dist` committed, FastAPI serves it, Playwright E2E, OpenAPI schema drift check, CI workflow |
| M3 Video first-class | 🟡 scaffolded: T2V/I2V job path, VideoView, audio, frame export, stub clip; real H3 blocked on S1/S6 (`m3-video-spikes.md`) |
| M4 Asset library | ✅ content-addressed sharded store, SQLite index, FTS5 prompt search (LIKE fallback), thumbnails, search/sort/keyset paging, lineage, reproduce/modify, use-in-edit, export/import zip, retention GC, `AssetsView`, CLI |
| M5 Components & extensibility | ✅ `ComponentStackEditor` + `ComponentsView`; components validated and recorded in provenance; `apply_components` (LoRA/VAE) with tests; second family proven via a descriptor (`requires_env`-gated demo) |
| M6 Retire Gradio / consolidate | ✅ Gradio removed; the launcher serves the Vue UI + API on one port; docs consolidated (`architecture.md`, `user_guide.md`, `developer_guide.md`, `docs/README.md`). **TensorFold discovery deferred** (R&D — see `04-engine-and-hardware.md`). |

## 1. Workstreams

| WS | Name | Owner surface | Primary documents |
|----|------|---------------|-------------------|
| W1 | Control plane (queued jobs, SSE, API) | `modules/api` | `01`, `02` |
| W2 | Registry & composition | `modules/registry`, `modules/composition` | `01`, `03` |
| W3 | Engines & hardware | `modules/engine` | `04` |
| W4 | Frontend | `frontend/` | `02` |
| W5 | Asset library | `modules/assets` | `05` |
| W6 | Models, video & audio | descriptors + engine loaders | `03` |
| W7 | Abliterated support | registry + encoder loaders + picker | `06` |

## 2. Milestones

### M0 — Foundations (no user-visible change)

- `modules/registry` schema + `builtin.yaml` (Qwen-Image 2.1, 2512/2511, PE
  rewriters, Heretic encoder, MiniMax H3/H3-Image, H3 Qwen3-VL-32B stock +
  abliterated GGUF) with `parameters_schema` for generic UI.
- `modules/engine/protocol.py`, `hardware.py` (unified-memory-first;
  DGX Spark/GB10 primary, Mac Studio/Metal as a device kind), `EngineManager`
  with `DiffusersEngine` (delegating to the existing `BackendAdapter`) + a
  `stub` engine.
- `modules/composition/spec.py` + validation.
- `model_access` entries for the new checkpoints (H3, H3-Image, Qwen3-VL-32B
  stock/abliterated) — unresolved keys are review-required, not permitted.
- Tests: registry validation, engine selection, composition rejection, licence
  gate for new keys.
- **Exit:** the existing app runs unchanged through the new abstractions;
  `/v1/models` is served from the registry.

### M1 — Control plane (queued job list)

- `JobManager` owning a **queue**: many submitted, one running; FIFO with
  optional priority; pause/resume/cancel; retry.
- `EventBus` + SSE: `POST /v1/jobs`, `GET /v1/jobs`,
  `GET /v1/jobs/{id}/events`, `POST /v1/jobs/{id}/cancel|retry`.
- Synchronous `/v1/generate`, `/v1/edit` reimplemented as submit-and-await
  sugar; response shape unchanged (`docs/api.md`).
- OpenAPI stabilised; CORS for the dev frontend.
- **Exit:** generate/edit driven entirely through the job queue; SSE streams
  step progress; a queued list survives while one job runs.

### M2 — Frontend parity (image) + generic forms

- `frontend/` scaffold (Vue 3 + TS + PrimeVue + Vite), OpenAPI client,
  Pinia stores, `useJobStream`, `JobsView` with queue controls.
- `GenerateView` + `EditView` to full parity, built on
  `DynamicParameterForm` (schema-driven) — no per-model controls.
- `frontend/dist` built and **committed** (D10); FastAPI serves it; Gradio is
  the fallback.
- Playwright golden flows against `EC_ENGINE=stub`; bundle-reproducibility
  check in CI.
- **Exit:** every existing Gradio row in `02` §5 is green in the new UI.

### M3 — Video first-class (T2V + I2V), equal priority

- H3/H3-Image loader per spike S1; H3 text encoder Qwen3-VL-32B (stock and
  abliterated GGUF per S6) as selectable components.
- `VideoView`: T2V/I2V/reference-to-video, duration/resolution, audio,
  inline playback, frame export → image asset; **same priority and layout
  weight as Generate/Edit**.
- Video + audio assets, metadata (fps, duration, codec, sample rate), SSE
  progress/ETA, cancellation.
- S5 quality evaluation (stock vs abliterated encoder, unprompted elements)
  written up.
- **Exit:** a seeded T2V and I2V job each produce a playable mp4 (+ audio)
  asset; the abliterated encoder is selectable and recorded; video is not
  hidden behind a "beta" afterthought.

### M4 — Asset library at scale

- `modules/assets` (sharded store, index, lineage, gc) + `assets rebuild`.
- Migrate `runtime/outputs/`; runtime writes through the library;
  `/v1/assets*` (filter/sort/keyset paging/parameters/reproduce); `/v1/files`
  alias.
- `AssetsView`: virtualized table/gallery, parameter search panel, sorting,
  **Reproduce** / **Modify in …**, lineage tree, persistent tray, audio/video
  playback.
- **Exit:** `05` §14 acceptance criteria met; a collection well beyond 400
  assets lists/sorts/searches without a flat-dir penalty; old generations
  reproduce from stored parameters.

### M5 — Components & model extensibility

- `ComponentStackEditor` (LoRA/VAE/refiner) end-to-end on Qwen-Image 2.1
  (≥2 LoRAs + alt VAE + refiner) with full provenance.
- `ModelsView` (registry browser, licence status, download) and
  `ComponentsView`.
- Add a second non-H3 model family using **descriptor only** to prove the
  "no new UI" contract.
- **Exit:** a composed job reproduces from provenance; a new model appears in
  the UI with a generated form and zero new Vue views.

### M6 — TensorFold discovery, polish, retire Gradio

- Time-boxed TensorFold discovery (`04` §4): written verdict
  (adopt/defer/drop) on the GGUF text-encoder, prompt-rewriter, captioning and
  hardware roles.
- Demote `modules/ui_gradio` behind `EC_UI=gradio`, then remove; fold
  `BackendAdapter` into `ModelRuntime`.
- Docs refresh (`user_guide.md`, `architecture.md`, `api.md`, frontend guide);
  pin frontend deps; release notes + rollback.
- **Exit:** `modules/ui_gradio` removed (or opt-in for one release); the
  TensorFold verdict is recorded.

## 3. Dependency graph

```
M0 ──► M1 ──► M2 ──► M3 (video, equal priority)
        │      │      │
        │      └──► M4 (asset library) ──► M5 (components)
        │                          │
        └──────────────────────────┴──► M6 (TensorFold discovery + retire Gradio)
W7 (abliterated) threads through M0→M6 continuously
```

- M3 depends on M1 (jobs/SSE) and M2 (UI shell), and on spikes S1/S6.
- M4 can start in parallel with M3 once M1 is stable, and should not block
  video: M3 uses the basic ingest path, M4 adds scale/search/reproduce.
- M5 follows M4 because component provenance is shown in the asset detail.
- M6 is last; its TensorFold portion is deliberately decoupled from the
  critical path.

## 4. Testing strategy

| Level | Scope | Notes |
|---|---|---|
| Unit | registry, composition validation, engine selection, asset index, queue | pure Python where possible |
| Backend integration | `tests/test_qi21_backend.py` extended; components; video; job queue | requires `.venv-qi21` |
| Determinism / golden | same seed ⇒ same hash for (base), (base+LoRA), (base+VAE), (refiner), (T2V/I2V) | `tests/test_reproducibility.py`; video flagged if vendor stage is non-deterministic |
| API contract | OpenAPI ↔ `types.gen.ts`; SSE event schema; bundle drift | drift fails CI |
| Frontend unit/component | Vitest + MSW | stores, `useJobStream`, `DynamicParameterForm`, stack editor |
| E2E | Playwright against `EC_ENGINE=stub` | T2I, I2I, T2V, I2V, asset lineage, reproduce/modify |
| Asset scale | tens of thousands of synthetic records; verify paging/sort/search and bounded dirs | no UI freeze, no flat-dir scan |
| Memory/perf | peak unified-memory use per composition & video length | extends `user_guide.md` tables |
| Hardware matrix | DGX Spark/GB10 (required); Mac Studio/MPS (best-effort) | skip, not fail, on unavailable hardware |

Hardware-dependent tests are skipped (not failed) on machines without the
GB10 stack, matching the current `tests/` style. The app targets large
unified-memory boxes; 8 GB-VRAM GPUs are not a validation target, and
multi-Spark clustering is not tested because it is out of scope.

## 5. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| TensorFold is LLM-only; unclear benefit | wasted effort | Time-boxed M6 discovery; engine seam in M0 delivered regardless; explicit adopt/defer/drop verdict |
| H3 has no `diffusers` pipeline / vendor-only 2K stage | video slips | Spike S1 first; video behind a capability flag so image work is never blocked; document API-only stages |
| 33B H3 + Qwen 2.1 cannot co-reside | OOM on GB10 | ModelRuntime unload/reload between families; pre-run memory plan; measure in S2 |
| Abliterated GGUF encoder needs a runtime/embeddings bridge | H3 encoder variant delayed | S6 spike; stock encoder remains the default; fail loudly if runtime absent |
| Asset library becomes a second source of truth | audit drift | Files + sidecars authoritative; index rebuildable; `assets rebuild` tested |
| Flat-dir / large-collection slowdown returns | sluggish UI/startup | Sharded hash layout + server-side paging by design; scale test in M4 |
| Determinism breaks as components/video are added | loses a core guarantee | Golden-hash tests; provenance records order/weights/engine; fuse toggles marked non-bit-exact |
| Gradio removal regresses a workflow | user pain | Strangler migration; parity gate; Gradio kept until M6 |
| `frontend/dist` commit drifts from source | stale UI | CI rebuild-and-diff check; pinned lockfile/Node; documented exception (D11) |
| Licence gate bypassed by a new component path | legal risk | Registry `license_key` required; `model_access.require` in load path; tests |
| Apple Silicon/MPS parity drifts behind CUDA | perspective Mac Studio target breaks | device-agnostic engine/hardware layer in M0; MPS smoke test; no CUDA-only assumptions |
| Scope creep toward multi-Spark clustering | complexity explodes | explicitly out of scope; single-node `HardwareProfile`; revisit in a later stage |

## 6. Effort estimate (rough, single experienced dev)

Ordinal ideal-person-days, not commitments:

| Milestone | Estimate |
|---|---|
| M0 Foundations | 6–8 |
| M1 Control plane (queued jobs) | 5–7 |
| M2 Frontend parity + generic forms + dist | 10–15 |
| M3 Video first-class (T2V/I2V, audio, H3 encoder) | 15–25 (spike-dependent) |
| M4 Asset library at scale | 10–14 |
| M5 Components & extensibility | 8–12 |
| M6 TensorFold discovery + retire Gradio + polish | 6–10 |
| Docs/testing throughout | ~20% overhead |

M3 is the widest because it hinges on S1/S6; the TensorFold portion of M6 is
intentionally small and separable.

## 7. Definition of done (per milestone)

- New code has tests (unit + relevant integration/golden).
- `docs/` updated in the same change; a developer note for new modules.
- No regression to: determinism, licence gating, abliterated switching,
  single resident pipeline.
- Commits are small, English, and atomic (`OPENCODE_RULES.md`).
- The app starts and serves whichever UI is currently default.

## 8. Decisions and remaining questions

Resolved in this revision:

- **Video** is equal-priority with images (D9, M3).
- **Concurrency** is a queued job list, one running (D4, M1).
- **`frontend/dist`** is committed (D10/D11).
- **First abliterated target beyond Qwen-Image**: H3 Qwen3-VL-32B, incl. the
  abliterated GGUF (`06` §3.3).
- **TensorFold** is a low-priority discovery track; engine abstraction early
  (D6, M0/M6).
- **Hardware target**: DGX Spark (GB10, ~128 GB unified) primary, Mac Studio
  (~256–512 GB unified) perspective; small-VRAM GPUs not a target; multi-Spark
  clustering explicitly out of scope for this stage.

Still open:

- **Q4** TensorFold verdict after discovery (expected M6).
- **Q5** Which additional model family beyond Qwen-Image and MiniMax H3 proves
  the extensibility contract in M5 (registry makes it cheap, but the pilot
  should be chosen).
- **Q6** Asset retention defaults for video/audio (storage-heavy) vs. images.
- **Q7** When Mac Studio/MPS becomes a release-gating target rather than
  best-effort (no date assumed in this plan).