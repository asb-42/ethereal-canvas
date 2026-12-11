# 07 — Delivery Roadmap

This is the execution plan for `01`–`06`. Every milestone is a set of small,
atomic commits (per `docs/OPENCODE_RULES.md`), each leaving the application
runnable. The current Gradio UI and `BackendAdapter` keep working until M6.

## 1. Workstreams

| WS | Name | Owner surface | Primary documents |
|----|------|---------------|-------------------|
| W1 | Control plane (jobs, SSE, API) | `modules/api` | `01`, `02` |
| W2 | Registry & composition | `modules/registry`, `modules/composition` | `01`, `03` |
| W3 | Engines & hardware | `modules/engine` | `04` |
| W4 | Frontend | `frontend/` | `02` |
| W5 | Asset store | `modules/assets` | `05` |
| W6 | Models & video | descriptors + engine loaders | `03` |
| W7 | Abliterated support | registry + encoder loader + picker | `06` |

## 2. Milestones

### M0 — Foundations (no user-visible change)

- `modules/registry` schema + `builtin.yaml` describing Qwen-Image 2.1,
  2512/2511, the PE rewriters and the Heretic encoder.
- `modules/engine/protocol.py` + `hardware.py`; `EngineManager` with only
  `DiffusersEngine` (delegating to the existing `BackendAdapter`).
- `modules/composition/spec.py` + validation.
- Tests: registry validation, engine selection, composition rejection cases.
- **Exit:** the existing app runs unchanged through the new abstractions;
  `/v1/models` now served from the registry.

### M1 — Control plane

- `JobManager` (single-flight), `EventBus` (SSE), `POST /v1/jobs`,
  `GET /v1/jobs`, `GET /v1/jobs/{id}/events`, cancel.
- Synchronous `/v1/generate` and `/v1/edit` reimplemented as sugar over jobs;
  behaviour and response shape unchanged (`docs/api.md`).
- OpenAPI schemas stabilised; CORS for the dev frontend.
- **Exit:** the existing Gradio UI (or a curl script) drives generation and
  editing entirely through the job API; SSE streams step progress.

### M2 — Frontend parity

- `frontend/` scaffold (Vue 3 + TS + PrimeVue + Vite), API client generated
  from OpenAPI, Pinia stores, `useJobStream`.
- `GenerateView` + `EditView` to full parity (prompt, seed, size, encoder,
  rewriter, progress, cancel, download; `02` §5).
- FastAPI serves `frontend/dist`; Gradio remains the fallback.
- Playwright golden flows against `EC_ENGINE=stub`.
- **Exit:** the parity matrix is green; a human can do everything the Gradio
  UI does in the new UI.

### M3 — Components & models UI

- `ComponentsView` + `ComponentStackEditor` (LoRA/VAE/refiner),
  `ModelsView` (registry browser + licence status + download), `JobsView`.
- `03` §4 composition end-to-end on Qwen-Image 2.1 (≥2 LoRAs + alt VAE +
  refiner), with provenance.
- **Exit:** a composed job reproduces from its provenance; incompatible
  compositions fail before loading.

### M4 — Asset store

- `modules/assets` (store, index, lineage, gc) + `assets rebuild`.
- Migrate `runtime/outputs/`; runtime writes through the store; `/v1/assets*`
  endpoints; `/v1/files/{name}` alias.
- `AssetsView` + persistent asset tray + `LineageTree`; send-to-* actions.
- **Exit:** `05` §12 acceptance criteria met; generator ⇄ editor loop is
  visible as lineage.

### M5 — Video & TensorFold

- MiniMax H3/H3-Image spikes (S1–S4 in `03` §6); implement the loaders the
  spikes validate.
- `VideoView` (image/video/audio reference slots, duration/resolution, inline
  playback, frame export); video assets + audio metadata.
- `TensorFoldEngine` wired for prompt rewrite + asset captioning with
  in-process fallback; hardware profile endpoint.
- **Exit:** a seeded video job produces a playable mp4 asset; TensorFold-down
  degrades only LLM roles; hardware profile is accurate.

### M6 — Retire Gradio, polish

- Demote `modules/ui_gradio` behind `EC_UI=gradio`; then remove.
- Deprecate `runner_simple.py`; fold `BackendAdapter` into `ModelRuntime`.
- Docs refresh (`user_guide.md`, `architecture.md`, `api.md`, new frontend
  guide); pin frontend deps; release notes + rollback instructions.
- **Exit:** `modules/ui_gradio` removed; app runs Vue + API only.

## 3. Dependency graph

```
M0 ──► M1 ──► M2 ──► M3 ──► M5
        │      │      │
        └──► M4 (asset store) ──┘
                            M6 (after M2–M5)
W7 (abliterated) threads through W2/W3/W4 continuously (M0→M6)
```

M4 can proceed in parallel with M2/M3 once M1 is stable. M5 depends on
M3 (components) and M4 (video assets).

## 4. Testing strategy

| Level | Scope | Notes |
|---|---|---|
| Unit | registry, composition validation, engine selection, asset index | pure Python, no torch where possible |
| Backend integration | `tests/test_qi21_backend.py` extended; component stack; job lifecycle | requires the `.venv-qi21` stack |
| Determinism / golden | same seed ⇒ same hash for (base), (base+LoRA), (base+VAE), (refiner) | the core invariant; `tests/test_reproducibility.py` |
| API contract | OpenAPI ↔ `types.gen.ts`; SSE event schema | drift fails CI |
| Frontend unit/component | Vitest + MSW | stores, composables, tricky views |
| E2E | Playwright against `EC_ENGINE=stub` | generate, edit, compose, asset lineage, video |
| Memory/perf | peak RSS/VRAM per composition | extends the measured tables in `user_guide.md` |

Hardware-dependent tests are skipped (not failed) on machines without the
GB10 stack, matching the current `tests/` style.

## 5. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| TensorFold cannot run the diffusion path (it is an LLM engine) | blocks "all-inference-on-TensorFold" | Scope it as LLM roles + hardware binding (D6); keep `DiffusersEngine`; schedule the R&D spike; engine interface stays swappable |
| MiniMax H3 has no `diffusers` pipeline / vendor-only 2K stage | video feature slips | Spike S1 first; keep video behind a flag so image work is not blocked; document API-only stages |
| 33B H3 + Qwen 2.1 cannot co-reside | OOM on the GB10 | ModelRuntime unload/reload between families; pre-run memory plan; measure in S2 |
| Determinism breaks as components are added | loses a core guarantee | Golden-hash tests per component; provenance records order/weights; fuse toggles marked non-bit-exact |
| Gradio removal regresses a workflow | user pain | Strangler migration; parity gate; Gradio kept until M6 |
| Node build dependency surprises operators | install friction | Python runtime never needs Node; committed `frontend/dist` fallback to Gradio |
| Asset store becomes a second source of truth | audit drift | Files + sidecars are authoritative; index rebuildable; `assets rebuild` tested |
| Licence gate bypassed by a new component path | legal risk | Registry `license_key` required; `model_access.require` in the loading path; test |
| Abliterated support quietly dropped in the rewrite | loses a requested feature | W7 threads through every milestone; `06` §8 acceptance tests |

## 6. Effort estimate (rough, single experienced dev)

Estimates are ordinal (ideal-person-days), not commitments:

| Milestone | Estimate |
|---|---|
| M0 Foundations | 5–7 |
| M1 Control plane | 4–6 |
| M2 Frontend parity | 10–15 |
| M3 Components & models UI | 8–12 |
| M4 Asset store | 7–10 |
| M5 Video & TensorFold | 15–25 (spike-dependent) |
| M6 Retire Gradio + polish | 5–8 |
| Docs/testing throughout | ~20% overhead |

The M5 range is the widest because it hinges on the MiniMax/TensorFold spikes.

## 7. Definition of done (per milestone)

- New code has tests (unit + relevant integration/golden).
- `docs/` updated in the same change; a developer guide note for new modules.
- No regression to: determinism, licence gating, abliterated switching,
  single resident pipeline.
- Commits are small, English, and atomic (`OPENCODE_RULES.md`).
- The app starts and serves whichever UI is currently default.

## 8. Open questions needing a product decision

- **Q1 (D6):** TensorFold scope — LLM roles + hardware binding (this plan) or
  attempt the full pipeline (needs an R&D track)?
- **Q2:** Is video in the first user-facing release, or a follow-up after
  image parity? (Plan: follow-up, M5.)
- **Q3:** Which abliterated base/image models beyond the Heretic text encoder
  are wanted (`06` §4)?
- **Q4:** Concurrency — stay strictly single-flight, or allow a queued
  multi-job list with one running at a time (the plan assumes the latter is
  fine because it is still one resident pipeline)?
- **Q5:** Should the built `frontend/dist` be committed to the repo, or built
  in the installer/CI (no generated binaries committed per
  `OPENCODE_RULES.md` leans toward build-in-installer, but that needs Node on
  the operator machine)?
