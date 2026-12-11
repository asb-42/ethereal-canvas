# 02 — Frontend Migration: Gradio → Vue 3 + TypeScript + PrimeVue

## 1. Why leave Gradio

Gradio got this project to a working v2/v2.1 quickly, and `design_rationale.md`
§3.1 chose it deliberately. It now costs more than it saves:

- **One file, one layout.** `modules/ui_gradio/ui.py` builds the whole app
  inside one `gr.Blocks` context with inline handlers and `gr.update()`
  bookkeeping. Every new screen (assets, component stack, video) makes it
  worse.
- **No real component model.** No reusable canvas, no timeline, no tag editor,
  no drag-and-drop between tabs (a core request: generator ⇄ editor loops).
- **Awkward streaming.** Progress is faked with a `threading.Thread` + poll
  loop (`handle_generate` in `ui.py`). There is no clean event stream.
- **State is global.** `self.is_processing`, `self.t2i_log_component`, and
  module-level `backend_adapter` in `runner_simple.py` make multi-view state
  fragile.
- **Theming/UX ceiling.** PrimeVue gives a maintained, accessible component
  set that Gradio cannot match for an app of this size.

The backend already speaks HTTP (`modules/api/server.py`), which is the seam
that makes a clean frontend split possible.

## 2. Target stack

| Concern | Choice | Notes |
|---|---|---|
| Framework | **Vue 3** (Composition API, `<script setup>`) | matches request |
| Language | **TypeScript** (strict) | generated types from OpenAPI |
| UI kit | **PrimeVue** (+ PrimeFlex/PrimeIcons) | DataTable, Dialog, FileUpload, Slider, Timeline, Galleria |
| Build | **Vite** | dev server + proxy to FastAPI |
| State | **Pinia** | stores: jobs, models, components, assets, settings |
| Routing | **Vue Router** | one route per screen |
| Data layer | **TanStack Query (vue-query)** or a thin composable | cache/invalidate around the REST API |
| API client | **openapi-typescript** + a small `fetch` wrapper | types generated from `/openapi.json` |
| Model forms | **DynamicParameterForm** rendered from registry `parameters_schema` | no new UI per model; capability-driven |
| Streaming | native **EventSource** (SSE) | queued-job events (`01-target-architecture.md` §5) |
| i18n | **vue-i18n** (optional, phase 2) | docs stay English per repo rules; UI strings can be localised |
| Tests | **Vitest** (unit) + **Playwright** (e2e) | see §8 |

**PrimeVue version note (M2).** PrimeVue **5** ships under the commercial
PrimeUI license (Community License only for small/non-commercial users, with a
required license key), which is incompatible with this AGPL project's
assumptions. The frontend therefore pins **PrimeVue 4.x + `@primeuix/themes`
1.x, both MIT**. Revisit only if a license for v5 is deliberately acquired.

New build dependency: **Node.js ≥ 20 + a package manager** must be present to
*rebuild* the frontend. The built SPA (`frontend/dist`) **is committed** (D10),
so the running Python app never needs Node (see §6). This is an explicit,
documented exception to the "no generated binaries" rule: web build output is
not a model binary and is required for a Node-free runtime (D11).

## 3. Project layout

```
frontend/
  package.json
  vite.config.ts            # dev proxy: /v1, /docs, /openapi.json → :7861
  tsconfig.json
  index.html
  src/
    main.ts
    App.vue
    router/index.ts
    api/
      client.ts             # fetch wrapper + auth token handling
      types.gen.ts          # openapi-typescript output (generated)
      jobs.ts  models.ts  assets.ts  components.ts  engines.ts
    stores/
      jobs.ts  models.ts  components.ts  assets.ts  settings.ts
    composables/
      useJobStream.ts       # EventSource lifecycle
      useAssetUpload.ts
    components/             # shared widgets
      PromptEditor.vue
      SeedField.vue
      ResolutionPicker.vue
      ComponentStackEditor.vue
      TextEncoderPicker.vue     # stock / heretic / abliterated variants
      AssetThumb.vue
      LineageTree.vue
      ProgressPanel.vue
      ModelPicker.vue
      VideoPlayer.vue
      MaskCanvas.vue
    views/
      GenerateView.vue
      EditView.vue
      ComposeView.vue
      InpaintView.vue
      VideoView.vue
      ComponentsView.vue
      AssetsView.vue
      ModelsView.vue
      JobsView.vue
      SettingsView.vue
    theme/                  # PrimeVue preset + dark mode token
```

## 4. Screens

| View | Purpose | New vs. current |
|---|---|---|
| Generate | text → image, model + size + seed + prompt rewriter | parity + model picker |
| Edit | image(s) → image, multi-reference | parity + send-to-(generate/compose) |
| Compose | multi-reference composition (up to model limit) | new UI over existing `edit_images` |
| Inpaint | mask canvas → inpaint | exposes the existing inpaint route |
| Video | T2V / I2V (+ reference-to-video) with audio | first-class, equal to image (`03`) |
| Components | browse/attach refiner, VAE, LoRA stack | new (`03`) |
| Assets | gallery, search, tags, lineage, download/import | new (`05`) |
| Models | registry browser, licence status, download | new (`03`, `model_access`) |
| Jobs | running/finished queue with live events | new |
| Settings | engines, hardware profile, paths, theme | new |

### 4.1 Schema-driven model forms (no new UI per model)

The requirement is extensibility **without building a new UI for every
model**. The frontend therefore never hard-codes model-specific controls.
`GenerateView`, `VideoView`, etc. host a shared `DynamicParameterForm.vue`
that renders fields from the selected model's `parameters_schema`
(`01-target-architecture.md` §4.1):

```
parameters_schema:
  - key: num_steps      type: int     min: 1    max: 100  default: 40
  - key: guidance       type: float   min: 0    max: 20   default: 1.0
  - key: width          type: int     enum: [512, 768, 1024, 2048]
  - key: duration_s     type: float   min: 4    max: 15   default: 5   # video only
  - key: reference_images type: asset_list max: 9                  # H3
```

The capability set (`tasks`/`modalities`) decides which panels appear; the
schema decides the fields inside them. Adding a model = adding a descriptor.
New *interaction primitives* (e.g. a mask canvas) are shared widgets, not
per-model code.

The **generator ⇄ editor loop** is the product focus, so the primary views
share an omnipresent "send current asset to…" action (Generate / Edit /
Compose / Inpaint / Video) and a persistent asset tray.

## 5. Capability matrix (old Gradio + new first-class media)

| Capability | Vue view | Milestone |
|---|---|---|
| T2I (prompt, seed, size, encoder, rewriter, progress) | `GenerateView` | M2 |
| I2I (upload, prompt, seed, encoder, resolution) | `EditView` | M2 |
| Step progress in Status Log | `ProgressPanel` via SSE `progress` | M2 |
| System status JSON accordion | `SettingsView` / status badge | M2 |
| Download output file | Asset download + "save as" | M2 |
| Abort button | Per-job Cancel | M2 |
| Text encoder Stock/Heretic switcher | `TextEncoderPicker` (safety variants) | M2 |
| **T2V / I2V (+ audio)** | `VideoView` | **M3 — equal priority, not a follow-up** |
| Queued job list / cancel / retry | `JobsView` + queue controls | M2/M3 |
| Assets: scale, sort, parameter search, reproduce/modify | `AssetsView` + tray | M4 |
| Components (refiner/VAE/LoRA), registry browser | `ComponentsView`, `ModelsView` | M5 |

Parity is the gate: before Gradio is demoted, the Vue UI must reproduce every
*existing* Gradio row. T2V/I2V are equal-priority new capabilities (they have
no Gradio predecessor) and are built alongside, not after, the image views.

## 6. Build & serve integration

Two modes, both supported:

1. **Production / single process.** `npm run build` emits `frontend/dist/`.
   FastAPI serves it as static files (mount `StaticFiles` at `/`, keep `/v1`,
   `/docs`, `/openapi.json`). One process, one port; `scripts/run.sh` and
   `scripts/run_api.sh` get a `--with-ui` / default distinction.
2. **Development.** Vite dev server on `:5173` proxies `/v1` → `:7861`.
   Hot reload for the UI, no Python restart.

`frontend/dist` is committed (D10) and served directly by FastAPI. A
`frontend:build` step regenerates it and the result is committed alongside the
source change, so a checkout always has a working UI without Node. The Python
install must **not** require Node at runtime; if `frontend/dist` is missing it
falls back to the Gradio UI (strangler, §7).

Because the bundle is committed, the build must be **reproducible**: pinned
`package-lock.json`, fixed Node major in `.nvmrc`, and a CI check that
`npm ci && npm run build` leaves `frontend/dist` unchanged (no drift).

New scripts (proposed):

```
scripts/run.sh                 # unchanged default; serves built SPA if present, else Gradio
scripts/run_api.sh             # API only (no UI)
scripts/frontend.sh            # npm install + dev / build
scripts/build_release.sh       # build SPA + package
```

## 7. Migration strategy (strangler, no big-bang)

1. **API hardening first (M1).** The Vue app needs the full surface. Add
   `/v1/jobs`, `/v1/models`, `/v1/components`, `/v1/assets`, `/v1/engines`,
   OpenAPI schemas, CORS, and SSE. Nothing in the UI changes yet.
2. **Skeleton SPA (M2).** Vite scaffold, PrimeVue theme, router, API client
   generated from OpenAPI, `JobsView` + queue. Implement Generate + Edit to
   parity on `DynamicParameterForm`, then run them through `/v1/jobs`.
3. **First-class screens (M3–M5).** Video + audio (M3, equal priority),
   Assets at scale (M4), Components/Models (M5).
4. **Demote Gradio (M6).** Keep `modules/ui_gradio` behind
   `EC_UI=gradio` for one release, then remove (`07-delivery-roadmap.md`).

At no point are both UIs required to run: the SPA is served when built; Gradio
is the fallback. Both use the same API/runtime, so behaviour cannot diverge.

## 8. Testing

- **Unit (Vitest):** stores, composables (`useJobStream`), pure view logic.
- **Component:** mount views with mocked API (MSW) — especially the component
  stack editor and mask canvas.
- **E2E (Playwright):** golden flows against a stub engine
  (`EC_ENGINE=stub`): generate, edit, attach a LoRA, create + tag an asset,
  send asset to edit. T2V/I2V flow in M3, asset search/reproduce in M4.
- **Contract:** a test fails if the OpenAPI schema and `types.gen.ts` drift
  (regenerate + `git diff --exit-code` in CI).
- **Parity checklist:** the §5 table is the acceptance artifact.

## 9. Accessibility & UX requirements

- Keyboard-navigable everywhere; PrimeVue components chosen for ARIA support.
- Dark theme default (an image tool), light theme available.
- Long-running jobs never block the UI; the asset tray + jobs view are always
  reachable.
- Every destructive action (delete asset, remove component) confirms.
- Abliterated/uncensored selections are visually labelled, never silent
  (`06-abliterated-support.md`).

## 10. Acceptance criteria

- `frontend/dist` is committed, served by FastAPI, and reproducible
  (`npm ci && npm run build` produces no diff).
- §5 parity rows for existing Gradio features are fully green before Gradio is
  demoted; T2V/I2V ship as equal-priority capabilities.
- A new model added to the registry appears in the UI with a generated
  parameter form — **without a new Vue view**.
- API types generated from OpenAPI, drift-checked in tests.
- SSE queue/progress/cancellation work for image, video and audio jobs.
- No Python build dependency on Node; missing `frontend/dist` falls back to
  Gradio.
