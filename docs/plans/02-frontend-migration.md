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
| Streaming | native **EventSource** (SSE) | job events (`01-target-architecture.md` §5) |
| i18n | **vue-i18n** (optional, phase 2) | docs stay English per repo rules; UI strings can be localised |
| Tests | **Vitest** (unit) + **Playwright** (e2e) | see §8 |

New build dependency: **Node.js ≥ 20 + a package manager** must be present to
build the frontend. The built SPA is committed as a static bundle or built in
CI/release; the running Python app does not need Node (see §6).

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
| Video | MiniMax H3 text/image/reference → video | new (`03`) |
| Components | browse/attach refiner, VAE, LoRA stack | new (`03`) |
| Assets | gallery, search, tags, lineage, download/import | new (`05`) |
| Models | registry browser, licence status, download | new (`03`, `model_access`) |
| Jobs | running/finished queue with live events | new |
| Settings | engines, hardware profile, paths, theme | new |

The **generator ⇄ editor loop** is the product focus, so the primary views
share an omnipresent "send current asset to…" action (Generate / Edit /
Compose / Inpaint / Video) and a persistent asset tray.

## 5. Feature parity matrix (Gradio → Vue)

| Current Gradio feature | Vue equivalent | Phase |
|---|---|---|
| Generate tab (prompt, seed, size, encoder, rewriter, progress) | `GenerateView` | M2 |
| Edit tab (upload, prompt, seed, encoder, resolution) | `EditView` | M2 |
| Step progress in Status Log | `ProgressPanel` via SSE `progress` events | M2 |
| System status JSON accordion | `SettingsView` / status badge | M2 |
| Download output file | Asset download + "save as" | M2/M4 |
| Abort button | Per-job Cancel | M2 |
| Text encoder Stock/Heretic switcher | `TextEncoderPicker` (generalised safety variants) | M2/M6 |
| — | assets, components, models, video, jobs | M3–M5 |

Parity is the gate: the Vue UI must reproduce every row above before Gradio is
demoted.

## 6. Build & serve integration

Two modes, both supported:

1. **Production / single process.** `npm run build` emits `frontend/dist/`.
   FastAPI serves it as static files (mount `StaticFiles` at `/`, keep `/v1`,
   `/docs`, `/openapi.json`). One process, one port; `scripts/run.sh` and
   `scripts/run_api.sh` get a `--with-ui` / default distinction.
2. **Development.** Vite dev server on `:5173` proxies `/v1` → `:7861`.
   Hot reload for the UI, no Python restart.

A `frontend:build` step is added to the installer/CI. The Python install must
**not** require Node at runtime; if `frontend/dist` is present it is served,
otherwise the app falls back to the Gradio UI (strangler, §7).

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
   generated from OpenAPI. Implement Generate + Edit to parity against the
   *existing* synchronous endpoints, then switch them to `/v1/jobs`.
3. **New screens (M3–M5).** Components, Assets, Models, Video, Jobs.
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
  send asset to edit. Video flow once M5 lands.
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

- `frontend/dist` served by FastAPI; `scripts/frontend.sh build` reproducible.
- §5 parity matrix fully green before Gradio is demoted.
- API types generated from OpenAPI, drift-checked in tests.
- SSE progress and cancellation work for image and video jobs.
- No Python build dependency on Node; missing `frontend/dist` falls back to
  Gradio.
