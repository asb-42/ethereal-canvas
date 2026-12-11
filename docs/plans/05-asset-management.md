# 05 — Asset Library: Scale, Sort, Find

> **Status (M4): implemented.** `modules/assets` (store, index, lineage, gc,
> CLI), `/v1/assets*` incl. filter/sort/keyset paging, FTS5 prompt search
> (LIKE fallback), 256px WebP thumbnails, export/import zip bundles, retention
> window in `gc`, and the `AssetsView` frontend (search, sort, paging,
> lineage, reproduce, modify, **use-in-edit with lineage**). Generated job
> outputs are ingested automatically. This document remains the normative
> description; deviations are noted inline below.

## 1. What "asset" means here

An asset is any file the platform produces or ingests: generated images,
edited images, videos, audio tracks, masks, and user uploads. Today these are
loose files in `runtime/outputs/` with an optional metadata sidecar
(`modules/img_write/writer.py`) and a Markdown log entry
(`modules/logging/logger.py`). There is no index, no sorting, no search by
generation parameters, no lineage, and — as the collection grows — a flat
directory becomes a performance problem.

G4 is explicitly a **library**, not a workspace:

- no artificial "last N assets" window (Imagination Studio's 400-item library
  is a workspace; older assets are effectively gone);
- no flat directory (InvokeAI is excellent at metadata but stores files
  flat, and a directory with thousands of files makes listing/startup
  painfully slow);
- **findability includes generation parameters**, not just tags: years later
  a user must be able to retrieve *all* parameters for an image and
  **reproduce or modify** the generation (InvokeAI is the reference here).

## 2. Design principles

- **Files are the source of truth; the index is a rebuildable cache.** If the
  SQLite index is deleted, `assets rebuild` reconstructs it from files +
  sidecars.
- **Content-addressed.** The asset id is a hash of the bytes, giving free
  dedupe and tamper-evidence.
- **Sharded on disk.** Blobs are spread across a hash fan-out so no directory
  grows without bound.
- **Provenance is first-class.** Every derived asset records its parents, so a
  full generator ⇄ editor ⇄ video history is reconstructible.
- **Reproducibility stays embedded.** The sidecar keeps the same required
  fields as today (`model_config.yaml: metadata.required_fields`) plus the
  full component/engine/parameter set (`01` §4).
- **No hidden state.** Index and files both live under `runtime/`
  (gitignored), consistent with `paths.py`.

## 3. AssetRecord

```python
@dataclass(frozen=True)
class AssetRecord:
    id: str                  # "sha256:<hex>" content hash
    kind: str                # image | video | audio | mask | upload
    path: str                # relative to the asset root
    bytes: int
    mime: str                # image/png, video/mp4, audio/m4a, ...
    created_at: str          # ISO-8601 UTC
    width: int | None
    height: int | None
    duration_s: float | None # video/audio
    fps: float | None
    sample_rate: int | None  # audio
    channels: int | None     # audio
    parameters: dict         # structured generation parameters (see §4)
    metadata: dict           # free-form extra (tool/version/notes)
    lineage: tuple[str, ...] # parent asset ids (inputs)
    tags: tuple[str, ...]
    pinned: bool             # exempt from GC
    deleted_at: str | None   # soft delete
    source: str              # job:<id> | upload | import
```

The reproducibility set lives in `parameters` and is the same object used by
the UI to reproduce/modify a generation.

## 4. Generation parameters (the findability core)

`parameters` is a typed, structured record — not a blob of prompt text. It is
stored both as JSON and as indexed columns for the common queries:

| Group | Fields |
|---|---|
| Prompt | `prompt`, `negative_prompt`, `prompt_rewriter` (on/off), `rewritten_prompt` |
| Model | `model_id`, `model_family`, `model_version`, `engine`, `engine_version` |
| Text encoder | `text_encoder_id`, `safety_variant` (`stock`/`abliterated`) |
| Components | `loras: [{id, weight, order}]`, `vae_id`, `refiner_id` + its steps/strength |
| Sampling | `seed`, `steps`, `guidance`/`cfg`, `scheduler`, `strength` |
| Geometry | `width`, `height` |
| Video/audio | `duration_s`, `fps`, `frame_count`, `has_audio`, `audio_codec` |
| Inputs | `references: [asset_id, ...]`, `mask_asset_id` |

This is what makes "retrieve parameters and reproduce" possible: the record is
complete enough to rebuild the exact `CompositionSpec` (`01` §4.3).

## 5. On-disk layout (why it scales)

```
runtime/
  assets/
    ab/cd/<sha256>.png          # 2-level fan-out: 256 × 256 = 65,536 buckets
    ab/cd/<sha256>.json         # sidecar = AssetRecord minus index-only fields
    ab/cd/<sha256>.thumb.webp   # cached thumbnail/poster (derived, regenerable)
  index/assets.sqlite3          # derived index
  uploads/                      # staged uploads before hashing
  outputs/                      # legacy import source; drained after migration
```

The point of the fan-out is precisely the InvokeAI problem: a flat directory
degrades as file count per directory grows (listings, stat, startup scans).
With two hex levels, even a million assets average ~15 files per leaf
directory. If a deployment really needs more, a third level is a pure layout
change because ids are content hashes, not sequence numbers.

**Never** enumerate the blob tree to serve a list. The index answers queries;
the filesystem only serves bytes by path.

## 6. Index schema (SQLite, derived)

```sql
assets(
  id TEXT PRIMARY KEY, kind, path, bytes, mime, created_at,
  width, height, duration_s, fps, sample_rate, channels,
  model_id, model_family, model_version, engine, engine_version,
  seed, steps, guidance, scheduler, strength,
  text_encoder_id, safety_variant, vae_id, refiner_id,
  pinned INTEGER, deleted_at, source, parameters_json, metadata_json
)
edges(child_id TEXT, parent_id TEXT, role TEXT)      -- lineage
tags(asset_id TEXT, tag TEXT)
jobs(id TEXT PRIMARY KEY, spec_json, status, created_at, finished_at, error)
assets_fts(prompt, negative_prompt, rewritten_prompt, content=assets)  -- FTS5
-- indexes on created_at, model_id, seed, kind, width/height, duration_s
```

The index is opened read/write by the control plane only, behind
`modules/assets/index.py`. It handles millions of rows and provides
**server-side paging + sorting**, so the UI never loads the whole library.

## 7. Find, sort, reproduce

**Search / filter** (server-side, index-backed):

- full-text over prompt/negative/rewritten prompt (FTS5);
- exact/range on `seed`, `steps`, `guidance`, `model_id`, `text_encoder_id`,
  `safety_variant`, `vae_id`, `refiner_id`, LoRA id;
- kind (`image`/`video`/`audio`), date range, resolution, duration, tags;
- "has audio", "pinned", "source job".

**Sort:** created_at (default desc), model, seed, resolution, duration, file
size, relevance (when searching).

**Reproduce / modify:**

- `GET /v1/assets/{id}/parameters` returns the full structured record.
- `POST /v1/assets/{id}/reproduce` submits a new job with the identical
  `CompositionSpec` and seed (audited as a child asset).
- **Modify** loads the same parameters into the target editor view (Generate/
  Edit/Video), where the user changes one thing (prompt, seed, LoRA weight)
  and runs — the new asset records the modified parameters and its parent.

This is the InvokeAI-grade behaviour the request calls for, but backed by a
sharded store and a real index rather than a flat folder.

## 8. Ingestion & lineage

- **On job completion**, the runtime hands each output to
  `AssetStore.ingest(...)`, which writes the blob + sidecar, records parents
  (input references and intermediate refiner/upscale images), and emits an
  SSE `asset` event.
- **Uploads** for edit/inpaint/compose/video are hashed too, so a user's input
  is a first-class, traceable asset.
- **Video + audio**: an H3 job may emit a video and a separate audio asset;
  the audio's `lineage` points at the video (or they share a job parent).
- **Refiner / upscale passes** produce intermediate assets with `role` edges,
  so "which step made this change" is answerable.
- **Import** scans `runtime/outputs/` (and an arbitrary folder) and upgrades
  files into the store.

## 9. API

Extends `modules/api` (`01` §2):

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/assets` | list/filter/sort with keyset paging (`cursor`, `limit`, `sort`, `q`, filters) |
| `GET` | `/v1/assets/{id}` | record + parameters |
| `GET` | `/v1/assets/{id}/file` | bytes (replaces the narrow `/v1/files/{name}`) |
| `GET` | `/v1/assets/{id}/thumb` | cached thumbnail/poster |
| `GET` | `/v1/assets/{id}/lineage` | ancestor/descendant graph |
| `GET` | `/v1/assets/{id}/parameters` | structured reproducibility record |
| `POST` | `/v1/assets/{id}/reproduce` | enqueue identical generation |
| `PATCH` | `/v1/assets/{id}` | tags, pin, (future) description |
| `DELETE` | `/v1/assets/{id}` | soft-delete (hard delete behind a flag) |
| `POST` | `/v1/assets` | upload/import |
| `GET` | `/v1/assets/export`, `POST /import` | bundle (manifest + blobs) |

`GET /v1/files/{name}` from `docs/api.md` is kept as a compatibility alias
that resolves a filename to the newest matching asset.

**Scaling:** list uses cursor/keyset pagination (`created_at, id`), never
`OFFSET` over the whole set; thumbnails are cached; the UI uses virtual
scrolling.

## 10. UI (Assets view + tray)

- **DataTable / virtual gallery** with server-side paging and sorting (no
  400-item cap). Columns: thumbnail, kind, model, seed, resolution/duration,
  tags, date.
- **Parameter search panel**: prompt text, seed, model, encoder/safety
  variant, LoRA/VAE/refiner, date, range sliders — all hit the index.
- **Detail panel**: full parameter record, tags editor, download, and
  **Reproduce** / **Modify in …** actions.
- **Lineage view**: `LineageTree` (ancestors ← this → descendants), making the
  generator ⇄ editor ⇄ video loop visible.
- **Persistent asset tray**: recent assets always reachable, drag-and-drop
  into reference slots.
- **Audio/video**: inline `<video>`/`<audio>` playback, waveform (optional),
  "export frame" → new image asset, "use audio as reference" where supported.
- **Pinning** and **soft delete** surfaced, with GC status.

## 11. Retention, GC & quotas

- Retention policy from `model_config.yaml: metadata.retention` is enforced;
  a `GC` task (manual or OS-scheduled, not an in-app daemon) removes expired
  blobs **unless pinned** or referenced by non-expired lineage.
- **Disk guard**: before a job, check free space against estimated output size
  (especially video/audio).
- **Dedupe**: identical bytes collapse to one blob; the index counts
  references.

## 12. Migration of existing outputs

1. Ship `modules/assets` + `assets rebuild` behind a flag, no change to output
   writing yet.
2. Run `rebuild` on `runtime/outputs/` in a test environment; verify every
   existing PNG + sidecar is indexed with correct parameters.
3. Flip the runtime to write through the AssetStore; keep a legacy
   pass-through for one release.
4. `/v1/files/{name}` alias keeps `docs/api.md` and the agent skill working.

## 13. Security

- Path handling never trusts a filename: ids are hashes, files resolve from
  the index, and traversal is impossible by construction (addresses the
  `filename` guard in `modules/api/server.py:files`).
- Uploads are size-capped (`config` `files.max_file_size_mb`) and typed by
  magic bytes, not extension.
- Deletes are soft by default; hard delete requires an explicit flag.

## 14. Acceptance criteria

- `assets rebuild` reconstructs the index from files + sidecars alone.
- The library lists/sorts/pages a collection far beyond 400 assets without a
  flat-directory penalty; blob dirs stay bounded.
- Search by prompt, seed, model, encoder/safety variant, LoRA/VAE/refiner and
  date range returns correct results, server-side.
- `reproduce` on an old asset re-runs the exact `CompositionSpec`; `modify`
  loads its parameters into an editor.
- Generate → edit → video → audio produces a lineage graph, queryable via
  `/v1/assets/{id}/lineage`.
- Identical outputs dedupe to one blob; video/audio assets play inline.
- Old `/v1/files/{name}` and `/v1/generate` flows keep working unchanged.