# 05 — Asset Management

## 1. What "asset" means here

An asset is any file the platform produces or ingests: generated images,
edited images, videos, audio tracks, masks, and user uploads. Today these are
loose files in `runtime/outputs/` with an optional metadata sidecar
(`modules/img_write/writer.py`) and a Markdown log entry
(`modules/logging/logger.py`). There is no index, no search, no tags, no
lineage.

G4 turns that into a real (but deliberately small) asset layer that stays
compatible with the repo's "no database as source of truth" rule
(`design_rationale.md` §3.4).

## 2. Design principles

- **Files are the source of truth; the index is a rebuildable cache.** If the
  SQLite index is deleted, `assets rebuild` reconstructs it from files +
  sidecars.
- **Content-addressed.** The asset id is a hash of the bytes, giving free
  dedupe and tamper-evidence.
- **Provenance is first-class.** Every derived asset records its parents, so a
  full generator ⇄ editor history is reconstructible.
- **Reproducibility stays embedded.** The metadata sidecar keeps the same
  required fields as today (`model_config.yaml: metadata.required_fields`)
  plus components/engine (from `01` §4).
- **No hidden state.** Index and files both live under the repo's
  `runtime/` (gitignored), consistent with `paths.py`.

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
    metadata: dict           # reproducibility set (prompt, seed, model, components, engine, parameters)
    lineage: tuple[str, ...] # parent asset ids (inputs)
    tags: tuple[str, ...]
    source: str              # job:<id> | upload | import
```

## 4. On-disk layout

```
runtime/
  assets/
    ab/cd/<sha256>.png           # content-addressed blob
    ab/cd/<sha256>.json          # sidecar (AssetRecord minus index-only fields)
  index/assets.sqlite3           # derived index (assets, jobs, edges, tags)
  uploads/                       # staged user uploads before hashing
```

The current `runtime/outputs/` becomes an **import source**: existing files are
migrated (hashed, sidecar-upgraded, indexed) by `assets rebuild`, and new
outputs are written through the AssetStore instead of directly by backends.
`modules/img_write/writer.py` gains an AssetStore-aware path; the raw function
stays for compatibility.

## 5. Index schema (SQLite, derived)

```sql
assets(id TEXT PRIMARY KEY, kind, path, bytes, mime, created_at,
       width, height, duration_s, fps, source, metadata_json)
edges(child_id TEXT, parent_id TEXT, role TEXT)      -- lineage
tags(asset_id TEXT, tag TEXT)
jobs(id TEXT PRIMARY KEY, spec_json, status, created_at, finished_at, error)
-- optional FTS5 table for prompt/metadata search
assets_fts(...)
```

The index is opened read/write by the control plane only, behind
`modules/assets/index.py`. Concurrent writes are serialised like jobs
(single-user anyway).

## 6. Ingestion & lineage

- **On job completion**, the runtime hands each output to
  `AssetStore.ingest(...)`, which writes the blob + sidecar, records parents
  (the input references and any intermediate refiner/upscale images), and
  emits an SSE `asset` event.
- **Uploads** for edit/inpaint/compose are hashed too, so a user's input is a
  first-class asset that can be re-used and traced.
- **Refiner / upscale passes** produce intermediate assets with `role` edges,
  so "which step made this change" is answerable.
- **Import** scans `runtime/outputs/` (and an arbitrary folder) and upgrades
  files in place into the store.

## 7. API

Extends `modules/api` (`01` §2):

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/v1/assets` | list/filter (kind, tag, model, date, text) with paging |
| `GET` | `/v1/assets/{id}` | record + metadata |
| `GET` | `/v1/assets/{id}/file` | bytes (replaces the narrow `/v1/files/{name}`) |
| `GET` | `/v1/assets/{id}/lineage` | ancestor/descendant graph |
| `GET` | `/v1/assets/{id}/sidecar` | raw sidecar |
| `POST` | `/v1/assets` | upload/import |
| `PATCH` | `/v1/assets/{id}` | tags (and future: description) |
| `DELETE` | `/v1/assets/{id}` | soft-delete (respects lineage/retention) |
| `GET` | `/v1/assets/export`, `POST /import` | bundle (manifest + blobs) |

`GET /v1/files/{name}` from `docs/api.md` is kept as a compatibility alias
that resolves a filename to the newest matching asset.

## 8. UI (Assets view + tray)

- **Gallery / DataTable** with thumbnail, kind, model, tags, date; filters +
  full-text search over prompt/metadata.
- **Detail panel**: full metadata, tags editor, download, "send to Edit /
  Compose / Inpaint / Video", "use as reference".
- **Lineage view**: a `LineageTree` (ancestors ← this → descendants),
  making the generator ⇄ editor loop visible.
- **Persistent asset tray**: recent assets always reachable, drag-and-drop
  into reference slots.
- **Video/audio assets** play inline (`<video>`/`<audio>`), with "export
  frame" → new image asset.

## 9. Retention, GC & quotas

- Retention policy from `model_config.yaml: metadata.retention` becomes
  enforced: `runlog`/index carry the same windows; a `GC` task (manual or
  scheduled by the OS, not an in-app daemon) removes expired blobs **unless
  pinned** or referenced by non-expired lineage.
- **Pinning**: mark an asset to exempt it from GC.
- **Disk guard**: before a job, `hardware`/store check free space and factor
  in estimated output size (esp. video).
- **Dedupe**: identical bytes collapse to one blob; the index counts
  references.

## 10. Migration of existing outputs

1. Ship `modules/assets` + `assets rebuild` behind a flag (M4), no change to
   output writing yet.
2. Run `rebuild` on `runtime/outputs/` in a test environment; verify every
   existing PNG + sidecar is indexed with correct metadata.
3. Flip the runtime to write through the AssetStore; keep a legacy
   pass-through for one release.
4. `GET /v1/files/{name}` aliases keep the API guide (`docs/api.md`) and the
   agent skill working unchanged.

## 11. Security

- Path handling never trusts a filename: ids are hashes, files resolve from
  the index, and traversal is impossible by construction (addresses the
  `filename` guard in `modules/api/server.py:files`).
- Uploads are size-capped (`config` `files.max_file_size_mb`) and typed by
  magic bytes, not extension.
- Deletes are soft by default; hard delete requires an explicit flag.

## 12. Acceptance criteria

- `assets rebuild` reconstructs the index from files + sidecars alone.
- Generate → edit → run an asset through a refiner produces a lineage graph
  three levels deep, queryable via `/v1/assets/{id}/lineage`.
- Search by prompt substring and by tag returns the expected assets.
- Identical outputs dedupe to one blob.
- The old `/v1/files/{name}` and `/v1/generate` flows keep working unchanged.
- Deleted/expired assets are removed by GC only when unpinned and unreferenced.
