# API Guide (programmatic access for AI/agentic users)

Same backend as the Vue UI, headless. Default port **7861** (the main app —
Vue UI and API — runs on 7860; both serve the same routes).

Agent skill: `docs/skills/ethereal-canvas-api/SKILL.md` (trigger wording
for illustrations, diagrams, edits + copy-paste curl/python).

## Run

```bash
EC_API_TOKEN=secret EC_PYTHON=$PWD/.venv-qi21/bin/python ./scripts/run_api.sh
# EC_API_HOST=127.0.0.1 EC_API_PORT=7861 are the defaults
```

`EC_API_TOKEN` empty = open API with a startup warning. Set it whenever
the port leaves localhost. Interactive docs at `/docs` (OpenAPI at
`/openapi.json`).

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health`, `/v1/models` | Bearer | status + registry/loaded model names |
| POST | `/v1/generate` | Bearer | text-to-image (blocking sugar over the job queue) |
| POST | `/v1/edit` | Bearer | image edit (multipart `image` + `prompt`) |
| POST | `/v1/jobs` | Bearer | enqueue a job, returns `202` immediately |
| POST | `/v1/jobs/upload` | Bearer | enqueue a job that needs a reference image (I2V/edit/compose); multipart `spec` JSON + optional `file` |
| GET | `/v1/jobs` | Bearer | list jobs (`?status=queued|running|done|failed|cancelled`) |
| GET | `/v1/jobs/{id}` | Bearer | one job's state and result |
| GET | `/v1/jobs/{id}/events` | Bearer* | **SSE** stream: `snapshot`, `queued`, `started`, `progress`, `log`, `done`, `error`, `cancelled` |
| POST | `/v1/jobs/{id}/cancel` | Bearer | cancel (queued: immediate; running: best-effort) |
| POST | `/v1/jobs/{id}/retry` | Bearer | re-enqueue the same spec as a new job |
| GET | `/v1/files/{name}` | Bearer | download a generated file (image, video or audio; type from suffix) |
| GET | `/v1/assets` | Bearer | list/filter/sort assets (`q`, `kind`, `model_id`, `tag`, `seed`, `sort`, `limit`, `cursor`); `q` and `tag` match substrings |
| GET | `/v1/assets/tags` | Bearer | distinct tag names (`?q=` substring), for autocomplete |
| GET | `/v1/assets/stats` | Bearer | library statistics (count, bytes, kinds) |
| POST | `/v1/assets` | Bearer | upload/ingest a file (multipart `file`) |
| GET | `/v1/assets/{id}` | Bearer | asset record (metadata + parameters) |
| GET | `/v1/assets/{id}/file` | Bearer | download the asset blob |
| GET | `/v1/assets/{id}/thumb` | Bearer | cached 256px WebP preview (images) |
| GET | `/v1/assets/export` | Bearer | zip bundle (manifest + blobs) |
| POST | `/v1/assets/import` | Bearer | restore a bundle (multipart `file`) |
| GET | `/v1/assets/{id}/parameters` | Bearer | the full generation-parameter record |
| GET | `/v1/assets/{id}/lineage` | Bearer | ancestors and descendants |
| POST | `/v1/assets/{id}/reproduce` | Bearer | enqueue an identical generation (records lineage) |
| PATCH | `/v1/assets/{id}` | Bearer | add/remove tags, pin |
| DELETE | `/v1/assets/{id}` | Bearer | soft delete (`?hard=true` to remove the blob) |
| GET | `/v1/catalog/license` | Bearer | a model/component's licence name, URL, acceptance and review state |
| POST | `/v1/catalog/accept` | Bearer | record acceptance of those terms (the UI's Accept button) |
| POST | `/v1/catalog/download` | Bearer | start a background weight download (licence must be accepted) |
| GET | `/v1/catalog/download` | Bearer | download state for `?id=` (`idle|downloading|done|error`, `present`) |
| GET | `/v1/model-manager` | Bearer | store path, discovery roots and adopted links |
| POST | `/v1/model-manager/roots` | Bearer | add a directory to scan (`{"path": "…"}`) |
| DELETE | `/v1/model-manager/roots?path=…` | Bearer | remove a discovery root |
| POST | `/v1/model-manager/scan` | Bearer | read-only scan for existing checkpoints + duplicates |
| POST | `/v1/model-manager/adopt` | Bearer | symlink a found checkpoint into the store (`{id, path, layout?, kind?}`) |
| POST | `/v1/model-manager/unadopt` | Bearer | remove an adopted symlink (never the source bytes) |
| GET | `/v1/model-manager/status?id=…` | Bearer | whether an id resolves and where |

\* SSE cannot send an `Authorization` header from a browser `EventSource`, so
`/v1/jobs/{id}/events` also accepts `?token=<token>`.

## Job queue

Submit work without blocking, then follow it with SSE:

```bash
T=secret; B=http://127.0.0.1:7861
JOB=$(curl -s -H "Authorization: Bearer $T" -X POST $B/v1/jobs \
  -H 'Content-Type: application/json' \
  -d '{"task":"text_to_image","prompt":"a lighthouse in fog","seed":42}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["job"]["id"])')

curl -N -H "Authorization: Bearer $T" "$B/v1/jobs/$JOB/events"
curl -s -H "Authorization: Bearer $T" "$B/v1/jobs/$JOB" | python3 -m json.tool
```

One job runs at a time (a single resident pipeline); submissions queue in
FIFO order (lower `priority` first). The blocking `/v1/generate` and
`/v1/edit` are implemented on top of this queue, so their behaviour is
unchanged.

### Video (T2V / I2V)

```bash
# text-to-video (MiniMax H3 when installed; EC_ENGINE=stub for a test clip)
curl -H "Authorization: Bearer $T" -X POST $B/v1/jobs \
  -H 'Content-Type: application/json' \
  -d '{"task":"text_to_video","prompt":"a paper boat drifting downstream","duration_s":5,"seed":7}'

# image-to-video: multipart spec + start image
curl -H "Authorization: Bearer $T" -X POST $B/v1/jobs/upload \
  -F 'spec={"task":"image_to_video","prompt":"slow dolly in","duration_s":5}' \
  -F file=@start.png
```

The `done` event's `result.files` lists `{filename, kind, mime}` for the video
and any generated audio; fetch each via `/v1/files/{filename}`. Without an H3
runtime a video job fails loudly with an actionable message; `EC_ENGINE=stub`
produces a deterministic test clip (and silent audio) for UI/E2E work.

### Assets (library)

Every generated file is ingested into the content-addressed asset library
(`runtime/assets`, sharded by hash). The list endpoint searches generation
parameters, not just tags.

```bash
# find by prompt text, newest first
curl -H "Authorization: Bearer $T" "$B/v1/assets?q=lighthouse&sort=created_at:desc"

# full parameters of an asset, then reproduce it (records lineage)
curl -H "Authorization: Bearer $T" "$B/v1/assets/$ID/parameters"
curl -H "Authorization: Bearer $T" -X POST "$B/v1/assets/$ID/reproduce"

# tag and pin
curl -H "Authorization: Bearer $T" -X PATCH "$B/v1/assets/$ID" \
  -H 'Content-Type: application/json' -d '{"add_tags":["fog"],"pinned":true}'
```

`GET /v1/assets/{id}/lineage` returns the ancestor/descendant levels, so a
generate → edit → refine chain is reconstructable. Files + sidecars are the
source of truth; rebuild the index with `python -m modules.assets.cli rebuild`.

## Examples

```bash
T=secret; B=http://127.0.0.1:7861
curl -H "Authorization: Bearer $T" $B/health

# Illustration / diagram
curl -H "Authorization: Bearer $T" -X POST $B/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"flat vector illustration of a greenhouse, labelled diagram style","width":1024,"height":1024,"seed":42}' \
  | python3 -m json.tool
# -> {"status":"success","download_url":"/v1/files/qi21_t2i_....png",...}

curl -H "Authorization: Bearer $T" -o diagram.png \
  $B/v1/files/qi21_t2i_....png

# With inline base64 (agentic handoff): POST /v1/generate?inline=true

# Edit
curl -H "Authorization: Bearer $T" -X POST $B/v1/edit \
  -F image=@input.png -F prompt="make it dusk, keep the labels legible"
```

## Notes

- Fields: `seed, width+height (pairs, divisible by 32), text_encoder
  (stock|heretic), prompt_rewrite (bool), negative_prompt, num_steps,
  output_resolution (edit: 1024|2048)`.
- One job at a time (single resident pipeline); concurrent callers queue.
- `/v1/jobs` fields match `/v1/generate`: `task`, `prompt`, `negative_prompt`,
  `seed`, `width`+`height` (pairs, divisible by 32), `text_encoder`,
  `prompt_rewrite`, `num_steps`, `output_resolution`, `priority`, plus
  `model` (registry id, recorded in provenance) and `components`
  (`[{id, weight?, order?}]` — validated against the registry before the job
  is queued).
- `GET /v1/models` returns `registry` (models/components with capability and
  availability) alongside the legacy `loaded` model names. Each entry also
  carries `license` (`name`, `url`, `known`, `requires_review`, `accepted`) so
  the UI can show the upstream terms and offer Accept/Download instead of
  requiring `scripts/accept_model_license.py` up front. Job results include the
  produced `asset_id`/`files` (and, when rewriting ran, `prompt_rewrite`), and
  the SSE stream carries `log` events for our own backend notices (e.g. missing
  rewriter weights); third-party INFO logging is filtered out.
- First call loads weights (~4 min), then stays resident like the UI.
