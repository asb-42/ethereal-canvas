# API Guide (programmatic access for AI/agentic users)

Same pipeline as the Gradio UI, headless. Default port **7861**
(UI stays on 7860).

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
| GET | `/v1/jobs` | Bearer | list jobs (`?status=queued|running|done|failed|cancelled`) |
| GET | `/v1/jobs/{id}` | Bearer | one job's state and result |
| GET | `/v1/jobs/{id}/events` | Bearer* | **SSE** stream: `snapshot`, `started`, `progress`, `done`, `error`, `cancelled` |
| POST | `/v1/jobs/{id}/cancel` | Bearer | cancel (queued: immediate; running: best-effort) |
| POST | `/v1/jobs/{id}/retry` | Bearer | re-enqueue the same spec as a new job |
| GET | `/v1/files/{name}` | Bearer | download a generated PNG |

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
  `prompt_rewrite`, `num_steps`, `output_resolution`, `priority`.
- `GET /v1/models` returns `registry` (models/components with capability and
  availability) alongside the legacy `loaded` model names.
- First call loads weights (~4 min), then stays resident like the UI.
