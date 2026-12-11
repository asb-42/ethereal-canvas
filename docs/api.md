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
| GET | `/health`, `/v1/models` | Bearer | status + loaded model names |
| POST | `/v1/generate` | Bearer | text-to-image (illustrations, diagrams) |
| POST | `/v1/edit` | Bearer | image edit (multipart `image` + `prompt`) |
| GET | `/v1/files/{name}` | Bearer | download a generated PNG |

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
- First call loads weights (~4 min), then stays resident like the UI.
