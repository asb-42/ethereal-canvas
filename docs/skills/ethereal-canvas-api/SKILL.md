---
name: ethereal-canvas-api
description: "Generate or edit images with the Ethereal Canvas API (Qwen-Image 2.1). TRIGGER when: user asks for an illustration, diagram, image, or edit (generate, draw, illustrate, diagram, render, restyle, make it dusk, change the background). Covers POST /v1/generate, POST /v1/edit, GET /v1/files/{name}. DO NOT TRIGGER for: general coding questions, text-only answers, or other image services."
---

# Ethereal Canvas API

Generate illustrations/diagrams (`POST /v1/generate`) or edit an image
(`POST /v1/edit`) with the local Qwen-Image 2.1 backend, then fetch the PNG
via `GET /v1/files/{name}`. Full human guide: `docs/api.md`.

## Base + auth

- Base URL: `http://127.0.0.1:7861` (defaults; `EC_API_HOST`/`EC_API_PORT`).
  The main app (Vue UI + API) runs on `:7860`; this API is the headless port.
- Auth: `Authorization: Bearer $EC_API_TOKEN` on every call. `401` = missing
  or wrong token. If the server runs without `EC_API_TOKEN`, calls are open.
- Timeouts: first call loads weights (~4 min), then 512px ~13s, 1024px ~1min,
  2048px ~4min, edits at 2048 ~7min. Set HTTP timeouts >= 600s. One job runs
  at a time; concurrent callers queue.

## Generate an image

`POST /v1/generate` (JSON). `prompt` required. Optional: `seed` (>= 0,
repeatable), `width`+`height` (pairs only, 256-2048, divisible by 32;
omit for 1024 default), `text_encoder` (`stock`|`heretic`),
`prompt_rewrite` (bool, best quality, slower), `negative_prompt`,
`num_steps` (1-100). `?inline=true` embeds `image_base64` in the reply.

```bash
T="$EC_API_TOKEN"; B=http://127.0.0.1:7861
curl -s -H "Authorization: Bearer $T" -X POST $B/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"flat vector illustration of a greenhouse, labelled diagram style","width":1024,"height":1024,"seed":42}' \
  | python3 -m json.tool
# -> {"status":"success","filename":"qi21_t2i_....png","download_url":"/v1/files/qi21_t2i_....png",...}
```

```python
import requests
h = {"Authorization": f"Bearer {EC_API_TOKEN}"}
r = requests.post(f"{BASE}/v1/generate",
                  json={"prompt": prompt, "width": 1024, "height": 1024, "seed": 42},
                  headers=h, timeout=600)
r.raise_for_status()
info = r.json()  # info["download_url"], info["filename"]
png = requests.get(f"{BASE}{info['download_url']}", headers=h, timeout=120).content
```

## Edit an image

`POST /v1/edit` (multipart: `image` file + `prompt` form field). Optional
form fields: `seed`, `text_encoder`, `output_resolution` (1024|2048),
`negative_prompt`, `num_steps`.

```bash
curl -s -H "Authorization: Bearer $T" -X POST $B/v1/edit \
  -F image=@input.png -F prompt="make it dusk, keep the labels legible" \
  -F output_resolution=2048 | python3 -m json.tool
```

## Get the PNG (agent retrieval)

Every generate/edit reply contains `filename` and `download_url`
(`/v1/files/{name}`). Download it with the same Bearer token:

```bash
curl -H "Authorization: Bearer $T" -o out.png $B/v1/files/qi21_t2i_....png
```

Response is binary `image/png`. `400` = bad filename, `404` = unknown file.
Alternative without a second request: `POST ...?inline=true` returns
`image_base64` (large for 2048px; prefer download for big images).

## Prompting illustrations / diagrams

- This backend outputs raster PNG only (no SVG/Mermaid). Ask for the style
  explicitly: `flat vector illustration`, `labelled diagram`,
  `flowchart, white background, legible text`.
- Text in images is approximate; keep labels short and few.
- Reproduce a result: reuse `prompt` + `seed` + size.

## Errors

- `401` bad/missing token; `404` on `/v1/files/{name}` unknown file;
  `422` validation (`width`/`height` unpaired, not divisible by 32,
  `output_resolution` not 1024|2048, empty prompt).
- `500 backend returned missing file` = generation failed server-side;
  retry once, then check the server log / `GET /health`.
