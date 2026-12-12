# User Guide

## What it runs

Ethereal Canvas is a local web app for image generation and editing. The
default backend is the unified **Qwen-Image 2.1** checkpoint, which serves
text-to-image, image editing and multi-reference composition from one
pipeline. Video (MiniMax H3, T2V/I2V) is supported on the same path; without
an H3 runtime, `EC_ENGINE=stub` produces deterministic test media.

Requirements: an NVIDIA GPU around ~120 GiB (GB10 class) for the full pipeline,
the `.venv-qi21` environment (`scripts/setup_qi21_env.sh`) and the upstream
licence. On first run open **Models** (and **Components** for the rewriter,
VAE and LoRAs), read the linked terms, then press **Accept** and **Download**.
The same actions exist as scripts
(`scripts/accept_model_license.py`, `scripts/download_models.py`) for headless
machines.

If this machine already has the weights (Hugging Face cache, ComfyUI, another
studio, `~/models`), do **not** download them again: open **Model Manager**, add
those directories, press **Scan**, then **Link** the models you need. Linking is
a symlink; the bytes stay in place. Accepting the terms is one click per model
and does not download anything. See `docs/model_manager.md`.

## Launch

```bash
EC_PYTHON=$PWD/.venv-qi21/bin/python ./scripts/run.sh
```

Open `http://<host>:7860`. The same process serves the Vue UI and the API
(`/v1`, `/docs`). The first generation loads the pipeline (~4 min); it stays
resident afterwards. To run the API headless instead, use
`scripts/run_api.sh` (default `:7861`).

## The UI

| Screen | What it does |
|---|---|
| **Generate** | text-to-image: prompt, seed, size, text encoder (stock/Heretic), prompt expansion, and a **component stack** (LoRA/VAE/refiner). |
| **Edit** | image editing: upload or pick an asset, describe the change; output resolution 1024/2048. |
| **Video** | T2V / I2V: prompt, optional start image, duration; inline playback + audio; export a frame. |
| **Jobs** | the queue: one job runs at a time, the rest wait; cancel/retry, live progress. |
| **Models** | the registry: tasks, engine, availability (licence gate). |
| **Components** | LoRA / LyCORIS / VAE / refiner / encoders, incl. abliterated variants. |
| **Assets** | the library: search, sort, paging, thumbnails, lineage, reproduce, modify, use-in-edit. |
| **Settings** | API token (stored in the browser), API health. |

Model forms are **schema-driven**: a model's controls come from its registry
descriptor, so a new model needs no new screen.

## Assets

Every generated file is ingested into a content-addressed library under
`runtime/assets` (sharded by hash, with JSON sidecars and a SQLite index).

- **Find:** full-text prompt search plus filters for kind, model, tag and seed;
  sort by date/size/duration; server-side paging.
- **Reproduce:** re-run an asset's exact parameters (recorded in provenance).
- **Modify in Generate** loads its parameters into the form.
- **Use in Edit** feeds an asset as the edit source and links the lineage.
- Maintenance: `python -m modules.assets.cli {stats|rebuild|gc|export|import-zip}`
  (`gc --older-than-days N --apply` enforces a retention window).

## Text encoders (abliterated)

Both Generate and Edit offer **Stock** and **Heretic** (abliterated) text
encoders. Abliterated weights remove refusal behaviour; selecting one is always
explicit and is recorded in each asset's metadata. Switching to stock after
using Heretic is supported (the encoder is swapped in place).

## Memory reality (GB10, ~121.6 GiB device)

Full-pipeline inference peaks near ~118–119 GiB. CPU/sequential offload does
not help on unified-memory boxes (measured: same peak, ~6× slower) and defaults
off. If a run dies, the Status/Jobs view names the cause. Large model families
are never resident at once; switching unloads the previous one.

## Adding a model without code

Copy `config/registry.local.example.yaml` to `config/registry.local.yaml`
(gitignored) and add a descriptor. The model appears in the UI with a generated
form. Components are added the same way.

## Testing

```bash
python -m pytest tests/ -q          # API/CLI/asset/engine tests (no GPU)
./scripts/frontend.sh test          # frontend unit tests
./scripts/frontend.sh e2e           # Playwright against stub engines
```

## Troubleshooting

- **Port in use:** `PORT=7861 EC_PYTHON=... ./scripts/run.sh`.
- **Licence refusal:** run the accept command named in the error; acceptances
  live in gitignored `runtime/model_license_acceptances.json`, one per machine.
- **Triton/gcc failure at step 1:** the launcher sets
  `TORCH_DISABLE_NATIVE_JIT=1`; set it yourself if you launch otherwise.
- **No UI at `/`:** build it with `./scripts/frontend.sh build`; the server
  then serves `frontend/dist`.
- Outputs and the asset library live under gitignored `runtime/`.
