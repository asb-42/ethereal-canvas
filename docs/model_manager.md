# Model Manager: use the weights you already have

A machine that runs more than one AI app usually holds the same checkpoints
several times: the Hugging Face cache, ComfyUI, a studio bundle, `~/models`.
Ethereal Canvas does **not** need another copy, and it does not need a fresh
download to use them.

The Model Manager (UI: **Model Manager**) finds those trees, records them in a
central store by **symlink**, and resolves model ids to the checkpoint that is
already on disk. Nothing is copied; the source app keeps working.

## The two separate actions

| Action | What it does |
|---|---|
| **Link** | Creates a symlink under `models/<model>` to the existing tree. No bytes move. |
| **Accept** | Records that you read the upstream terms for that model id. One click per model, never per file, and it never downloads anything. |

Download is only offered when a model is accepted **and** not present anywhere
(for a genuinely new model), so an existing 662 GB H3 tree is never fetched
again just to satisfy the gate.

## UI flow

1. Open **Model Manager**.
2. Add the roots you already have, for example:
   - `~/.cache/huggingface/hub`
   - `~/ComfyUI/models`
   - `/media/.../Imagination Studio/...`
   - `~/models`
3. Press **Scan** (read-only, metadata only).
4. For each hit, press **Link**. The row is then listed under "Linked into this
   app".
5. If the terms are not accepted yet, press **Accept** once on that row. The
   licence name/link comes from the registry; unknown ids link to their upstream
   model card and are recorded as *unverified*.

Roots can also be supplied at launch without touching the UI:

```bash
EC_MODEL_SEARCH_PATHS="$HOME/ComfyUI/models:/srv/models" ./scripts/run.sh
```

## CLI

```bash
python scripts/model_manager.py roots
python scripts/model_manager.py scan
python scripts/model_manager.py scan --root ~/ComfyUI/models
python scripts/model_manager.py adopt MiniMaxAI/MiniMax-H3 \
    ~/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3
python scripts/model_manager.py status MiniMaxAI/MiniMax-H3
python scripts/model_manager.py unadopt MiniMaxAI/MiniMax-H3
```

## What is detected

- Hugging Face repo caches: `models--Org--Name/snapshots/<rev>/…`
- Diffusers directories: a root `model_index.json` plus weights
- Transformers directories: a root `config.json` plus weights
- Standalone `.safetensors` / `.bin` / `.ckpt` / `.pth` / `.gguf` files in the
  usual model folders (`checkpoints`, `loras`, `vae`, `text_encoders`, …)

A checkpoint that sits one level inside its model folder keeps the registry id
of that folder: H3's `MiniMax-H3/FL2VA` is reported as
`MiniMaxAI/MiniMax-H3`, so linking it makes the registry row read "on disk"
instead of offering a 662 GB download.

Duplicate candidates are reported by model id (the same repo under several
roots) and by `(filename, size)` for standalone files. This is cheap metadata
matching, not a content hash; two different files with the same name and size
are rare but possible. Linking one copy does not delete the others.

## Storage and safety

- Store: `models/` by default (`EC_MODEL_STORE` overrides), gitignored.
- State: `runtime/model_sources.json` (`EC_MODEL_SOURCES` overrides), gitignored.
- Unlink removes the **symlink only**; the original tree is untouched.
- The scan is read-only and stops at a time/entry budget (`truncated: true` in
  the API response); scan one large root at a time if that happens.

## Loader coverage

`modules/runtime/model_store.py` is the single resolution point:
`pretrained_target()` returns either a local directory to open directly or the
repo id plus cache directory. The Qwen-Image 2.1 pipeline, the prompt rewriter,
the T2I/I2I/inpaint backends and the downloader all go through it. An adopted
Hugging Face cache also works with any loader that still passes its per-model
cache directory, because the link keeps the `models--Org--Name` layout.
