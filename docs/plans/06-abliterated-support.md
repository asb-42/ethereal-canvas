# 06 — Abliterated / Uncensored Model Support

Abliterated models are a **supported first-class capability** of Ethereal
Canvas, not an exception to be cleaned up. This document makes that policy
explicit and generalises the existing implementation so it survives the
frontend and model-expansion work unchanged in spirit.

## 1. What exists today (the thing to preserve)

- `modules/backends/image_21.py` defines `HERETIC_MODEL_ID`
  (`pottokao/Qwen-Image-2.1-Text-Encoder-Heretic`) and
  `TEXT_ENCODER_VARIANTS = ("stock", "heretic")`.
- `_ensure_text_encoder()` swaps the encoder **in place**, in either
  direction, freeing the outgoing encoder first; a miss is a loud error
  ("silently rendering Heretic-labelled output with the stock encoder ... is
  the one failure mode that matters").
- `EC_QI21_TEXT_ENCODER` lets a box that only serves Heretic pay the load once.
- The licence gate has a dedicated entry for the Heretic encoder
  (`model_access.MODEL_LICENSES`), under Apache-2.0, gated=false.
- The UI exposes a "Text encoder: Stock / Heretic (abliterated)" dropdown in
  both tabs; the API field is `text_encoder: "stock"|"heretic"`.

This works and is valued. The plan must not weaken it.

## 2. Policy

1. **Explicit, never silent.** Selecting an abliterated model/variant is always
   a deliberate user action. The app never substitutes one for another and
   never relabels output.
2. **Labelled end-to-end.** The UI marks safety variants with a distinct
   badge; the asset metadata records `safety_variant: true` and the exact
   encoder/component id, so provenance is unambiguous.
3. **Consistently available.** Wherever a model has a safety-variant artefact,
   it appears in the same picker as the stock option. Abliterated support is
   not hidden behind a separate "advanced" path that might be forgotten in the
   new frontend.
4. **Licence-clean.** Each abliterated checkpoint is its own
   `model_access` entry with its own terms; nothing is redistributed.
5. **No content filtering imposed by this app.** The app's job is to run the
   models the operator chose; refusal behaviour is a property of the weights,
   and abliteration is the operator's lever.
6. **Honest about consequences.** The docs state plainly that abliterated
   weights remove refusal behaviour; the operator is responsible for use.

## 3. Generalisation: "safety variant" in the registry

`ComponentDescriptor.safety_variant` and `ModelDescriptor.safety_variants`
(`01` §4) carry this:

```yaml
# modules/registry/builtin.yaml (sketch)
- id: pottokao/Qwen-Image-2.1-Text-Encoder-Heretic
  kind: text_encoder
  compatible_families: [qwen-image-2.1]
  safety_variant: true
  license_key: pottokao/Qwen-Image-2.1-Text-Encoder-Heretic
  notes: "Abliterated Qwen3-VL-8B; refusal removed by directional ablation."
```

The Qwen 2.1 Heretic encoder becomes simply the first such entry. The adapter
logic becomes: resolve the selected `text_encoder` id → load/free/swap →
record id + `safety_variant` in provenance. The stock/heretic pair stays the
default set for Qwen-Image 2.1.

### 3.1 API change (backward compatible)

- Keep `text_encoder: "stock"|"heretic"` working (aliases).
- Add the general form `text_encoder_id: "<registry id>"` (and
  `components: [...]` for other safety variants) for future models.
- Record the resolved id in `ImageResult`/job provenance.

### 3.2 UI change

`TextEncoderPicker.vue` reads the registry, lists all compatible encoders, and
badges abliterated ones. The choice persists per model and is shown in the
asset tray/detail.

### 3.3 MiniMax H3: Qwen3-VL-32B (stock and abliterated)

The first concrete abliterated target beyond Qwen-Image is MiniMax H3's text
encoder, **Qwen3-VL-32B**:

| Variant | id | format |
|---|---|---|
| stock | upstream H3 Qwen3-VL-32B | full precision / as shipped |
| abliterated | `pottokao/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-GGUF` | **GGUF** (quantised) |

Descriptor sketch:

```yaml
- id: pottokao/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-GGUF
  kind: text_encoder
  compatible_families: [minimax-h3]
  safety_variant: true
  format: gguf
  license_key: pottokao/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-GGUF
  notes: "Abliterated Qwen3-VL-32B for H3; quantised (GGUF)."
```

Two things this adds to the existing mechanism:

- **GGUF needs a GGUF runtime.** Unlike the in-process Qwen-Image Heretic
  encoder (`image_21.py:_ensure_text_encoder`), a GGUF model is served by a
  quantised runner (`llama.cpp`, `vLLM`, or possibly TensorFold; see `04` §4).
  The component loader therefore has a `format` field and picks a compatible
  runtime. If the runtime exposes embeddings, the pipeline consumes them; if it
  only speaks chat, the encoder role is not viable until bridged.
- **Quality is empirical, not assumed.** The stock encoder is observed to add
  elements that were **not prompted**. Whether the abliterated variant is
  better for our use is evaluated *after* implementation on a fixed prompt set
  (S5 in `03` §6), scoring unprompted additions and instruction adherence.
  The plan commits to measuring, not to preferring either variant.

Selection is explicit and recorded in provenance, including the quantisation
and runtime used.

## 4. Scope beyond text encoders

The same mechanism covers, when artefacts exist:

- **Abliterated base / editing checkpoints** for a given family (e.g. a
  community de-censored Qwen or SDXL/Flux variant): add as an alternative
  `base_model` descriptor with `safety_variant: true`.
- **LoRAs / adapters** that undo refusals or style biases: kind `lora` with
  `safety_variant: true`.
- **Abliterated vision-language models** used for captioning/tagging
  (`04`'s TensorFold roles): same registry treatment.

The runtime treats all of these identically: explicit selection, loud failure
on mismatch, provenance recording.

## 5. Compatibility & failure behaviour

- Pairing rules are enforced and explained: e.g. an abliterated encoder is
  only offered for families it was built for; a mismatch raises rather than
  rendering with the wrong encoder.
- The existing "free the outgoing encoder before loading the incoming one"
  ordering (memory-critical on the 121.6 GiB box) is preserved in the
  component loader.
- A missing abliterated checkpoint produces the existing actionable message
  (the `download_models.py` / `accept_model_license.py` commands), not a
  silent fallback.

## 6. Testing

- **Bidirectional swap** test (stock → heretic → stock) asserts the live
  pipeline's encoder identity each time (extends the existing pattern in
  `image_21.py`).
- **Label integrity** test: metadata/provenance for a Heretic run never says
  stock, and vice versa.
- **Availability** test: the picker lists any registry entry with
  `safety_variant: true` for the active family.
- **Licence** test: an unaccepted abliterated checkpoint is refused with the
  accept command.
- **GGUF/runtime** test: the H3 Qwen3-VL-32B abliterated GGUF is only offered
  when a working GGUF runtime is present; a missing runtime fails loudly with
  an actionable message, never by silently using the stock encoder.

## 7. Legal / ethical note (for the docs, not code)

- The application is AGPL-3.0-or-later; each model keeps its upstream terms.
- Abliterated weights are fetched and accepted by the operator machine-locally
  (`model_access`), never bundled.
- Documentation should say, without hedging, that abliterated models remove
  refusal behaviour and that responsibility for generated content rests with
  the operator.

## 8. Acceptance criteria

- The Heretic encoder keeps working exactly as today after the frontend move.
- Any new abliterated checkpoint (incl. the H3 Qwen3-VL-32B GGUF) is addable
  via a registry entry alone and appears in the normal picker.
- No code path can silently run a different encoder than the one selected.
- Provenance in every output records the safety variant, quantisation and
  runtime explicitly.
- The stock-vs-abliterated quality evaluation (S5) is written down, including
  unprompted-element observations.
