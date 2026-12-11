"""
Deterministic stub engine.

Produces tiny, reproducible outputs without any model, GPU or heavy import.
Its only purposes are the test suite and frontend E2E against a known result.
It is **not auto-selectable**: a production job can never silently fall back
to fake images. Select it explicitly (``EC_ENGINE=stub`` or a descriptor that
names ``engine: stub``).
"""

from __future__ import annotations

import base64
from typing import Any, Optional

from .protocol import (
    AssetPayload,
    CancelToken,
    DEVICE_KINDS,
    EngineCapabilities,
    LoadedModel,
    MODALITIES,
    ProgressCb,
    RunRequest,
    RunResult,
    TASKS,
)

#: A 1x1 PNG. Decoded once; every image task yields exactly these bytes.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

_IMAGE_TASKS = {"text_to_image", "edit", "inpaint", "compose", "upscale", "refine"}
_VIDEO_TASKS = {"text_to_video", "image_to_video", "reference_to_video"}


class StubEngine:
    """A deterministic engine for tests; never chosen automatically."""

    key = "stub"
    auto_selectable = False
    capabilities = EngineCapabilities(
        engine="stub",
        tasks=TASKS,
        modalities=MODALITIES,
        device_kinds=DEVICE_KINDS,
    )

    def available(self) -> bool:
        return True

    def load(self, spec: Any) -> LoadedModel:
        model_id = getattr(spec, "base_model", None) or getattr(spec, "id", "stub")
        return LoadedModel(engine=self.key, model_id=str(model_id), handle=None)

    def unload(self, handle: LoadedModel) -> None:
        return None

    def run(self, handle: LoadedModel, request: RunRequest,
            progress: Optional[ProgressCb] = None,
            cancel: Optional[CancelToken] = None) -> RunResult:
        if cancel is not None and cancel.cancelled:
            raise RuntimeError("job cancelled before start")
        if progress is not None:
            progress(1, 1)
        seed = request.seed
        meta = {"seed": seed, "task": request.task, "stub": True}
        if request.task in _VIDEO_TASKS:
            payload = AssetPayload(
                kind="video", mime="video/mp4",
                data=b"STUBVIDEO:" + str(seed).encode(), metadata=meta)
        elif request.task in ("audio",):
            payload = AssetPayload(
                kind="audio", mime="audio/wav",
                data=b"STUBAUDIO:" + str(seed).encode(), metadata=meta)
        else:
            payload = AssetPayload(
                kind="image", mime="image/png", data=_PNG_1X1, metadata=meta)
        return RunResult(
            assets=[payload], engine=self.key, engine_version="stub-1",
            provenance={"deterministic": True, "seed": seed})

    def describe(self) -> dict:
        return {"engine": self.key, "version": "stub-1",
                "note": "test-only deterministic engine"}
