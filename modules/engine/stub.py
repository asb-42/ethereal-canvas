"""
Deterministic stub engine.

Produces tiny, reproducible outputs without any model, GPU or heavy import.
Its only purposes are the test suite and frontend E2E against a known result.
It is **not auto-selectable**: a production job can never silently fall back
to fake images. Select it explicitly (``EC_ENGINE=stub`` or a descriptor that
names ``engine: stub``).
"""

from __future__ import annotations

import hashlib
import struct
import zlib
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

_IMAGE_TASKS = {"text_to_image", "edit", "inpaint", "compose", "upscale", "refine"}
_VIDEO_TASKS = {"text_to_video", "image_to_video", "reference_to_video"}


def _solid_png(rgb: tuple, size: int = 8) -> bytes:
    """A tiny valid RGB PNG of one colour, built with the stdlib only.

    The colour is derived from the request, so different seeds/prompts yield
    different bytes (and thus different content-addressed assets) while the
    same request stays byte-for-byte reproducible.
    """
    row = bytes(rgb) * size
    raw = (b"\x00" + row) * size

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _colour_for(request: RunRequest) -> tuple:
    key = f"{request.task}|{request.seed}|{request.prompt}".encode()
    digest = hashlib.sha256(key).digest()
    return (digest[0], digest[1], digest[2])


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
                kind="image", mime="image/png",
                data=_solid_png(_colour_for(request)), metadata=meta)
        return RunResult(
            assets=[payload], engine=self.key, engine_version="stub-1",
            provenance={"deterministic": True, "seed": seed})

    def describe(self) -> dict:
        return {"engine": self.key, "version": "stub-1",
                "note": "test-only deterministic engine"}
