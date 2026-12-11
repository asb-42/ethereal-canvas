"""
Video backend scaffolding for T2V / I2V (M3).

Video is a first-class output (docs/plans/03-models-video-components.md §3):
it uses the same job queue, asset handling and progress model as images. This
module defines the boundary video models plug into and ships two
implementations:

* :class:`StubVideoBackend` — deterministic, dependency-free output for tests
  and frontend E2E. It produces a tiny valid MP4 plus a silent WAV so the audio
  path is exercised. Only used when ``EC_ENGINE=stub``.
* :class:`MiniMaxH3Backend` — the real target. It is a *scaffold*: it reports
  unavailable until a MiniMax H3 pipeline/runtime is installed, and fails
  loudly with an actionable message instead of fabricating output.

Backends return payload bytes; the runtime writes files and records metadata
(the same boundary as the image backends).
"""

from __future__ import annotations

import base64
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

#: Tasks served by a video backend.
VIDEO_TASKS: frozenset[str] = frozenset({
    "text_to_video", "image_to_video", "reference_to_video",
})

#: Tasks that need a supplied reference image.
REFERENCE_TASKS: frozenset[str] = frozenset({
    "image_to_video", "reference_to_video",
})

ProgressCb = Callable[[int, int], None]


class VideoBackendUnavailable(RuntimeError):
    """Raised when a video backend cannot run on this machine/checkout."""


@dataclass
class MediaPayload:
    kind: str                       # video | audio
    mime: str
    data: bytes
    metadata: dict = field(default_factory=dict)


@dataclass
class VideoResult:
    files: list[MediaPayload]
    metadata: dict = field(default_factory=dict)


#: A 1-second, 160x120, 12 fps H.264 MP4 (generated once with ffmpeg). Small
#: enough to embed, valid enough for a browser to play in tests.
_STUB_MP4 = base64.b64decode(
    "AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAPCbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAA+gAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAu10cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAA+gAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAKAAAAB4AAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAAAPoAAAIAAABAAAAAAJlbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAAAwAAAAMABVxAAAAAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAACEG1pbmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAAdBzdGJsAAAAwHN0c2QAAAAAAAAAAQAAALBhdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAKAAeABIAAAASAAAAAAAAAABFUxhdmM2Mi4xMS4xMDAgbGlieDI2NAAAAAAAAAAAAAAAGP//AAAANmF2Y0MBZAAK/+EAGWdkAAqs2UKEflwEQAAAAwBAAAAGA8SJZYABAAZo6+PLIsD9+PgAAAAAEHBhc3AAAAABAAAAAQAAABRidHJ0AAAAAAAAHBgAAAAAAAAAGHN0dHMAAAAAAAAAAQAAAAwAAAQAAAAAFHN0c3MAAAAAAAAAAQAAAAEAAABoY3R0cwAAAAAAAAALAAAAAQAACAAAAAABAAAUAAAAAAEAAAgAAAAAAQAAAAAAAAABAAAEAAAAAAEAABQAAAAAAQAACAAAAAABAAAAAAAAAAEAAAQAAAAAAQAAEAAAAAACAAAEAAAAABxzdHNjAAAAAAAAAAEAAAABAAAADAAAAAEAAABEc3RzegAAAAAAAAAAAAAADAAAAtwAAAAQAAAADQAAAA0AAAANAAAAFgAAAA8AAAANAAAADQAAABUAAAAPAAAADQAAABRzdGNvAAAAAAAAAAEAAAPyAAAAYXVkdGEAAABZbWV0YQAAAAAAAAAhaGRscgAAAAAAAAAAbWRpcmFwcGwAAAAAAAAAAAAAAAAsaWxzdAAAACSpdG9vAAAAHGRhdGEAAAABAAAAAExhdmY2Mi4zLjEwMAAAAAhmcmVlAAADi21kYXQAAAKgBgX//5zcRem95tlIt5Ys2CDZI+7veDI2NCAtIGNvcmUgMTY1IC0gSC4yNjQvTVBFRy00IEFWQyBjb2RlYyAtIENvcHlsZWZ0IDIwMDMtMjAyNSAtIGh0dHA6Ly93d3cudmlkZW9sYW4ub3JnL3gyNjQuaHRtbCAtIG9wdGlvbnM6IGNhYmFjPTEgcmVmPTMgZGVibG9jaz0xOjA6MCBhbmFseXNlPTB4MzoweDExMyBtZT1oZXggc3VibWU9NyBwc3k9MSBwc3lfcmQ9MS4wMDowLjAwIG1peGVkX3JlZj0xIG1lX3JhbmdlPTE2IGNocm9tYV9tZT0xIHRyZWxsaXM9MSA4eDhkY3Q9MSBjcW09MCBkZWFkem9uZT0yMSwxMSBmYXN0X3Bza2lwPTEgY2hyb21hX3FwX29mZnNldD0tMiB0aHJlYWRzPTQgbG9va2FoZWFkX3RocmVhZHM9MSBzbGljZWRfdGhyZWFkcz0wIG5yPTAgZGVjaW1hdGU9MSBpbnRlcmxhY2VkPTAgYmx1cmF5X2NvbXBhdD0wIGNvbnN0cmFpbmVkX2ludHJhPTAgYmZyYW1lcz0zIGJfcHlyYW1pZD0yIGJfYWRhcHQ9MSBiX2JpYXM9MCBkaXJlY3Q9MSB3ZWlnaHRiPTEgb3Blbl9nb3A9MCB3ZWlnaHRwPTIga2V5aW50PTI1MCBrZXlpbnRfbWluPTEyIHNjZW5lY3V0PTQwIGludHJhX3JlZnJlc2g9MCByY19sb29rYWhlYWQ9NDAgcmM9Y3JmIG1idHJlZT0xIGNyZj0yMy4wIHFjb21wPTAuNjAgcXBtaW49MCBxcG1heD02OSBxcHN0ZXA9NCBpcF9yYXRpbz0xLjQwIGFxPTE6MS4wMACAAAAANGWIhAAQ//7mwPmWWeGPfJL/NaRcpLxSYZW8H04gGfpjQYfNn30lHIVKRkBRAAHKCKNAsEEAAAAMQZokbEEP/qpVAB9wAAAACUGeQniG/wBZQQAAAAkBnmF0Qz8AbMAAAAAJAZ5jakM/AGzBAAAAEkGaaEmoQWiZTAh///6plgB6wQAAAAtBnoZFESw3/wBZQQAAAAkBnqV0Qz8AbMEAAAAJAZ6nakM/AGzAAAAAEUGaq0moQWyZTAhn//6eEAO2AAAAC0GeyUUVLDf/AFlBAAAACQGe6mpDPwBswA==")


def _silent_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """A short, valid mono 16-bit silent WAV (no external dependency)."""
    frames = max(1, int(seconds * rate))
    data = b"\x00\x00" * frames
    header = (
        b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
        + b"data" + struct.pack("<I", len(data))
    )
    return header + data


class StubVideoBackend:
    """Deterministic video for tests/E2E. Never auto-selected in production."""

    key = "stub"
    auto_selectable = False

    def available(self) -> bool:
        return True

    def run(self, task: str, spec: dict, progress: Optional[ProgressCb] = None) -> VideoResult:
        if task not in VIDEO_TASKS:
            raise ValueError(f"StubVideoBackend cannot run {task!r}")
        if task in REFERENCE_TASKS and not spec.get("reference"):
            raise ValueError(f"{task} requires a reference image")
        seed = spec.get("seed")
        duration = float(spec.get("duration_s") or 1.0)
        if progress is not None:
            progress(1, 1)
        files = [
            MediaPayload("video", "video/mp4", _STUB_MP4,
                         {"duration_s": duration, "fps": 12, "stub": True}),
            MediaPayload("audio", "audio/wav", _silent_wav(duration),
                         {"duration_s": duration, "sample_rate": 16000,
                          "channels": 1, "stub": True}),
        ]
        return VideoResult(files, {"engine": "stub", "seed": seed, "task": task})


class MiniMaxH3Backend:
    """Scaffold for MiniMax H3 (T2V/I2V/reference-to-video + audio).

    Real inference needs an H3 pipeline or vendor runtime plus the model
    weights and an accepted licence. Until that exists this backend reports
    unavailable and refuses to run, so a video job never silently produces a
    fake clip in production.
    """

    key = "minimax-h3"
    auto_selectable = True

    def available(self) -> bool:
        try:
            import diffusers
            return hasattr(diffusers, "MiniMaxH3Pipeline")
        except Exception:
            return False

    def run(self, task: str, spec: dict, progress: Optional[ProgressCb] = None) -> VideoResult:
        raise VideoBackendUnavailable(
            "MiniMax H3 is not installed in this checkout. Video generation "
            "needs an H3-capable diffusers pipeline (or vendor runtime), the "
            "weights, and an accepted licence. Accept the terms with "
            "`python scripts/accept_model_license.py --model MiniMaxAI/MiniMax-H3 --yes` "
            "(once verified) and install the runtime; the text encoder "
            "(Qwen3-VL-32B, incl. the abliterated GGUF) is a separate component. "
            "For UI/E2E without weights, run with EC_ENGINE=stub.")


def get_video_backend() -> Any:
    """Pick the video backend: explicit stub, else the real H3 target."""
    if os.environ.get("EC_ENGINE", "").strip().lower() == "stub":
        return StubVideoBackend()
    return MiniMaxH3Backend()