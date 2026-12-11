"""
Engine abstraction for Ethereal Canvas.

An "engine" is whatever actually performs inference. Today that is the
in-process PyTorch/diffusers stack (``DiffusersEngine``); later it may be a
different runtime. Everything above this layer (registry, composition,
control plane) speaks only the interfaces defined here, so a new engine can
be added without touching the UI or the job runner.

This module is deliberately free of heavy imports (no torch, no diffusers) so
it is safe to import from anywhere, including CLI entry points and tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

# ---------------------------------------------------------------------------
# Shared vocabularies
#
# These are the canonical task / modality / device names. The registry
# validates against them and engines advertise them, so the two cannot drift.
# ---------------------------------------------------------------------------

TASKS: frozenset[str] = frozenset({
    "text_to_image",
    "edit",
    "inpaint",
    "compose",
    "text_to_video",
    "image_to_video",
    "reference_to_video",
    "upscale",
    "refine",
})

MODALITIES: frozenset[str] = frozenset({
    "text", "image", "mask", "video", "audio",
})

DEVICE_KINDS: frozenset[str] = frozenset({
    "cuda", "metal", "hip", "xpu", "cpu",
})


class NoEngineError(RuntimeError):
    """Raised when no registered engine can run a requested composition."""


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineCapabilities:
    """What an engine can do, and on which devices."""

    engine: str
    tasks: frozenset[str]
    modalities: frozenset[str]
    device_kinds: frozenset[str]

    def covers(self, tasks: Sequence[str],
               modalities: Sequence[str] = ()) -> bool:
        """Whether this engine can serve every requested task/modality."""
        return set(tasks) <= self.tasks and set(modalities) <= self.modalities


# ---------------------------------------------------------------------------
# Request / result payloads
# ---------------------------------------------------------------------------


@dataclass
class AssetPayload:
    """One produced artefact, as bytes plus its declared type.

    Engines never write files and never talk to the asset store; they return
    payloads and let the runtime persist them (model_backend_spec.md §6).
    """

    kind: str                       # image | video | audio | mask
    mime: str
    data: bytes
    metadata: dict = field(default_factory=dict)


@dataclass
class RunRequest:
    """A single inference request, already validated and seed-resolved."""

    task: str
    prompt: str
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None
    parameters: dict = field(default_factory=dict)
    references: list = field(default_factory=list)


@dataclass
class RunResult:
    """What an engine returns: artefacts plus how they were made."""

    assets: list[AssetPayload]
    engine: str
    engine_version: str = ""
    provenance: dict = field(default_factory=dict)


ProgressCb = Callable[[int, int], None]


@dataclass
class CancelToken:
    """A cooperative cancellation flag shared with a running job."""

    _cancelled: bool = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled


@dataclass
class LoadedModel:
    """An opaque handle to a loaded model, owned by the engine that made it."""

    engine: str
    model_id: str
    handle: Any = None


# ---------------------------------------------------------------------------
# The engine interface
# ---------------------------------------------------------------------------


@runtime_checkable
class EngineProtocol(Protocol):
    """The one interface every inference engine implements.

    ``available()`` must reflect reality (imports / probes succeeded), never
    an assumption. ``auto_selectable`` is False for engines that must only be
    chosen explicitly (e.g. the deterministic stub), so they can never be
    picked by accident in production.
    """

    key: str
    capabilities: EngineCapabilities
    auto_selectable: bool

    def available(self) -> bool: ...

    def load(self, spec: Any) -> LoadedModel: ...

    def unload(self, handle: LoadedModel) -> None: ...

    def run(self, handle: LoadedModel, request: RunRequest,
            progress: Optional[ProgressCb] = None,
            cancel: Optional[CancelToken] = None) -> RunResult: ...

    def describe(self) -> dict: ...
