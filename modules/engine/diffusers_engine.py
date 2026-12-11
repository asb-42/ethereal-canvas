"""
The committed inference path: the existing PyTorch/diffusers stack.

This engine is a thin adapter over :class:`BackendAdapter`. During the
migration it changes nothing about how models load or run; it only puts the
existing behaviour behind :class:`EngineProtocol` so the rest of the system
can be written against the abstraction.

All heavy imports (torch, diffusers, the backends) are deferred so this
module is importable on a machine without the GPU stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .protocol import (
    AssetPayload,
    CancelToken,
    EngineCapabilities,
    LoadedModel,
    ProgressCb,
    RunRequest,
    RunResult,
)


class DiffusersEngine:
    """Delegates to the in-process ``BackendAdapter`` (torch/diffusers)."""

    key = "diffusers"
    auto_selectable = True
    capabilities = EngineCapabilities(
        engine="diffusers",
        tasks=frozenset({"text_to_image", "edit", "inpaint", "compose"}),
        modalities=frozenset({"text", "image", "mask"}),
        device_kinds=frozenset({"cuda", "metal", "cpu"}),
    )

    def __init__(self, adapter: Any = None):
        #: An injected adapter (tests / forward-compat) or None to build one.
        self._adapter = adapter

    # ------------------------------------------------------------------ status
    def available(self) -> bool:
        if self._adapter is not None:
            return True
        # Importing the backend modules can succeed even without torch (they
        # define fallbacks), so require the actual runtime as well. Honesty
        # here is what keeps a job from being routed to an engine that will
        # fail deep inside a load.
        try:
            import torch  # noqa: F401
            import modules.backends.adapter  # noqa: F401
            return True
        except Exception:
            return False

    def _get_adapter(self) -> Any:
        if self._adapter is None:
            from modules.backends.adapter import BackendAdapter
            from modules.runtime.paths import load_model_config

            self._adapter = BackendAdapter(load_model_config())
            self._adapter.load()  # lazy: real weights load on first use
        return self._adapter

    # --------------------------------------------------------------- lifecycle
    def load(self, spec: Any) -> LoadedModel:
        model_id = getattr(spec, "base_model", None) or getattr(spec, "id", "")
        return LoadedModel(engine=self.key, model_id=str(model_id),
                           handle=self._get_adapter())

    def unload(self, handle: LoadedModel) -> None:
        adapter = handle.handle if handle else self._adapter
        shutdown = getattr(adapter, "shutdown", None)
        if callable(shutdown):
            shutdown()

    # -------------------------------------------------------------------- run
    def run(self, handle: LoadedModel, request: RunRequest,
            progress: Optional[ProgressCb] = None,
            cancel: Optional[CancelToken] = None) -> RunResult:
        adapter = handle.handle if handle else self._get_adapter()
        params = dict(request.parameters or {})
        if progress is not None:
            params["progress_cb"] = progress
        if request.seed is not None:
            params["seed"] = int(request.seed)
        if request.negative_prompt:
            params["negative_prompt"] = request.negative_prompt

        if request.task == "text_to_image":
            out = adapter.generate(request.prompt, **params)
        elif request.task in ("edit", "compose"):
            if not request.references:
                raise ValueError(f"{request.task} requires a reference image")
            out = adapter.edit(request.prompt, request.references[0], **params)
        elif request.task == "inpaint":
            if len(request.references) < 2:
                raise ValueError("inpaint requires an image and a mask")
            out = adapter.inpaint(request.references[0], request.references[1],
                                  request.prompt)
        else:
            raise ValueError(
                f"DiffusersEngine cannot run task {request.task!r}")

        path = Path(str(out))
        payload = AssetPayload(
            kind="image", mime="image/png", data=path.read_bytes(),
            metadata={"path": str(path)})
        return RunResult(
            assets=[payload], engine=self.key,
            engine_version=self._version(),
            provenance={"model": getattr(adapter, "t2i_model", None)})

    def _version(self) -> str:
        try:
            import diffusers
            return str(getattr(diffusers, "__version__", ""))
        except Exception:
            return ""

    def describe(self) -> dict:
        info: dict[str, Any] = {"engine": self.key, "version": self._version()}
        if self._adapter is not None:
            getter = getattr(self._adapter, "get_model_info", None)
            if callable(getter):
                try:
                    info["loaded"] = getter()
                except Exception:
                    pass
        return info
