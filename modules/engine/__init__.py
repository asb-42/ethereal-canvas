"""
Engine layer: registration and selection of inference engines.

Imports here are light; concrete engines are imported lazily so this package
can be imported without torch or diffusers present.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional

from .protocol import (  # noqa: F401  (re-exported for convenience)
    AssetPayload,
    CancelToken,
    EngineCapabilities,
    EngineProtocol,
    LoadedModel,
    NoEngineError,
    ProgressCb,
    RunRequest,
    RunResult,
    DEVICE_KINDS,
    MODALITIES,
    TASKS,
)


class EngineManager:
    """Holds engines and picks one for a request.

    Selection precedence (documented in docs/plans/01-target-architecture.md):

    1. an explicit engine key wins (from a descriptor's ``engine`` field or the
       caller);
    2. otherwise the first registered engine that is *available*,
       *auto-selectable*, and whose capabilities cover the request.

    The stub engine is ``auto_selectable = False``, so it is never chosen by
    accident; tests and E2E select it explicitly.
    """

    def __init__(self, engines: Optional[Iterable[object]] = None):
        self._engines: dict[str, object] = {}
        for engine in engines or ():
            self.register(engine)

    def register(self, engine: object) -> None:
        key = getattr(engine, "key", None)
        if not key:
            raise ValueError("engine has no 'key'")
        self._engines[str(key)] = engine

    @property
    def engines(self) -> dict:
        return dict(self._engines)

    def get(self, key: str) -> object:
        try:
            return self._engines[key]
        except KeyError:
            raise NoEngineError(f"no engine registered under {key!r}") from None

    def select(self, *, engine_key: Optional[str] = None,
               tasks: Iterable[str] = (), modalities: Iterable[str] = (),
               auto: bool = True) -> object:
        """Return the engine that should run this request, or raise."""
        tasks = tuple(tasks)
        modalities = tuple(modalities)

        if engine_key:
            engine = self.get(engine_key)
            if not engine.available():
                raise NoEngineError(
                    f"engine {engine_key!r} is registered but not available "
                    f"on this machine")
            return engine

        if not auto:
            raise NoEngineError(
                f"no explicit engine and auto-selection disabled for {tasks!r}")

        for engine in self._engines.values():
            if not getattr(engine, "auto_selectable", True):
                continue
            if not engine.available():
                continue
            if engine.capabilities.covers(tasks, modalities):
                return engine

        raise NoEngineError(
            f"no available engine can run tasks={list(tasks)} "
            f"modalities={list(modalities)}")

    def select_for_model(self, model: object) -> object:
        """Select for a registry ``ModelDescriptor`` (duck-typed)."""
        return self.select(
            engine_key=getattr(model, "engine", None),
            tasks=getattr(model, "tasks", ()) or (),
            modalities=getattr(model, "modalities", ()) or (),
        )

    def describe_all(self) -> dict:
        out: dict[str, dict] = {}
        for key, engine in self._engines.items():
            try:
                info = engine.describe()
            except Exception as exc:  # a broken engine must not break the list
                info = {"engine": key, "error": str(exc)}
            info.setdefault("available", engine.available())
            out[key] = info
        return out

    def hardware(self) -> dict:
        from .hardware import cached_probe
        return cached_probe().as_dict()


def _env_engine_key() -> Optional[str]:
    raw = os.environ.get("EC_ENGINE", "").strip()
    if not raw or raw == "auto":
        return None
    return raw


_default: Optional[EngineManager] = None


def default_manager() -> EngineManager:
    """The process-wide manager with the built-in engines registered."""
    global _default
    if _default is not None:
        return _default

    from .diffusers_engine import DiffusersEngine
    from .stub import StubEngine

    manager = EngineManager()
    manager.register(DiffusersEngine())
    manager.register(StubEngine())
    _default = manager
    return manager


def forced_engine_key() -> Optional[str]:
    """``EC_ENGINE`` when it names a specific engine, else None."""
    return _env_engine_key()
