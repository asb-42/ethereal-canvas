"""
The model/component registry.

The registry is the single source of truth for what can be run. It is built
from the shipped ``builtin.yaml`` plus an optional local override, validated
against the shared task/modality vocabularies and the licence gate
(:mod:`modules.runtime.model_access`).

An *enabled* entry must reference a licence the checkout knows about; an
*unknown* or *review-required* licence makes the entry unselectable. Entries
for checkpoints whose terms are not yet recorded ship ``enabled: false`` and
surface as "planned" rather than as available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Optional
import os

import yaml

from .schema import ComponentDescriptor, ModelDescriptor, RegistryError

_BUILTIN_PATH = Path(__file__).resolve().parent / "builtin.yaml"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_OVERRIDE = _REPO_ROOT / "config" / "registry.local.yaml"


def license_permitted(license_key: str) -> bool:
    """Whether the licence gate allows this checkpoint to be used.

    A verified upstream licence is enough; otherwise an explicit, recorded
    acceptance (the UI's Accept action) unlocks it, so an unlisted LoRA or a
    newer checkpoint does not require editing this repository first.
    """
    from modules.runtime import model_access
    info = model_access.terms_for(license_key)
    if info.get("known") and not info.get("requires_review"):
        return True
    return model_access.is_accepted(license_key)


def license_info(license_key: str) -> dict:
    """Human-facing licence details for the UI (name, URL, accepted state)."""
    from modules.runtime import model_access
    info = model_access.terms_for(license_key)
    return {
        "key": info.get("model_id"),
        "name": info.get("license"),
        "url": info.get("url"),
        "known": bool(info.get("known")),
        "requires_review": bool(info.get("requires_review")),
        "accepted": model_access.is_accepted(license_key),
    }


def _env_ok(requires_env: Mapping[str, str]) -> bool:
    """Whether an entry's ``requires_env`` gate is satisfied."""
    return all(os.environ.get(key) == value
               for key, value in (requires_env or {}).items())


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise RegistryError(f"registry file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except Exception as exc:
        raise RegistryError(f"unreadable registry file {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise RegistryError(f"registry file {path} did not parse to a mapping")
    return dict(data)


class Registry:
    """Validated models and components, looked up by id."""

    def __init__(self, models: Mapping[str, ModelDescriptor],
                 components: Mapping[str, ComponentDescriptor],
                 sources: Iterable[str] = ()):
        self.models = dict(models)
        self.components = dict(components)
        self.sources = tuple(sources)

    # --------------------------------------------------------------- building
    @classmethod
    def from_data(cls, data: Mapping[str, object], *,
                  sources: Iterable[str] = (),
                  allow_override: bool = False) -> "Registry":
        """Build from a ``{models: [...], components: [...]}`` mapping.

        With ``allow_override=False`` (the default) a duplicate id is an
        error; ``load`` uses ``True`` so a later file replaces an earlier one.
        """
        models: dict[str, ModelDescriptor] = {}
        components: dict[str, ComponentDescriptor] = {}

        for entry in data.get("models", []) or []:
            model = ModelDescriptor.from_dict(entry)
            if model.id in models and not allow_override:
                raise RegistryError(f"duplicate model id {model.id!r}")
            models[model.id] = model

        for entry in data.get("components", []) or []:
            comp = ComponentDescriptor.from_dict(entry)
            if comp.id in components and not allow_override:
                raise RegistryError(f"duplicate component id {comp.id!r}")
            components[comp.id] = comp

        registry = cls(models, components, sources=sources)
        registry.validate_licenses()
        return registry

    def validate_licenses(self) -> None:
        """Every enabled entry must have a permitted licence."""
        for model in self.models.values():
            if model.enabled and not license_permitted(model.license_key):
                raise RegistryError(
                    f"model {model.id!r} is enabled but its licence "
                    f"{model.license_key!r} is unknown or not yet recorded; "
                    f"set enabled: false or add the terms to model_access")
        for comp in self.components.values():
            if comp.enabled and not license_permitted(comp.license_key):
                raise RegistryError(
                    f"component {comp.id!r} is enabled but its licence "
                    f"{comp.license_key!r} is unknown or not yet recorded; "
                    f"set enabled: false or add the terms to model_access")

    @classmethod
    def load(cls, extra_paths: Optional[Iterable[Path]] = None) -> "Registry":
        """Load ``builtin.yaml`` plus local overrides (later wins)."""
        models: dict[str, ModelDescriptor] = {}
        components: dict[str, ComponentDescriptor] = {}
        sources: list[str] = []

        def merge(path: Path) -> None:
            chunk = _read_yaml(path)
            for entry in chunk.get("models") or []:
                model = ModelDescriptor.from_dict(entry)
                if _env_ok(model.requires_env):
                    models[model.id] = model
            for entry in chunk.get("components") or []:
                comp = ComponentDescriptor.from_dict(entry)
                if _env_ok(comp.requires_env):
                    components[comp.id] = comp
            sources.append(str(path))

        merge(_BUILTIN_PATH)
        for path in cls._override_paths(extra_paths):
            if path.is_file():
                merge(path)

        registry = cls(models, components, sources=sources)
        registry.validate_licenses()
        return registry

    @staticmethod
    def _override_paths(extra_paths: Optional[Iterable[Path]]) -> list[Path]:
        paths: list[Path] = []
        env = os.environ.get("EC_REGISTRY")
        if env:
            env_path = Path(env).expanduser()
            if env_path.is_dir():
                paths.extend(sorted(env_path.glob("*.yaml")))
            else:
                paths.append(env_path)
        elif _LOCAL_OVERRIDE.is_file():
            paths.append(_LOCAL_OVERRIDE)
        if extra_paths:
            paths.extend(Path(p) for p in extra_paths)
        return paths

    # ---------------------------------------------------------------- lookup
    def get_model(self, model_id: str) -> ModelDescriptor:
        try:
            return self.models[model_id]
        except KeyError:
            raise RegistryError(f"unknown model {model_id!r}") from None

    def get_component(self, component_id: str) -> ComponentDescriptor:
        try:
            return self.components[component_id]
        except KeyError:
            raise RegistryError(f"unknown component {component_id!r}") from None

    def models_for(self, task: Optional[str] = None, *,
                   enabled_only: bool = True) -> list[ModelDescriptor]:
        out = []
        for model in self.models.values():
            if enabled_only and not model.enabled:
                continue
            if task is not None and task not in model.tasks:
                continue
            out.append(model)
        return sorted(out, key=lambda m: m.id)

    def components_for_family(self, family: str, *,
                              enabled_only: bool = True) -> list[ComponentDescriptor]:
        out = []
        for comp in self.components.values():
            if enabled_only and not comp.enabled:
                continue
            if comp.supports_family(family):
                out.append(comp)
        return sorted(out, key=lambda c: c.id)

    # ---------------------------------------------------------------- export
    def to_public_dict(self) -> dict:
        models = []
        for model in sorted(self.models.values(), key=lambda m: m.id):
            entry = model.to_public_dict(
                license_known=license_permitted(model.license_key))
            entry["license_key"] = model.license_key
            entry["license"] = license_info(model.license_key)
            models.append(entry)
        components = []
        for comp in sorted(self.components.values(), key=lambda c: c.id):
            entry = comp.to_public_dict(
                license_known=license_permitted(comp.license_key))
            entry["license_key"] = comp.license_key
            entry["license"] = license_info(comp.license_key)
            entry["source"] = comp.source
            components.append(entry)
        return {"models": models, "components": components,
                "sources": list(self.sources)}


_default: Optional[Registry] = None


def default_registry() -> Registry:
    """The process-wide registry (builtin + local override)."""
    global _default
    if _default is None:
        _default = Registry.load()
    return _default


def reset_default_registry() -> None:
    """Drop the cached registry (tests / env changes)."""
    global _default
    _default = None
