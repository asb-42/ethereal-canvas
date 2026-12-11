"""
Composition specification and validation.

A composition is "which base model, which task, and which ordered stack of
components (LoRA/VAE/refiner/encoder)". It is data, and it is validated
*before* anything loads, so an incompatible or unlicensed stack fails fast
with an actionable message rather than deep inside a model load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence


class CompositionError(ValueError):
    """A composition failed validation."""


@dataclass(frozen=True)
class AppliedComponent:
    id: str
    enabled: bool = True
    weight: Optional[float] = None
    order: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AppliedComponent":
        if isinstance(data, str):
            return cls(id=data)
        return cls(
            id=str(data["id"]),
            enabled=bool(data.get("enabled", True)),
            weight=(None if data.get("weight") is None else float(data["weight"])),
            order=int(data.get("order", 0)),
        )


@dataclass(frozen=True)
class CompositionSpec:
    base_model: str
    task: str
    components: tuple[AppliedComponent, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompositionSpec":
        comps = tuple(AppliedComponent.from_dict(c)
                      for c in (data.get("components") or ()))
        return cls(
            base_model=str(data["base_model"]),
            task=str(data["task"]),
            components=comps,
            parameters=dict(data.get("parameters") or {}),
        )

    def ordered_components(self) -> list[AppliedComponent]:
        """Enabled components, stable-sorted by explicit order."""
        active = [c for c in self.components if c.enabled]
        return sorted(active, key=lambda c: c.order)

    def to_dict(self) -> dict:
        return {
            "base_model": self.base_model,
            "task": self.task,
            "components": [
                {"id": c.id, "enabled": c.enabled, "weight": c.weight,
                 "order": c.order}
                for c in self.components
            ],
            "parameters": dict(self.parameters),
        }


def validate(spec: CompositionSpec, registry: Any, *,
             check_licenses: bool = True,
             engine_caps: Any = None) -> list[str]:
    """Return a list of human-readable problems (empty means valid)."""
    errors: list[str] = []

    try:
        model = registry.get_model(spec.base_model)
    except Exception as exc:
        return [f"base model: {exc}"]

    if not model.enabled:
        errors.append(
            f"model {model.id!r} is planned/disabled and cannot be run yet")

    if spec.task not in model.tasks:
        errors.append(
            f"model {model.id!r} does not support task {spec.task!r} "
            f"(supports: {sorted(model.tasks)})")

    for applied in spec.components:
        if not applied.enabled:
            continue
        try:
            comp = registry.get_component(applied.id)
        except Exception as exc:
            errors.append(f"component: {exc}")
            continue
        if not comp.enabled:
            errors.append(f"component {comp.id!r} is planned/disabled")
            continue
        if not comp.supports_family(model.family):
            errors.append(
                f"component {comp.id!r} is not compatible with family "
                f"{model.family!r} (supports: {sorted(comp.compatible_families)})")
        if applied.weight is not None and comp.scale_range is not None:
            lo, hi = comp.scale_range
            if not (lo <= applied.weight <= hi):
                errors.append(
                    f"component {comp.id!r} weight {applied.weight} is outside "
                    f"[{lo}, {hi}]")

    if engine_caps is not None:
        if not engine_caps.covers((spec.task,), tuple(model.modalities)):
            errors.append(
                f"engine {getattr(engine_caps, 'engine', '?')!r} cannot run "
                f"task {spec.task!r}")

    if check_licenses:
        from modules.runtime import model_access

        keys = [model.license_key]
        for applied in spec.components:
            if applied.enabled:
                try:
                    keys.append(registry.get_component(applied.id).license_key)
                except Exception:
                    pass
        for key in keys:
            if not model_access.is_accepted(key):
                errors.append(
                    f"licence not accepted for {key!r}; record it with: "
                    f"python scripts/accept_model_license.py --model {key!r} --yes")

    return errors


def validate_components(components, registry: Any, *,
                        base_family: Optional[str] = None) -> list[str]:
    """Validate a component stack without a full CompositionSpec.

    Used by the API, where the base model may be chosen by configuration
    rather than named in the request.
    """
    errors: list[str] = []
    for applied in components:
        if not applied.enabled:
            continue
        try:
            comp = registry.get_component(applied.id)
        except Exception as exc:
            errors.append(f"component: {exc}")
            continue
        if not comp.enabled:
            errors.append(f"component {comp.id!r} is planned/disabled")
            continue
        if base_family and not comp.supports_family(base_family):
            errors.append(
                f"component {comp.id!r} is not compatible with family "
                f"{base_family!r} (supports: {sorted(comp.compatible_families)})")
        if applied.weight is not None and comp.scale_range is not None:
            low, high = comp.scale_range
            if not (low <= applied.weight <= high):
                errors.append(
                    f"component {comp.id!r} weight {applied.weight} is outside "
                    f"[{low}, {high}]")
    return errors


def validate_or_raise(spec: CompositionSpec, registry: Any, **kwargs: Any) -> None:
    errors = validate(spec, registry, **kwargs)
    if errors:
        raise CompositionError("; ".join(errors))


def resource_warnings(spec: CompositionSpec, registry: Any,
                      hardware: Any = None) -> list[str]:
    """Non-fatal notes, e.g. that a family swap (unload/reload) is required.

    Unified-memory boxes share one pool, so a model that does not fit is not
    necessarily fatal — the runtime can unload the other family first. These
    are surfaced to the UI, not raised.
    """
    notes: list[str] = []
    if hardware is None:
        return notes
    try:
        model = registry.get_model(spec.base_model)
    except Exception:
        return notes
    peak_gib = model.memory_profile.get("peak_gib")
    available = hardware.total_memory_bytes / (1024 ** 3)
    if peak_gib and available and peak_gib > available:
        notes.append(
            f"model {model.id!r} estimates ~{peak_gib} GiB peak but only "
            f"~{available:.0f} GiB is available; a family unload/reload is required")
    return notes
