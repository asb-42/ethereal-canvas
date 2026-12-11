"""
The declarative model/component schema.

A model or component is described by data (a YAML entry), not by a code
branch or a bespoke UI screen. These dataclasses are the validated, typed
form of those entries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from modules.engine.protocol import MODALITIES, TASKS


class RegistryError(ValueError):
    """A registry entry is malformed or inconsistent."""


#: Component kinds the composition layer understands. ``rewriter`` covers the
#: optional prompt-expansion companions (Qwen-Image-2.1-PE-T2I/-I2I).
COMPONENT_KINDS: frozenset[str] = frozenset({
    "lora", "lycoris", "vae", "refiner", "text_encoder", "controlnet",
    "scheduler", "rewriter",
})


def _require(data: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in data or data[key] in (None, ""):
        raise RegistryError(f"{where}: missing required field {key!r}")
    return data[key]


def _string_set(value: Any, field_name: str, allowed: frozenset[str],
                where: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise RegistryError(f"{where}: {field_name} must be a list of strings")
    items = frozenset(str(v) for v in value)
    unknown = items - allowed
    if unknown:
        raise RegistryError(
            f"{where}: unknown {field_name}: {sorted(unknown)} "
            f"(allowed: {sorted(allowed)})")
    return items


@dataclass(frozen=True)
class ModelDescriptor:
    """What a model is and can do; drives routing and the UI."""

    id: str
    name: str
    family: str
    tasks: frozenset[str]
    modalities: frozenset[str]
    engine: str
    weights_layout: str
    license_key: str
    safety_variants: Mapping[str, Any] = field(default_factory=dict)
    default_components: Mapping[str, Any] = field(default_factory=dict)
    parameters_schema: tuple = ()
    ui: Mapping[str, Any] = field(default_factory=dict)
    memory_profile: Mapping[str, Any] = field(default_factory=dict)
    notes: str = ""
    enabled: bool = True
    #: Only advertise this entry when these environment variables match, e.g.
    #: ``{EC_ENGINE: stub}`` for a demo model that must never appear in
    #: production.
    requires_env: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelDescriptor":
        if not isinstance(data, Mapping):
            raise RegistryError(f"model entry must be a mapping, got {type(data).__name__}")
        mid = str(_require(data, "id", "model"))
        where = f"model {mid!r}"
        tasks = _string_set(data.get("tasks"), "tasks", TASKS, where)
        if not tasks:
            raise RegistryError(f"{where}: at least one task is required")
        modalities = _string_set(data.get("modalities"), "modalities", MODALITIES, where)
        schema = data.get("parameters_schema")
        if schema is None:
            schema = ()
        elif isinstance(schema, Mapping):
            schema = tuple(schema.get("fields", ()))
        elif isinstance(schema, (list, tuple)):
            schema = tuple(schema)
        else:
            raise RegistryError(f"{where}: parameters_schema must be a list")
        return cls(
            id=mid,
            name=str(data.get("name") or mid),
            family=str(_require(data, "family", where)),
            tasks=tasks,
            modalities=modalities,
            engine=str(_require(data, "engine", where)),
            weights_layout=str(data.get("weights_layout") or "unknown"),
            license_key=str(_require(data, "license_key", where)),
            safety_variants=dict(data.get("safety_variants") or {}),
            default_components=dict(data.get("default_components") or {}),
            parameters_schema=schema,
            ui=dict(data.get("ui") or {}),
            memory_profile=dict(data.get("memory_profile") or {}),
            notes=str(data.get("notes") or ""),
            enabled=bool(data.get("enabled", True)),
            requires_env={str(k): str(v)
                          for k, v in (data.get("requires_env") or {}).items()},
        )

    def to_public_dict(self, *, license_known: bool) -> dict:
        """Serialisable view for the API/UI (no secrets)."""
        return {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "tasks": sorted(self.tasks),
            "modalities": sorted(self.modalities),
            "engine": self.engine,
            "enabled": self.enabled,
            "available": bool(self.enabled and license_known),
            "safety_variants": dict(self.safety_variants),
            "parameters_schema": list(self.parameters_schema),
            "ui": dict(self.ui),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ComponentDescriptor:
    """A refiner / VAE / LoRA / encoder that attaches to a base model."""

    id: str
    kind: str
    compatible_families: frozenset[str]
    license_key: str
    scale_range: Optional[tuple] = None
    safety_variant: bool = False
    format: str = ""
    source: str = ""
    notes: str = ""
    enabled: bool = True
    requires_env: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComponentDescriptor":
        if not isinstance(data, Mapping):
            raise RegistryError(f"component entry must be a mapping, got {type(data).__name__}")
        cid = str(_require(data, "id", "component"))
        where = f"component {cid!r}"
        kind = str(_require(data, "kind", where))
        if kind not in COMPONENT_KINDS:
            raise RegistryError(
                f"{where}: unknown kind {kind!r} (allowed: {sorted(COMPONENT_KINDS)})")
        families = data.get("compatible_families")
        if not families:
            raise RegistryError(f"{where}: compatible_families is required")
        scale = data.get("scale_range")
        if scale is not None:
            if (not isinstance(scale, (list, tuple)) or len(scale) != 2):
                raise RegistryError(f"{where}: scale_range must be [min, max]")
            scale = (float(scale[0]), float(scale[1]))
        return cls(
            id=cid,
            kind=kind,
            compatible_families=frozenset(str(f) for f in families),
            license_key=str(_require(data, "license_key", where)),
            scale_range=scale,
            safety_variant=bool(data.get("safety_variant", False)),
            format=str(data.get("format") or ""),
            source=str(data.get("source") or ""),
            notes=str(data.get("notes") or ""),
            enabled=bool(data.get("enabled", True)),
            requires_env={str(k): str(v)
                          for k, v in (data.get("requires_env") or {}).items()},
        )

    def supports_family(self, family: str) -> bool:
        return family in self.compatible_families

    def to_public_dict(self, *, license_known: bool) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "compatible_families": sorted(self.compatible_families),
            "safety_variant": self.safety_variant,
            "format": self.format,
            "scale_range": list(self.scale_range) if self.scale_range else None,
            "enabled": self.enabled,
            "available": bool(self.enabled and license_known),
            "notes": self.notes,
        }
