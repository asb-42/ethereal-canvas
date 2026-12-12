"""
Declarative model and component registry.

See ``docs/plans/03-models-video-components.md`` §1. Importing this package is
cheap (no torch, no diffusers); the shipped descriptors live in
``builtin.yaml``.
"""

from .schema import (
    COMPONENT_KINDS,
    ComponentDescriptor,
    ModelDescriptor,
    RegistryError,
)
from .store import (
    Registry,
    default_registry,
    license_info,
    license_permitted,
    reset_default_registry,
)

__all__ = [
    "COMPONENT_KINDS",
    "ComponentDescriptor",
    "ModelDescriptor",
    "RegistryError",
    "Registry",
    "default_registry",
    "license_info",
    "license_permitted",
    "reset_default_registry",
]
