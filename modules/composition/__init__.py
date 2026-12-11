"""
Composition layer: base model + ordered component stack -> validated spec.

See ``docs/plans/01-target-architecture.md`` §4.3 and
``docs/plans/03-models-video-components.md`` §4.
"""

from .spec import (
    AppliedComponent,
    CompositionError,
    CompositionSpec,
    resource_warnings,
    validate,
    validate_or_raise,
)

__all__ = [
    "AppliedComponent",
    "CompositionError",
    "CompositionSpec",
    "resource_warnings",
    "validate",
    "validate_or_raise",
]
