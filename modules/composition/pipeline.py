"""
Applying a composition to a diffusion pipeline.

The composition layer validates a spec *before* loading anything
(:mod:`modules.composition.spec`). This module is the other half: it applies
an ordered component stack (LoRA / LyCORIS / VAE / refiner) to a loaded
pipeline and returns a provenance record.

It is written against a duck-typed pipeline (``load_lora_weights`` /
``set_adapters`` / ``vae``), so it is testable without diffusers or weights.
Refiner chaining and alternate VAEs are family-specific; unsupported
operations raise :class:`CompositionError` rather than silently no-op.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .spec import AppliedComponent, CompositionError


@dataclass
class AppliedStack:
    loras: list[tuple] = field(default_factory=list)   # (id, weight)
    vae: Optional[str] = None
    skipped: list[str] = field(default_factory=list)

    def to_provenance(self) -> dict:
        return {
            "loras": [{"id": i, "weight": w} for i, w in self.loras],
            "vae": self.vae,
            "skipped": list(self.skipped),
        }


def _default_vae_factory(descriptor: Any) -> Any:
    from diffusers import AutoencoderKL  # lazy: only needed for a real swap

    return AutoencoderKL.from_pretrained(descriptor.source or descriptor.id)


def apply_components(
    pipeline: Any,
    components: Iterable[AppliedComponent],
    registry: Any,
    *,
    vae_factory: Optional[Callable[[Any], Any]] = None,
) -> AppliedStack:
    """Apply an ordered component stack; return what was applied."""
    stack = AppliedStack()
    lora_names: list[str] = []
    lora_weights: list[float] = []

    for applied in components:
        if not applied.enabled:
            continue
        desc = registry.get_component(applied.id)

        if desc.kind in ("lora", "lycoris"):
            loader = getattr(pipeline, "load_lora_weights", None)
            if not callable(loader):
                raise CompositionError(
                    f"pipeline cannot load LoRA {desc.id!r} "
                    f"(no load_lora_weights)")
            loader(desc.source or desc.id, adapter_name=applied.id)
            weight = 1.0 if applied.weight is None else float(applied.weight)
            stack.loras.append((applied.id, weight))
            lora_names.append(applied.id)
            lora_weights.append(weight)

        elif desc.kind == "vae":
            factory = vae_factory or _default_vae_factory
            pipeline.vae = factory(desc)
            stack.vae = desc.id

        elif desc.kind == "refiner":
            raise CompositionError(
                f"refiner {desc.id!r} (family {desc.compatible_families}) is not "
                f"supported by this pipeline yet; a second-stage pass must be "
                f"implemented for the family")

        else:
            # text_encoder / controlnet / scheduler / rewriter are applied by
            # other layers; record that they were not handled here.
            stack.skipped.append(desc.id)

    setter = getattr(pipeline, "set_adapters", None)
    if lora_names and callable(setter):
        setter(lora_names, lora_weights)

    return stack
