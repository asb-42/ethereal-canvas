"""Tests for composition validation (base + component stack)."""

import pytest

from modules.composition import (
    CompositionError,
    CompositionSpec,
    resource_warnings,
    validate,
    validate_or_raise,
)
from modules.engine.protocol import EngineCapabilities
from modules.registry import Registry
from modules.registry import store as store_mod


def _registry():
    return Registry.from_data({
        "models": [{
            "id": "org/base", "name": "Base", "family": "fam",
            "tasks": ["text_to_image", "edit"],
            "modalities": ["text", "image"],
            "engine": "diffusers", "license_key": "org/base",
            "memory_profile": {"peak_gib": 120},
        }, {
            "id": "org/planned", "name": "Planned", "family": "fam",
            "tasks": ["text_to_video"], "modalities": ["text", "video"],
            "engine": "diffusers", "license_key": "org/planned",
            "enabled": False,
        }],
        "components": [{
            "id": "org/lora", "kind": "lora",
            "compatible_families": ["fam"], "license_key": "org/lora",
            "scale_range": [0.0, 1.0],
        }, {
            "id": "org/other-lora", "kind": "lora",
            "compatible_families": ["other"], "license_key": "org/lora",
        }],
    }, allow_override=False)


@pytest.fixture(autouse=True)
def _permit_all_licences(monkeypatch):
    # Keep the tests independent of the operator's real acceptance store.
    monkeypatch.setattr(store_mod, "license_permitted", lambda key: True)


def test_valid_spec_has_no_errors():
    spec = CompositionSpec.from_dict({
        "base_model": "org/base", "task": "text_to_image",
        "components": [{"id": "org/lora", "weight": 0.7, "order": 1}],
    })
    assert validate(spec, _registry(), check_licenses=False) == []


def test_unknown_base_model():
    spec = CompositionSpec.from_dict({"base_model": "nope", "task": "edit"})
    errors = validate(spec, _registry(), check_licenses=False)
    assert errors and "unknown model" in errors[0]


def test_unsupported_task():
    spec = CompositionSpec.from_dict({"base_model": "org/base", "task": "inpaint"})
    errors = validate(spec, _registry(), check_licenses=False)
    assert any("does not support task" in e for e in errors)


def test_planned_model_is_rejected():
    spec = CompositionSpec.from_dict(
        {"base_model": "org/planned", "task": "text_to_video"})
    errors = validate(spec, _registry(), check_licenses=False)
    assert any("planned/disabled" in e for e in errors)


def test_incompatible_component_family():
    spec = CompositionSpec.from_dict({
        "base_model": "org/base", "task": "edit",
        "components": [{"id": "org/other-lora"}],
    })
    errors = validate(spec, _registry(), check_licenses=False)
    assert any("not compatible with family" in e for e in errors)


def test_weight_outside_scale_range():
    spec = CompositionSpec.from_dict({
        "base_model": "org/base", "task": "edit",
        "components": [{"id": "org/lora", "weight": 5.0}],
    })
    errors = validate(spec, _registry(), check_licenses=False)
    assert any("outside" in e for e in errors)


def test_engine_capability_gate():
    spec = CompositionSpec.from_dict(
        {"base_model": "org/base", "task": "text_to_image"})
    caps = EngineCapabilities(
        engine="video-only", tasks=frozenset({"text_to_video"}),
        modalities=frozenset({"text", "video"}), device_kinds=frozenset({"cpu"}))
    errors = validate(spec, _registry(), check_licenses=False, engine_caps=caps)
    assert any("cannot run task" in e for e in errors)


def test_validate_or_raise_raises_with_message():
    spec = CompositionSpec.from_dict({"base_model": "nope", "task": "edit"})
    with pytest.raises(CompositionError):
        validate_or_raise(spec, _registry(), check_licenses=False)


def test_ordered_components_is_stable_by_order():
    spec = CompositionSpec.from_dict({
        "base_model": "org/base", "task": "edit",
        "components": [
            {"id": "org/lora", "order": 2},
            {"id": "org/lora", "order": 1},
        ],
    })
    assert [c.order for c in spec.ordered_components()] == [1, 2]


def test_resource_warning_when_peak_exceeds_memory():
    class HW:
        total_memory_bytes = 60 * 1024 ** 3

    spec = CompositionSpec.from_dict(
        {"base_model": "org/base", "task": "edit"})
    warnings = resource_warnings(spec, _registry(), HW())
    assert warnings and "unload/reload" in warnings[0]
