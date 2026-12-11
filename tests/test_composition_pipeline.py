"""Tests for applying a component stack to a (fake) pipeline."""

import pytest

from modules.composition.pipeline import apply_components
from modules.composition.spec import AppliedComponent, CompositionError
from modules.registry import Registry
from modules.registry import store as store_mod


def _registry():
    return Registry.from_data({
        "components": [
            {"id": "demo/lora-a", "kind": "lora",
             "compatible_families": ["fam"], "license_key": "org/x",
             "scale_range": [0.0, 1.5], "source": "demo://lora-a"},
            {"id": "demo/lora-b", "kind": "lora",
             "compatible_families": ["fam"], "license_key": "org/x",
             "source": "demo://lora-b"},
            {"id": "demo/vae", "kind": "vae",
             "compatible_families": ["fam"], "license_key": "org/x",
             "source": "demo://vae"},
            {"id": "demo/refiner", "kind": "refiner",
             "compatible_families": ["fam"], "license_key": "org/x"},
            {"id": "demo/tok", "kind": "text_encoder",
             "compatible_families": ["fam"], "license_key": "org/x"},
        ],
    }, allow_override=False)


@pytest.fixture(autouse=True)
def _permit(monkeypatch):
    monkeypatch.setattr(store_mod, "license_permitted", lambda key: True)


class FakePipeline:
    def __init__(self):
        self.loaded = []
        self.adapters = None
        self.vae = "original-vae"

    def load_lora_weights(self, path, adapter_name=None):
        self.loaded.append((path, adapter_name))

    def set_adapters(self, names, weights):
        self.adapters = (names, weights)


def test_applies_loras_in_order_with_weights():
    pipe = FakePipeline()
    stack = apply_components(pipe, [
        AppliedComponent(id="demo/lora-a", weight=0.8, order=0),
        AppliedComponent(id="demo/lora-b", weight=1.2, order=1),
    ], _registry())
    assert pipe.loaded == [("demo://lora-a", "demo/lora-a"),
                           ("demo://lora-b", "demo/lora-b")]
    assert pipe.adapters == (["demo/lora-a", "demo/lora-b"], [0.8, 1.2])
    assert stack.to_provenance()["loras"] == [
        {"id": "demo/lora-a", "weight": 0.8},
        {"id": "demo/lora-b", "weight": 1.2},
    ]


def test_vae_swap_uses_factory():
    pipe = FakePipeline()
    stack = apply_components(pipe, [AppliedComponent(id="demo/vae")],
                             _registry(), vae_factory=lambda d: f"vae:{d.source}")
    assert pipe.vae == "vae:demo://vae"
    assert stack.vae == "demo/vae"


def test_disabled_component_is_skipped():
    pipe = FakePipeline()
    stack = apply_components(pipe, [
        AppliedComponent(id="demo/lora-a", weight=0.5, enabled=False),
    ], _registry())
    assert pipe.loaded == [] and stack.loras == []


def test_refiner_is_explicitly_unsupported():
    with pytest.raises(CompositionError):
        apply_components(FakePipeline(), [AppliedComponent(id="demo/refiner")],
                         _registry())


def test_pipeline_without_lora_support_fails_loudly():
    class NoLora:
        vae = "v"

    with pytest.raises(CompositionError):
        apply_components(NoLora(), [AppliedComponent(id="demo/lora-a")],
                         _registry())


def test_other_component_kinds_are_recorded_as_skipped():
    pipe = FakePipeline()
    stack = apply_components(pipe, [AppliedComponent(id="demo/tok")], _registry())
    assert stack.skipped == ["demo/tok"]
