"""Tests for the declarative model/component registry (GPU-free)."""

import pytest

from modules.registry import Registry, RegistryError, default_registry
from modules.registry import store as store_mod


# --------------------------------------------------------------------- builtin
def test_builtin_loads_with_expected_models():
    reg = default_registry()
    assert "Qwen/Qwen-Image-2.1" in reg.models
    assert "Qwen/Qwen-Image-2512" in reg.models
    assert "Qwen/Qwen-Image-Edit-2511" in reg.models


def test_builtin_marks_planned_video_model_disabled():
    reg = default_registry()
    h3 = reg.get_model("MiniMaxAI/MiniMax-H3")
    assert h3.enabled is False
    assert "text_to_video" in h3.tasks
    assert "image_to_video" in h3.tasks
    assert {"text", "image", "video", "audio"} <= h3.modalities


def test_models_for_task_excludes_disabled_by_default():
    reg = default_registry()
    assert reg.models_for("text_to_video") == []
    assert [m.id for m in reg.models_for("text_to_video", enabled_only=False)] == [
        "MiniMaxAI/MiniMax-H3"]


def test_abliterated_encoder_is_registered_as_safety_variant():
    reg = default_registry()
    heretic = reg.get_component("pottokao/Qwen-Image-2.1-Text-Encoder-Heretic")
    assert heretic.kind == "text_encoder"
    assert heretic.safety_variant is True
    assert heretic.supports_family("qwen-image-2.1")


# --------------------------------------------------------------------- parsing
def _model(**over):
    base = {
        "id": "org/model", "name": "Model", "family": "fam",
        "tasks": ["text_to_image"], "modalities": ["text", "image"],
        "engine": "diffusers", "license_key": "org/model",
    }
    base.update(over)
    return base


def test_unknown_task_is_rejected():
    with pytest.raises(RegistryError):
        Registry.from_data({"models": [_model(tasks=["telekinesis"])]})


def test_unknown_component_kind_is_rejected():
    with pytest.raises(RegistryError):
        Registry.from_data({"components": [{
            "id": "org/x", "kind": "magic", "license_key": "org/x",
            "compatible_families": ["fam"]}]})


def test_duplicate_id_is_rejected():
    with pytest.raises(RegistryError):
        Registry.from_data({"models": [_model(), _model()]})


def test_allow_override_replaces_by_id(monkeypatch):
    monkeypatch.setattr(store_mod, "license_permitted", lambda key: True)
    reg = Registry.from_data(
        {"models": [_model(name="A"), _model(name="B")]},
        allow_override=True)
    assert reg.get_model("org/model").name == "B"


# --------------------------------------------------------------------- licence
def test_enabled_model_with_unpermitted_licence_is_rejected(monkeypatch):
    monkeypatch.setattr(store_mod, "license_permitted", lambda key: False)
    with pytest.raises(RegistryError):
        Registry.from_data({"models": [_model(enabled=True)]})


def test_disabled_model_with_unpermitted_licence_is_allowed(monkeypatch):
    monkeypatch.setattr(store_mod, "license_permitted", lambda key: False)
    reg = Registry.from_data({"models": [_model(enabled=False)]})
    assert reg.get_model("org/model").enabled is False


def test_requires_env_gates_demo_entries(monkeypatch):
    monkeypatch.delenv("EC_ENGINE", raising=False)
    assert "ethereal/ethereal-demo" not in Registry.load().models
    assert "ethereal/demo-lora-a" not in Registry.load().components
    monkeypatch.setenv("EC_ENGINE", "stub")
    reg = Registry.load()
    assert "ethereal/ethereal-demo" in reg.models
    assert "ethereal/demo-refiner" in reg.components


def test_public_dict_reports_availability(monkeypatch):
    monkeypatch.setattr(store_mod, "license_permitted",
                        lambda key: key == "org/ok")
    reg = Registry.from_data({"models": [
        _model(id="org/ok", license_key="org/ok"),
        _model(id="org/no", license_key="org/no", enabled=False),
    ]})
    by_id = {m["id"]: m for m in reg.to_public_dict()["models"]}
    assert by_id["org/ok"]["available"] is True
    assert by_id["org/no"]["available"] is False
