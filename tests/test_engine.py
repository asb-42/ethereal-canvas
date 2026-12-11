"""Tests for the engine layer: registration, selection, stub, hardware."""

import pytest

from modules.engine import EngineManager, NoEngineError, default_manager
from modules.engine import forced_engine_key
from modules.engine.hardware import HardwareProfile, probe
from modules.engine.protocol import (
    EngineCapabilities,
    LoadedModel,
    RunRequest,
    RunResult,
)
from modules.engine.stub import StubEngine


class FakeEngine:
    def __init__(self, key, tasks, *, auto=True, avail=True, modalities=("text",)):
        self.key = key
        self.auto_selectable = auto
        self._avail = avail
        self.capabilities = EngineCapabilities(
            engine=key, tasks=frozenset(tasks),
            modalities=frozenset(modalities),
            device_kinds=frozenset({"cpu"}))

    def available(self):
        return self._avail

    def load(self, spec):
        return LoadedModel(engine=self.key, model_id="x")

    def unload(self, handle):
        pass

    def run(self, handle, request, progress=None, cancel=None):
        return RunResult(assets=[], engine=self.key)

    def describe(self):
        return {"engine": self.key}


# ------------------------------------------------------------------ selection
def test_explicit_engine_key_wins():
    mgr = EngineManager([FakeEngine("a", {"text_to_image"}),
                         FakeEngine("b", {"text_to_image"})])
    assert mgr.select(engine_key="b", tasks=("text_to_image",)).key == "b"


def test_capability_coverage_selects_engine():
    mgr = EngineManager([FakeEngine("img", {"text_to_image"}),
                         FakeEngine("vid", {"text_to_video"})])
    assert mgr.select(tasks=("text_to_video",)).key == "vid"


def test_unavailable_engine_is_not_selected():
    mgr = EngineManager([FakeEngine("down", {"text_to_image"}, avail=False),
                         FakeEngine("up", {"text_to_image"})])
    assert mgr.select(tasks=("text_to_image",)).key == "up"


def test_non_auto_selectable_is_never_auto_chosen():
    mgr = EngineManager([FakeEngine("stubby", {"text_to_image"}, auto=False)])
    with pytest.raises(NoEngineError):
        mgr.select(tasks=("text_to_image",))
    # but explicit selection still works
    assert mgr.select(engine_key="stubby", tasks=("text_to_image",)).key == "stubby"


def test_no_engine_raises_when_nothing_covers():
    mgr = EngineManager([FakeEngine("img", {"text_to_image"})])
    with pytest.raises(NoEngineError):
        mgr.select(tasks=("text_to_video",))


def test_explicit_unavailable_engine_raises():
    mgr = EngineManager([FakeEngine("down", {"text_to_image"}, avail=False)])
    with pytest.raises(NoEngineError):
        mgr.select(engine_key="down", tasks=("text_to_image",))


# ---------------------------------------------------------------------- stub
def test_stub_is_deterministic_per_seed():
    eng = StubEngine()
    handle = eng.load(object())
    a = eng.run(handle, RunRequest(task="text_to_video", prompt="x", seed=7))
    b = eng.run(handle, RunRequest(task="text_to_video", prompt="y", seed=7))
    c = eng.run(handle, RunRequest(task="text_to_video", prompt="x", seed=8))
    assert a.assets[0].data == b.assets[0].data
    assert a.assets[0].data != c.assets[0].data
    assert a.assets[0].mime == "video/mp4"


def test_stub_image_task_returns_png():
    eng = StubEngine()
    res = eng.run(eng.load(object()),
                  RunRequest(task="text_to_image", prompt="x", seed=1))
    assert res.assets[0].mime == "image/png"
    assert res.assets[0].data[:8] == b"\x89PNG\r\n\x1a\n"


def test_default_manager_registers_stub_and_diffusers():
    keys = set(default_manager().engines)
    assert {"diffusers", "stub"} <= keys


# ------------------------------------------------------------------ hardware
def test_probe_returns_profile():
    hw = probe()
    assert isinstance(hw, HardwareProfile)
    assert hw.cpu_count >= 1
    assert hw.disk_free_bytes >= 0
    assert isinstance(hw.as_dict(), dict)
    assert hw.target_tier in {"dgx-spark", "mac-studio", "unknown"}


def test_forced_engine_key_reads_env(monkeypatch):
    monkeypatch.setenv("EC_ENGINE", "stub")
    assert forced_engine_key() == "stub"
    monkeypatch.setenv("EC_ENGINE", "auto")
    assert forced_engine_key() is None
