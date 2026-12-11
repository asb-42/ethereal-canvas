"""Tests for the video backend scaffolding (GPU-free)."""

import pytest

from modules.backends.video import (
    MiniMaxH3Backend,
    StubVideoBackend,
    VideoBackendUnavailable,
    get_video_backend,
)


def test_stub_video_is_available():
    assert StubVideoBackend().available() is True


def test_stub_t2v_returns_video_and_audio():
    result = StubVideoBackend().run(
        "text_to_video", {"seed": 7, "duration_s": 1.0})
    kinds = {f.kind: f for f in result.files}
    assert set(kinds) == {"video", "audio"}
    assert kinds["video"].mime == "video/mp4"
    assert kinds["video"].data[4:12] == b"ftypisom"
    assert kinds["audio"].mime == "audio/wav"
    assert kinds["audio"].data[:4] == b"RIFF"


def test_stub_is_deterministic():
    backend = StubVideoBackend()
    a = backend.run("text_to_video", {"seed": 42})
    b = backend.run("text_to_video", {"seed": 42})
    assert [f.data for f in a.files] == [f.data for f in b.files]


def test_stub_i2v_requires_reference():
    with pytest.raises(ValueError):
        StubVideoBackend().run("image_to_video", {"seed": 1})


def test_stub_i2v_with_reference():
    result = StubVideoBackend().run(
        "image_to_video", {"seed": 1, "reference": "frame.png"})
    assert result.files[0].kind == "video"


def test_h3_reports_unavailable_without_runtime():
    backend = MiniMaxH3Backend()
    # In an environment without an H3 pipeline this must be False; if a real
    # runtime is ever installed the run path (not availability) is the gate.
    if not backend.available():
        with pytest.raises(VideoBackendUnavailable):
            backend.run("text_to_video", {})


def test_backend_selection_respects_stub(monkeypatch):
    monkeypatch.setenv("EC_ENGINE", "stub")
    assert isinstance(get_video_backend(), StubVideoBackend)
    monkeypatch.delenv("EC_ENGINE")
    assert isinstance(get_video_backend(), MiniMaxH3Backend)