"""GPU-free tests for the programmatic API (modules/api/server.py).

The real BackendAdapter is replaced with a tiny stub that writes a PNG,
so these run anywhere without weights or a GPU.
"""

import io
import os

import pytest

os.environ["EC_API_TOKEN"] = "test-secret"

# FastAPI is an optional runtime dependency; skip rather than error when the
# environment does not carry it.
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from PIL import Image

import modules.api.server as srv


class _StubAdapter:
    t2i_model = "stub-t2i"
    edit_model = "stub-edit"

    def get_model_info(self):
        return {"t2i_model": self.t2i_model, "edit_model": self.edit_model}

    def generate(self, prompt, **kwargs):
        from modules.runtime.paths import OUTPUTS_DIR

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUTS_DIR / "api_test.png"
        Image.new("RGB", (64, 64), "white").save(path)
        return str(path)

    def edit(self, prompt, input_path, **kwargs):
        return self.generate(prompt)


srv._adapter = _StubAdapter()
client = TestClient(srv.app)
AUTH = {"Authorization": "Bearer test-secret"}


def test_health_requires_token():
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = client.get("/health", headers=AUTH)
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_generate_and_download():
    r = client.post(
        "/v1/generate",
        headers=AUTH,
        json={"prompt": "flat vector illustration of a greenhouse", "width": 512, "height": 512},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "success"
    assert body["download_url"].startswith("/v1/files/")
    dl = client.get(body["download_url"], headers=AUTH)
    assert dl.status_code == 200


def test_generate_validates_dimensions():
    r = client.post("/v1/generate", headers=AUTH, json={"prompt": "x", "width": 512})
    assert r.status_code == 422
    r = client.post(
        "/v1/generate", headers=AUTH, json={"prompt": "x", "width": 500, "height": 512}
    )
    assert r.status_code == 422


def test_edit_multipart():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
    buf.seek(0)
    r = client.post(
        "/v1/edit",
        headers=AUTH,
        files={"image": ("in.png", buf, "image/png")},
        data={"prompt": "make it dusk"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "success"


def test_files_rejects_traversal():
    r = client.get("/v1/files/%2E%2E%2Fsecret", headers=AUTH)
    assert r.status_code in (400, 404)


# ------------------------------------------------------------------ job queue
def _wait_job(job_id, tries=200):
    import time

    for _ in range(tries):
        r = client.get(f"/v1/jobs/{job_id}", headers=AUTH)
        assert r.status_code == 200, r.text
        job = r.json()["job"]
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish in time")


def test_jobs_submit_generate_and_list():
    r = client.post("/v1/jobs", headers=AUTH,
                    json={"prompt": "queue me", "task": "text_to_image"})
    assert r.status_code == 202, r.text
    job_id = r.json()["job"]["id"]
    job = _wait_job(job_id)
    assert job["status"] == "done", job
    listing = client.get("/v1/jobs", headers=AUTH).json()["jobs"]
    assert any(j["id"] == job_id for j in listing)


def test_jobs_events_terminal_returns_snapshot():
    r = client.post("/v1/jobs", headers=AUTH, json={"prompt": "events"})
    job_id = r.json()["job"]["id"]
    _wait_job(job_id)
    ev = client.get(f"/v1/jobs/{job_id}/events", headers=AUTH)
    assert ev.status_code == 200
    assert "snapshot" in ev.text


def test_jobs_unknown_job_is_404():
    assert client.get("/v1/jobs/nope", headers=AUTH).status_code == 404
    assert client.post("/v1/jobs/nope/cancel", headers=AUTH).status_code == 404


def test_jobs_list_rejects_bad_status_filter():
    r = client.get("/v1/jobs?status=bogus", headers=AUTH)
    assert r.status_code == 422


def test_video_job_with_stub_engine(monkeypatch):
    monkeypatch.setenv("EC_ENGINE", "stub")
    r = client.post(
        "/v1/jobs",
        headers=AUTH,
        json={"task": "text_to_video", "prompt": "a paper boat", "duration_s": 1, "seed": 1},
    )
    assert r.status_code == 202, r.text
    job = _wait_job(r.json()["job"]["id"])
    assert job["status"] == "done", job
    files = job["result"]["files"]
    video = next(f for f in files if f["kind"] == "video")
    assert video["mime"] == "video/mp4"
    download = client.get(f"/v1/files/{video['filename']}", headers=AUTH)
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("video/mp4")
