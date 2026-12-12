"""GPU-free tests for the programmatic API (modules/api/server.py).

The real BackendAdapter is replaced with a tiny stub that writes a PNG,
so these run anywhere without weights or a GPU.
"""

import io
import os
import tempfile
from pathlib import Path

import pytest

os.environ["EC_API_TOKEN"] = "test-secret"
# Keep the asset library out of the operator's real runtime/assets directory.
os.environ.setdefault("EC_ASSET_ROOT", tempfile.mkdtemp(prefix="ec-assets-"))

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
# A persistent TestClient (context-managed) runs the app lifespan and keeps a
# single event loop for the whole module, so the job-queue worker survives
# across requests. Without it, each request gets its own loop and queued jobs
# never finish.
_client_ctx = TestClient(srv.app)
client = _client_ctx.__enter__()
AUTH = {"Authorization": "Bearer test-secret"}


def teardown_module(module):  # noqa: ANN001  (pytest hook)
    _client_ctx.__exit__(None, None, None)


def test_health_requires_token():
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = client.get("/health", headers=AUTH)
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_models_expose_license_and_tags_endpoint():
    models = client.get("/v1/models", headers=AUTH).json()["registry"]["models"]
    qwen = next(m for m in models if m["id"] == "Qwen/Qwen-Image-2.1")
    assert qwen["license"]["name"]
    assert qwen["license"]["url"]
    assert isinstance(qwen["license"]["accepted"], bool)
    assert isinstance(client.get("/v1/assets/tags", headers=AUTH).json()["tags"], list)


def test_catalog_license_and_accept(monkeypatch, tmp_path):
    from modules.runtime import model_access

    monkeypatch.setattr(model_access, "ACCEPTANCE_FILE", tmp_path / "acc.json")

    info = client.get("/v1/catalog/license?id=ethereal/demo", headers=AUTH).json()
    assert info["license"]["known"] is True
    assert info["license"]["name"]

    r = client.post("/v1/catalog/accept", headers=AUTH, json={"id": "ethereal/demo"})
    assert r.status_code == 200, r.text
    assert r.json()["accepted"]["accepted_at"]

    again = client.get("/v1/catalog/license?id=ethereal/demo", headers=AUTH).json()
    assert again["license"]["accepted"] is True


def test_catalog_accept_allows_reviewed_and_unverified_models(monkeypatch, tmp_path):
    from modules.runtime import model_access

    monkeypatch.setattr(model_access, "ACCEPTANCE_FILE", tmp_path / "acc.json")

    # H3's terms are now verified, so its licence name is shown and accepts.
    h3 = client.get("/v1/catalog/license?id=MiniMaxAI/MiniMax-H3",
                    headers=AUTH).json()
    assert "MiniMax" in h3["license"]["name"]
    assert client.post("/v1/catalog/accept", headers=AUTH,
                       json={"id": "MiniMaxAI/MiniMax-H3"}).status_code == 200

    # An unlisted model is not a dead end: it can be accepted explicitly and
    # the record says the licence name was not verified here.
    unknown = client.get("/v1/catalog/license?id=someone/unlisted", headers=AUTH).json()
    assert unknown["license"]["known"] is False
    assert unknown["license"]["url"].endswith("someone/unlisted")
    r = client.post("/v1/catalog/accept", headers=AUTH,
                    json={"id": "someone/unlisted"})
    assert r.status_code == 200, r.text
    assert r.json()["accepted"]["verified"] is False
    assert client.get("/v1/catalog/license?id=someone/unlisted",
                      headers=AUTH).json()["license"]["accepted"] is True


def test_model_manager_scans_and_links(tmp_path, monkeypatch):
    from modules.runtime import model_store

    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setattr(model_store, "STORE_ROOT", store)
    monkeypatch.setattr(model_store, "SOURCES_FILE", tmp_path / "sources.json")

    repo = tmp_path / "hub" / "models--Acme--Widget"
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model_index.json").write_text("{}")
    weight = snap / "transformer" / "diffusion_pytorch_model.safetensors"
    weight.parent.mkdir()
    with weight.open("wb") as handle:
        handle.truncate(1024 ** 3 + 1)

    assert client.post("/v1/model-manager/roots", headers=AUTH,
                       json={"path": str(tmp_path / "hub")}).status_code == 200
    scan = client.post("/v1/model-manager/scan", headers=AUTH).json()
    found = next(m for m in scan["models"] if m["id"] == "Acme/Widget")
    assert found["layout"] == "hf"
    assert found["license"]["known"] is False

    adopted = client.post("/v1/model-manager/adopt", headers=AUTH,
                          json={"id": "Acme/Widget", "path": found["path"]})
    assert adopted.status_code == 200, adopted.text
    assert Path(adopted.json()["adopted"]["link"]).is_symlink()

    state = client.get("/v1/model-manager", headers=AUTH).json()
    assert "Acme/Widget" in state["adopted"]

    removed = client.post("/v1/model-manager/unadopt", headers=AUTH,
                          json={"id": "Acme/Widget"})
    assert removed.status_code == 200
    assert removed.json()["removed"] is True


def test_spa_is_served_when_built():
    # frontend/dist is committed, so the app is mounted at "/".
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")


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


def test_assets_upload_list_patch_delete():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "purple").save(buf, format="PNG")
    buf.seek(0)
    r = client.post("/v1/assets", headers=AUTH,
                    files={"file": ("purple.png", buf, "image/png")})
    assert r.status_code == 201, r.text
    asset = r.json()["asset"]
    aid = asset["id"]
    assert asset["kind"] == "image"

    listing = client.get("/v1/assets?kind=image", headers=AUTH).json()
    assert any(a["id"] == aid for a in listing["assets"])

    patched = client.patch(
        f"/v1/assets/{aid}", headers=AUTH,
        json={"add_tags": ["purple"], "pinned": True}).json()["asset"]
    assert "purple" in patched["tags"]
    tagged = client.get("/v1/assets?tag=purple", headers=AUTH).json()["assets"]
    assert [a["id"] for a in tagged] == [aid]

    assert client.get(f"/v1/assets/{aid}/lineage", headers=AUTH).json()["ancestors"] == []
    assert client.get(f"/v1/assets/{aid}/file", headers=AUTH).status_code == 200

    assert client.delete(f"/v1/assets/{aid}", headers=AUTH).status_code == 200
    remaining = client.get("/v1/assets", headers=AUTH).json()["assets"]
    assert all(a["id"] != aid for a in remaining)


def test_asset_reproduce_records_lineage(monkeypatch):
    monkeypatch.setenv("EC_ENGINE", "stub")
    r = client.post("/v1/jobs", headers=AUTH,
                    json={"task": "text_to_image", "prompt": "repro me", "seed": 11})
    job = _wait_job(r.json()["job"]["id"])
    aid = job["result"]["asset_id"]
    assert aid

    params = client.get(f"/v1/assets/{aid}/parameters", headers=AUTH).json()
    assert params["parameters"]["prompt"] == "repro me"

    rep = client.post(f"/v1/assets/{aid}/reproduce", headers=AUTH)
    assert rep.status_code == 202, rep.text
    assert rep.json()["reproduced_from"] == aid
    child = _wait_job(rep.json()["job"]["id"])
    assert child["status"] == "done"
    # Deterministic reproduce + content addressing: the same prompt/seed yields
    # identical bytes, so it dedupes to the same asset (no duplicate blob).
    assert child["result"]["asset_id"] == aid

    # A *different* generation gets a distinct asset and recordable lineage.
    r2 = client.post("/v1/jobs", headers=AUTH,
                     json={"task": "text_to_image", "prompt": "different scene", "seed": 99})
    other = _wait_job(r2.json()["job"]["id"])
    assert other["result"]["asset_id"] != aid


def test_job_with_component_stack_records_provenance(monkeypatch):
    monkeypatch.setenv("EC_ENGINE", "stub")
    from modules.registry import store as registry_store

    registry_store.reset_default_registry()  # pick up the stub-gated demo entries
    body = {
        "task": "text_to_image",
        "model": "ethereal/ethereal-demo",
        "prompt": "component stack",
        "seed": 5,
        "components": [
            {"id": "ethereal/demo-lora-a", "weight": 0.9, "order": 0},
            {"id": "ethereal/demo-lora-b", "weight": 1.1, "order": 1},
            {"id": "ethereal/demo-vae", "order": 2},
            {"id": "ethereal/demo-refiner", "order": 3},
        ],
    }
    r = client.post("/v1/jobs", headers=AUTH, json=body)
    assert r.status_code == 202, r.text
    job = _wait_job(r.json()["job"]["id"])
    assert job["status"] == "done", job
    aid = job["result"]["asset_id"]
    params = client.get(f"/v1/assets/{aid}/parameters", headers=AUTH).json()["parameters"]
    assert params["model_id"] == "ethereal/ethereal-demo"
    assert [c["id"] for c in params["components"]] == [
        "ethereal/demo-lora-a", "ethereal/demo-lora-b",
        "ethereal/demo-vae", "ethereal/demo-refiner",
    ]
    # the stack is replayed on reproduce
    rep = client.post(f"/v1/assets/{aid}/reproduce", headers=AUTH)
    assert rep.status_code == 202, rep.text
    child = _wait_job(rep.json()["job"]["id"])
    child_params = client.get(
        f"/v1/assets/{child['result']['asset_id']}/parameters", headers=AUTH
    ).json()["parameters"]
    assert [c["id"] for c in child_params["components"]] == [
        "ethereal/demo-lora-a", "ethereal/demo-lora-b",
        "ethereal/demo-vae", "ethereal/demo-refiner",
    ]


def test_asset_thumb_export_import():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    buf.seek(0)
    aid = client.post("/v1/assets", headers=AUTH,
                      files={"file": ("t.png", buf, "image/png")}).json()["asset"]["id"]

    thumb = client.get(f"/v1/assets/{aid}/thumb", headers=AUTH)
    assert thumb.status_code in (200, 404)  # 404 only if the build lacks WebP
    if thumb.status_code == 200:
        assert thumb.headers["content-type"].startswith("image/webp")

    export = client.get("/v1/assets/export", headers=AUTH)
    assert export.status_code == 200
    assert export.headers["content-type"] == "application/zip"

    imported = client.post(
        "/v1/assets/import", headers=AUTH,
        files={"file": ("assets.zip", export.content, "application/zip")})
    assert imported.status_code == 201, imported.text
    assert imported.json()["imported"] >= 1


def test_edit_records_lineage_from_a_reference(monkeypatch):
    monkeypatch.setenv("EC_ENGINE", "stub")
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    buf.seek(0)
    parent = client.post("/v1/assets", headers=AUTH,
                         files={"file": ("p.png", buf, "image/png")}).json()["asset"]["id"]
    buf.seek(0)
    r = client.post("/v1/edit", headers=AUTH,
                    files={"image": ("p.png", buf, "image/png")},
                    data={"prompt": "make it dusk", "lineage": parent})
    assert r.status_code == 200, r.text
    child = r.json()["asset_id"]
    assert child
    lineage = client.get(f"/v1/assets/{child}/lineage", headers=AUTH).json()
    ancestors = [x for level in lineage["ancestors"] for x in level]
    assert parent in ancestors


def test_unknown_component_is_rejected(monkeypatch):
    monkeypatch.setenv("EC_ENGINE", "stub")
    from modules.registry import store as registry_store

    registry_store.reset_default_registry()
    r = client.post("/v1/jobs", headers=AUTH, json={
        "task": "text_to_image", "prompt": "x",
        "components": [{"id": "ethereal/nope"}]})
    assert r.status_code == 422, r.text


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
