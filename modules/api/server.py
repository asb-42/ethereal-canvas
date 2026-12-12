"""Programmatic HTTP API for Ethereal Canvas (AI/agentic users).

Serves both the application's own Vue UI (``frontend/dist``, mounted at ``/``)
and a headless REST/SSE API. It wraps the same :class:`BackendAdapter` the app
uses, so generation and editing are available programmatically::

    EC_API_TOKEN=secret EC_PYTHON=.venv-qi21/bin/python ./scripts/run_api.sh
    curl -H "Authorization: Bearer secret" http://127.0.0.1:7861/health
    curl -H "Authorization: Bearer secret" -X POST http://127.0.0.1:7861/v1/generate \\
      -H 'Content-Type: application/json' \\
      -d '{"prompt": "flat vector illustration of a greenhouse, diagram style"}'

Auth: Bearer token from ``EC_API_TOKEN``. When the variable is unset or
empty the API is open (logged as a warning); set it whenever the port is
reachable beyond localhost.

Concurrency: generations hold a single async lock, mirroring the UI's
single-flight guard (one resident pipeline, ~95-119 GiB peak). Concurrent
callers queue instead of OOMing the box.

Responses return JSON with a ``download_url`` (``GET /v1/files/{name}``).
Pass ``?inline=true`` to also embed ``image_base64``.

Queued jobs: ``POST /v1/jobs`` enqueues work (one job runs at a time), with
``/v1/jobs``, ``/v1/jobs/{id}``, ``/v1/jobs/{id}/events`` (SSE) and
``/cancel`` / ``/retry``. ``/v1/generate`` and ``/v1/edit`` are blocking sugar
over the same queue.

When ``frontend/dist`` exists it is served at ``/`` (the Vue SPA); otherwise
the server is API-only.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from contextlib import asynccontextmanager

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from modules.api.jobs import (
    CANCELLED,
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    TERMINAL,
    JobManager,
    JobNotFound,
    QueueFull,
)

log = logging.getLogger("ethereal_canvas.api")

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- config

API_HOST = os.environ.get("EC_API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("EC_API_PORT", "7861"))


def expected_token() -> str:
    """Bearer token the API requires (empty = open, warn at startup)."""
    return os.environ.get("EC_API_TOKEN", "")


_bearer = HTTPBearer(auto_error=False)


def require_token(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> None:
    expected = expected_token()
    if not expected:
        return
    got = creds.credentials if creds else ""
    if not got or got != expected:
        raise HTTPException(
            status_code=401,
            detail="missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------- backend

_adapter: Any = None
_manager: Optional["JobManager"] = None
_open_warned = False


def get_adapter() -> Any:
    """Lazily build the shared BackendAdapter (same config as the UI)."""
    global _adapter
    if _adapter is None:
        from modules.backends.adapter import BackendAdapter
        from modules.runtime.paths import load_model_config

        _adapter = BackendAdapter(load_model_config())
        _adapter.load()  # lazy: real weights load on first use
    return _adapter


def reset_adapter_for_tests() -> None:
    """Drop the cached adapter (tests only)."""
    global _adapter
    _adapter = None


_asset_store: Any = None


def get_asset_store() -> Any:
    """The shared asset library (content-addressed store + index)."""
    global _asset_store
    if _asset_store is None:
        from modules.assets.store import default_store
        _asset_store = default_store()
    return _asset_store


def reset_asset_store_for_tests() -> None:
    """Drop the cached asset store (tests only)."""
    global _asset_store
    _asset_store = None


# ---------------------------------------------------------------- downloads
_downloads: dict[str, dict] = {}
_downloads_lock = threading.Lock()


def _item_present(item_id: str) -> bool:
    try:
        from modules.runtime.downloader import model_present
        return model_present(item_id)
    except Exception:
        return False


def _start_download(item_id: str) -> dict:
    """Start (or return) a background weight download for a catalog item."""
    with _downloads_lock:
        existing = _downloads.get(item_id)
        if existing and existing.get("status") == "downloading":
            return existing
        state = {"id": item_id, "status": "downloading",
                 "message": "starting…", "present": False,
                 "started": time.time()}
        _downloads[item_id] = state

    def work() -> None:
        try:
            from modules.runtime.downloader import download_model
            ok = download_model(item_id, log=lambda m: state.update(message=m))
            state["status"] = "done" if ok else "error"
            state["present"] = ok
            state["message"] = "complete" if ok else "incomplete"
        except Exception as exc:  # noqa: BLE001  (report, don't crash)
            state["status"] = "error"
            state["message"] = str(exc)

    threading.Thread(target=work, daemon=True,
                     name=f"download-{item_id}").start()
    return state


# ---------------------------------------------------------------- job queue

#: Spec keys forwarded verbatim to the adapter, when present.
_FORWARD_KEYS = (
    "text_encoder", "width", "height", "negative_prompt", "num_steps",
    "seed", "output_resolution", "prompt_rewrite",
)

#: Parameters that may be replayed when reproducing an asset.
_REPRO_KEYS = frozenset(
    (*_FORWARD_KEYS, "duration_s", "fps", "model", "components"))

#: File suffix -> asset kind, for direct uploads.
_KIND_BY_SUFFIX = {
    "png": "image", "jpg": "image", "jpeg": "image", "webp": "image",
    "mp4": "video", "webm": "video",
    "wav": "audio", "mp3": "audio", "m4a": "audio",
}


_EXT_BY_MIME = {
    "video/mp4": "mp4",
    "video/webm": "webm",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp4": "m4a",
    "image/png": "png",
    "image/jpeg": "jpg",
}


def _run_video_job(job: Any, spec: dict, progress: Any) -> dict:
    """Run a T2V/I2V job and ingest its media into the asset library."""
    from modules.backends.video import get_video_backend

    backend = get_video_backend()
    result = backend.run(job.task, spec, progress)
    engine = str(result.metadata.get("engine") or backend.key)
    store = get_asset_store()

    records: list[tuple[Any, Any]] = []
    files: list[dict] = []
    for payload in result.files:
        record = store.ingest_bytes(
            payload.data, kind=payload.kind, mime=payload.mime,
            parameters=_job_parameters(job, engine=engine),
            metadata=payload.metadata, lineage=spec.get("lineage") or (),
            source=f"job:{job.id}")
        records.append((payload, record))
        files.append({
            "filename": record.filename,
            "kind": record.kind,
            "mime": record.mime,
            "asset_id": record.id,
            "metadata": payload.metadata,
        })

    video = next((r for p, r in records if p.kind == "video"), records[0][1])
    audio = next((r for p, r in records if p.kind == "audio"), None)
    return {
        "path": str(store.abs_path(video)),
        "filename": video.filename,
        "asset_id": video.id,
        "files": files,
        "audio_filename": audio.filename if audio else None,
        "metadata": result.metadata,
    }


def _job_parameters(job: Any, *, engine: str,
                    model_id: Optional[str] = None) -> dict:
    """The reproducibility set stored with an asset (docs/plans/05 §4)."""
    spec = job.spec
    params: dict[str, Any] = {"task": job.task, "engine": engine}
    model = spec.get("model") or model_id
    if model:
        params["model_id"] = model
    if spec.get("prompt") is not None:
        params["prompt"] = spec.get("prompt")
    for key in (*_FORWARD_KEYS, "duration_s", "fps"):
        if spec.get(key) is not None:
            params[key] = spec.get(key)
    if spec.get("components"):
        params["components"] = spec["components"]
    return params


def _validate_job_components(spec: dict) -> None:
    """Validate a spec's component stack against the registry (fail fast)."""
    components = spec.get("components") or []
    if not components:
        return
    from modules.composition.spec import AppliedComponent, validate_components
    from modules.registry import default_registry

    registry = default_registry()
    base_family: Optional[str] = None
    if spec.get("model"):
        try:
            base_family = registry.get_model(spec["model"]).family
        except Exception:
            base_family = None
    applied = [AppliedComponent.from_dict(c) for c in components]
    errors = validate_components(applied, registry, base_family=base_family)
    if errors:
        raise HTTPException(status_code=422, detail="; ".join(errors))


def _run_stub_image_job(job: Any, spec: dict, progress: Any) -> dict:
    """Deterministic image output for E2E/tests (EC_ENGINE=stub only)."""
    from modules.engine.protocol import LoadedModel, RunRequest
    from modules.engine.stub import StubEngine

    stubs = StubEngine()
    request = RunRequest(
        task=job.task,
        prompt=str(spec.get("prompt") or ""),
        seed=spec.get("seed"),
        parameters={k: v for k, v in spec.items()
                    if k not in ("prompt", "text_encoder", "prompt_rewrite")},
    )
    result = stubs.run(
        LoadedModel(engine="stub", model_id="stub"), request, progress=progress)
    payload = result.assets[0]
    store = get_asset_store()
    record = store.ingest_bytes(
        payload.data, kind=payload.kind, mime=payload.mime,
        parameters=_job_parameters(job, engine="stub"),
        metadata=payload.metadata, lineage=spec.get("lineage") or (),
        source=f"job:{job.id}")
    return {
        "path": str(store.abs_path(record)),
        "filename": record.filename,
        "asset_id": record.id,
        "files": [{"filename": record.filename, "kind": record.kind,
                   "mime": record.mime, "asset_id": record.id}],
        "metadata": result.provenance,
    }


def _job_runner(job: Any, progress: Any) -> dict:
    """Blocking work for one job; runs in a worker thread.

    Image tasks wrap the same :class:`BackendAdapter` the synchronous endpoints
    used, so the queue changes *when* work runs, not *what* runs. Video tasks
    dispatch to the video backend (T2V/I2V). ``EC_ENGINE=stub`` selects
    deterministic output for tests/E2E and is never a production default.
    """
    from modules.backends.video import VIDEO_TASKS

    spec = job.spec
    if os.environ.get("EC_ENGINE", "").strip().lower() == "stub":
        if job.task in VIDEO_TASKS:
            return _run_video_job(job, spec, progress)
        return _run_stub_image_job(job, spec, progress)

    if job.task in VIDEO_TASKS:
        return _run_video_job(job, spec, progress)

    adapter = get_adapter()
    kwargs: dict[str, Any] = {"progress_cb": progress}
    for key in _FORWARD_KEYS:
        if spec.get(key) is not None:
            kwargs[key] = spec[key]
    if job.task in ("edit", "compose"):
        out = adapter.edit(spec["prompt"], spec["input_path"], **kwargs)
    elif job.task == "inpaint":
        out = adapter.inpaint(spec["image"], spec["mask"], spec["prompt"])
    else:
        out = adapter.generate(spec["prompt"], **kwargs)

    store = get_asset_store()
    model_id = getattr(
        adapter, "edit_model" if job.task in ("edit", "compose") else "t2i_model", None)
    parameters = _job_parameters(job, engine="diffusers", model_id=model_id)
    rewrite = None
    if job.task not in ("edit", "compose") and hasattr(adapter, "last_prompt_rewrite"):
        rewrite = adapter.last_prompt_rewrite()
        if rewrite and rewrite.get("rewritten"):
            # The image came from the expanded prompt; keep both so an asset
            # can be reproduced either from what the user typed or exactly.
            parameters["prompt_effective"] = rewrite["rewritten"]
            if rewrite.get("wh_ratio"):
                parameters["wh_ratio"] = rewrite["wh_ratio"]
    record = store.ingest_file(
        Path(str(out)), kind="image",
        parameters=parameters,
        lineage=spec.get("lineage") or (), source=f"job:{job.id}")
    result = {
        "path": str(out),
        "filename": record.filename,
        "asset_id": record.id,
        "files": [{"filename": record.filename, "kind": record.kind,
                   "mime": record.mime, "asset_id": record.id}],
    }
    if rewrite:
        result["prompt_rewrite"] = rewrite
    return result


async def _ensure_manager() -> JobManager:
    """Return the running job manager, starting it if necessary."""
    global _manager
    if _manager is None:
        _manager = JobManager(_job_runner)
    await _manager.start()
    return _manager


async def _wait_job(manager: JobManager, job: Any, timeout: float = 3600.0) -> Any:
    """Await a submitted job and turn a failure into an HTTP error."""
    try:
        await manager.wait(job.id, timeout=timeout)
    except asyncio.TimeoutError:
        manager.cancel(job.id)
        raise HTTPException(status_code=504, detail="job timed out")
    if job.status != DONE:
        raise HTTPException(status_code=500, detail=job.error or job.status)
    return job


# ---------------------------------------------------------------- schemas


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    seed: Optional[int] = Field(default=None, ge=0)
    width: Optional[int] = Field(default=None, ge=256, le=2048)
    height: Optional[int] = Field(default=None, ge=256, le=2048)
    text_encoder: str = Field(default="stock", pattern="^(stock|heretic)$")
    prompt_rewrite: bool = False
    negative_prompt: Optional[str] = Field(default=None, max_length=2000)
    num_steps: Optional[int] = Field(default=None, ge=1, le=100)

    def model_post_init(self, _ctx: Any) -> None:
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be given together or not at all")
        for dim in (self.width, self.height):
            if dim is not None and dim % 32 != 0:
                raise ValueError(f"dimension {dim} must be divisible by 32")


class ComponentInput(BaseModel):
    """One component in a composition stack (LoRA/VAE/refiner/encoder)."""

    id: str
    weight: Optional[float] = None
    order: int = 0
    enabled: bool = True


class JobRequest(BaseModel):
    """Body for ``POST /v1/jobs`` (the queued, non-blocking path)."""

    task: str = Field(default="text_to_image")
    model: Optional[str] = None
    components: list[ComponentInput] = Field(default_factory=list)
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: Optional[str] = Field(default=None, max_length=2000)
    seed: Optional[int] = Field(default=None, ge=0)
    width: Optional[int] = Field(default=None, ge=256, le=2048)
    height: Optional[int] = Field(default=None, ge=256, le=2048)
    text_encoder: str = Field(default="stock", pattern="^(stock|heretic)$")
    prompt_rewrite: bool = False
    num_steps: Optional[int] = Field(default=None, ge=1, le=100)
    output_resolution: Optional[int] = None
    priority: int = 0

    def model_post_init(self, _ctx: Any) -> None:
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be given together or not at all")
        for dim in (self.width, self.height):
            if dim is not None and dim % 32 != 0:
                raise ValueError(f"dimension {dim} must be divisible by 32")


class ImageResult(BaseModel):
    status: str = "success"
    filename: str
    download_url: str
    prompt: str
    seed: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    model: Optional[str] = None
    elapsed_s: float
    image_base64: Optional[str] = None
    asset_id: Optional[str] = None


class AssetPatch(BaseModel):
    add_tags: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)
    pinned: Optional[bool] = None


class CatalogItem(BaseModel):
    """A model or component id to accept/download from the registry."""

    id: str = Field(min_length=1)


class SourceRoot(BaseModel):
    """A directory to scan for existing checkpoints."""

    path: str = Field(min_length=1)


class AdoptRequest(BaseModel):
    """Link a discovered checkpoint into the central store."""

    id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    layout: str = ""
    kind: str = "model"


# ---------------------------------------------------------------- helpers


def _file_payload(
    image_path: str,
    *,
    prompt: str,
    seed: Optional[int],
    width: Optional[int],
    height: Optional[int],
    model: Optional[str],
    elapsed_s: float,
    inline: bool,
    filename: Optional[str] = None,
    asset_id: Optional[str] = None,
) -> ImageResult:
    path = Path(image_path)
    if not path.is_file():
        raise HTTPException(status_code=500, detail=f"backend returned missing file: {image_path}")
    b64: Optional[str] = None
    if inline:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    name = filename or path.name
    return ImageResult(
        filename=name,
        download_url=f"/v1/files/{name}",
        prompt=prompt,
        seed=seed,
        width=width,
        height=height,
        model=model,
        elapsed_s=round(elapsed_s, 2),
        image_base64=b64,
        asset_id=asset_id,
    )


def _outputs_dir() -> Path:
    from modules.runtime.paths import OUTPUTS_DIR

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


def _sse(event: str, data: Any) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _check_events_token(request: Request, token: Optional[str]) -> None:
    """Auth for SSE, which cannot send an Authorization header.

    Accepts the usual Bearer header or a ``?token=`` query parameter so a
    browser ``EventSource`` can authenticate when a token is configured.
    """
    expected = expected_token()
    if not expected:
        return
    supplied = token
    if not supplied:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:]
    if supplied != expected:
        raise HTTPException(
            status_code=401, detail="missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"})


# ---------------------------------------------------------------- app


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        global _open_warned
        if not expected_token() and not _open_warned:
            log.warning("EC_API_TOKEN is unset: API auth is disabled")
            _open_warned = True
        await _ensure_manager()
        try:
            yield
        finally:
            if _manager is not None:
                await _manager.stop()

    app = FastAPI(title="Ethereal Canvas API", version="1.0.0", lifespan=lifespan)

    # The Vue dev server runs on another origin; allow it. No credentials are
    # used (auth is a Bearer token), so a permissive origin is safe here.
    cors_origins = os.environ.get("EC_CORS_ORIGINS")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=([o.strip() for o in cors_origins.split(",") if o.strip()]
                       if cors_origins else ["*"]),
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=False,
    )

    @app.get("/health")
    async def health(_: None = Depends(require_token)) -> dict:
        try:
            info = get_adapter().get_model_info()
        except Exception as exc:  # config unreadable etc. -> still answer
            return {"status": "degraded", "error": str(exc)}
        return {"status": "ok", "models": info}

    @app.get("/v1/models")
    async def models(_: None = Depends(require_token)) -> dict:
        # The registry is the source of truth for what can be run; the loaded
        # adapter info is kept at the top level for backward compatibility
        # (docs/api.md and the agent skill read t2i_model/edit_model).
        try:
            from modules.registry import default_registry
            registry = default_registry().to_public_dict()
        except Exception as exc:  # a broken registry must not hide the models
            registry = {"error": str(exc)}
        try:
            loaded = get_adapter().get_model_info()
        except Exception:
            loaded = {}
        payload = dict(loaded) if isinstance(loaded, dict) else {}
        payload["loaded"] = loaded
        payload["registry"] = registry
        return payload

    # ------------------------------------------------------------- catalog
    @app.get("/v1/catalog/license")
    async def catalog_license(id: str = Query(...),
                              _: None = Depends(require_token)) -> dict:
        from modules.registry import license_info
        from modules.runtime import model_access

        try:
            describe = model_access.describe(id)
        except Exception:
            describe = None
        return {"id": id, "license": license_info(id), "describe": describe}

    @app.post("/v1/catalog/accept")
    async def catalog_accept(item: CatalogItem,
                             _: None = Depends(require_token)) -> dict:
        from modules.runtime import model_access

        entry = model_access.accept(item.id, accepted_by="ui")
        return {"id": item.id, "accepted": entry}

    @app.post("/v1/catalog/download")
    async def catalog_start_download(item: CatalogItem,
                                     _: None = Depends(require_token)) -> dict:
        return _start_download(item.id)

    @app.get("/v1/catalog/download")
    async def catalog_download_status(id: str = Query(...),
                                      _: None = Depends(require_token)) -> dict:
        state = _downloads.get(id)
        if state is None:
            return {"id": id, "status": "idle", "present": _item_present(id)}
        snapshot = dict(state)
        snapshot["present"] = bool(state.get("present")) or _item_present(id)
        return snapshot

    # ---------------------------------------------------------- model store
    @app.get("/v1/model-manager")
    async def model_manager(_: None = Depends(require_token)) -> dict:
        from modules.runtime import model_store

        return {
            "store": str(model_store.STORE_ROOT),
            "roots": model_store.roots(),
            "adopted": model_store.adopted(),
        }

    @app.post("/v1/model-manager/roots")
    async def model_manager_add_root(root: SourceRoot,
                                     _: None = Depends(require_token)) -> dict:
        from modules.runtime import model_store

        try:
            roots = model_store.add_root(root.path)
        except model_store.ModelStoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"roots": roots}

    @app.delete("/v1/model-manager/roots")
    async def model_manager_remove_root(path: str = Query(...),
                                        _: None = Depends(require_token)) -> dict:
        from modules.runtime import model_store

        return {"roots": model_store.remove_root(path)}

    @app.post("/v1/model-manager/scan")
    async def model_manager_scan(_: None = Depends(require_token)) -> dict:
        """Scan the configured roots. Read-only and metadata-only; no hashing."""
        import asyncio

        from modules.registry import license_info
        from modules.runtime import model_store

        result = await asyncio.to_thread(model_store.scan)
        for model in result["models"]:
            try:
                model["license"] = license_info(model["id"])
            except Exception:
                model["license"] = None
        return result

    @app.post("/v1/model-manager/adopt")
    async def model_manager_adopt(item: AdoptRequest,
                                  _: None = Depends(require_token)) -> dict:
        from modules.runtime import model_store

        try:
            entry = model_store.adopt(item.id, item.path, layout=item.layout,
                                      kind=item.kind)
        except model_store.AdoptConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except model_store.ModelStoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"adopted": entry, "status": model_store.status(item.id)}

    @app.post("/v1/model-manager/unadopt")
    async def model_manager_unadopt(item: CatalogItem,
                                    _: None = Depends(require_token)) -> dict:
        from modules.runtime import model_store

        removed = model_store.unadopt(item.id)
        return {"id": item.id, "removed": removed,
                "status": model_store.status(item.id)}

    @app.get("/v1/model-manager/status")
    async def model_manager_status(id: str = Query(...),
                                   _: None = Depends(require_token)) -> dict:
        from modules.runtime import model_store

        return model_store.status(id)

    # --------------------------------------------------------------- jobs
    @app.post("/v1/jobs", status_code=202)
    async def submit_job(req: JobRequest,
                         _: None = Depends(require_token)) -> dict:
        manager = await _ensure_manager()
        spec: dict[str, Any] = {
            "prompt": req.prompt,
            "text_encoder": req.text_encoder,
            "prompt_rewrite": req.prompt_rewrite,
        }
        if req.width is not None and req.height is not None:
            spec.update(width=int(req.width), height=int(req.height))
        if req.negative_prompt:
            spec["negative_prompt"] = req.negative_prompt
        if req.num_steps is not None:
            spec["num_steps"] = int(req.num_steps)
        if req.seed is not None:
            spec["seed"] = int(req.seed)
        if req.output_resolution is not None:
            spec["output_resolution"] = int(req.output_resolution)
        if req.model:
            spec["model"] = req.model
        if req.components:
            spec["components"] = [c.model_dump() for c in req.components]
        _validate_job_components(spec)
        try:
            job = manager.submit(spec, task=req.task, priority=req.priority)
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc))
        return {"job": job.public()}

    @app.post("/v1/jobs/upload", status_code=202)
    async def submit_job_upload(
        spec: str = Form(...),
        file: Optional[UploadFile] = File(default=None),
        _: None = Depends(require_token),
    ) -> dict:
        """Enqueue a job that needs a reference image (I2V, edit, compose).

        The image is written to runtime/tmp and its path is passed to the
        runner. tmp files are removed by the existing cleanup policy; an
        asset-store upload comes with M4.
        """
        manager = await _ensure_manager()
        try:
            body = json.loads(spec)
        except json.JSONDecodeError:
            raise HTTPException(status_code=422, detail="spec must be JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="spec must be a JSON object")

        task = str(body.pop("task", "image_to_video"))
        prompt = str(body.get("prompt") or "")
        if not prompt.strip():
            raise HTTPException(status_code=422, detail="prompt must not be empty")

        from modules.backends.video import REFERENCE_TASKS
        if task in REFERENCE_TASKS and file is None:
            raise HTTPException(status_code=422,
                                detail=f"{task} requires a reference image")

        if file is not None:
            from modules.runtime.paths import tmp_path

            suffix = Path(file.filename or "upload.png").suffix or ".png"
            tmp = tmp_path("job_upload", suffix.lstrip(".") or "png")
            tmp.write_bytes(await file.read())
            body["reference"] = str(tmp)
            if task in ("edit", "compose"):
                body["input_path"] = str(tmp)

        _validate_job_components(body)
        priority = int(body.pop("priority", 0) or 0)
        try:
            job = manager.submit(body, task=task, priority=priority)
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc))
        return {"job": job.public()}

    @app.get("/v1/jobs")
    async def list_jobs(status: Optional[str] = Query(default=None),
                        _: None = Depends(require_token)) -> dict:
        manager = await _ensure_manager()
        if status is not None and status not in (
                QUEUED, RUNNING, DONE, FAILED, CANCELLED):
            raise HTTPException(status_code=422, detail="invalid status filter")
        return {"jobs": [j.public() for j in manager.list_jobs(status=status)]}

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str, _: None = Depends(require_token)) -> dict:
        manager = await _ensure_manager()
        try:
            return {"job": manager.get(job_id).public()}
        except JobNotFound:
            raise HTTPException(status_code=404, detail="job not found")

    @app.post("/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, _: None = Depends(require_token)) -> dict:
        manager = await _ensure_manager()
        try:
            job = manager.cancel(job_id)
        except JobNotFound:
            raise HTTPException(status_code=404, detail="job not found")
        return {"job": job.public()}

    @app.post("/v1/jobs/{job_id}/retry")
    async def retry_job(job_id: str, _: None = Depends(require_token)) -> dict:
        manager = await _ensure_manager()
        try:
            job = manager.retry(job_id)
        except JobNotFound:
            raise HTTPException(status_code=404, detail="job not found")
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc))
        return {"job": job.public()}

    @app.get("/v1/jobs/{job_id}/events")
    async def job_events(
        job_id: str,
        request: Request,
        token: Optional[str] = Query(default=None),
    ) -> StreamingResponse:
        _check_events_token(request, token)
        manager = await _ensure_manager()
        try:
            job = manager.get(job_id)
        except JobNotFound:
            raise HTTPException(status_code=404, detail="job not found")

        if job.status in TERMINAL:
            async def snapshot():
                yield _sse("snapshot", {"job": job.public()})
            return StreamingResponse(snapshot(), media_type="text/event-stream")

        queue = manager.subscribe(job_id)

        async def stream():
            try:
                yield _sse("snapshot", {"job": job.public()})
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield _sse(event["type"], event)
            finally:
                manager.unsubscribe(job_id, queue)

        return StreamingResponse(
            stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/generate", response_model=ImageResult)
    async def generate(
        req: GenerateRequest,
        inline: bool = Query(default=False),
        _: None = Depends(require_token),
    ) -> ImageResult:
        manager = await _ensure_manager()
        spec: dict[str, Any] = {
            "prompt": req.prompt,
            "text_encoder": req.text_encoder,
        }
        if req.width is not None and req.height is not None:
            spec.update(width=int(req.width), height=int(req.height))
        if req.prompt_rewrite:
            spec["prompt_rewrite"] = "on"
        if req.negative_prompt:
            spec["negative_prompt"] = req.negative_prompt
        if req.num_steps is not None:
            spec["num_steps"] = int(req.num_steps)
        if req.seed is not None:
            spec["seed"] = int(req.seed)
        started = time.monotonic()
        job = manager.submit(spec, task="text_to_image")
        await _wait_job(manager, job)
        elapsed = time.monotonic() - started
        adapter = get_adapter()
        return _file_payload(
            job.result["path"],
            prompt=req.prompt,
            seed=req.seed,
            width=req.width,
            height=req.height,
            model=getattr(adapter, "t2i_model", None),
            elapsed_s=elapsed,
            inline=inline,
            filename=job.result.get("filename"),
            asset_id=job.result.get("asset_id"),
        )

    @app.post("/v1/edit", response_model=ImageResult)
    async def edit(
        image: UploadFile = File(...),
        prompt: str = Form(...),
        seed: Optional[int] = Form(default=None),
        text_encoder: str = Form(default="stock"),
        output_resolution: Optional[int] = Form(default=None),
        negative_prompt: Optional[str] = Form(default=None),
        num_steps: Optional[int] = Form(default=None),
        lineage: Optional[str] = Form(default=None),
        inline: bool = Query(default=False),
        _: None = Depends(require_token),
    ) -> ImageResult:
        if not prompt or not prompt.strip():
            raise HTTPException(status_code=422, detail="prompt must not be empty")
        if text_encoder not in ("stock", "heretic"):
            raise HTTPException(status_code=422, detail="text_encoder must be stock|heretic")
        if output_resolution is not None and output_resolution not in (1024, 2048):
            raise HTTPException(status_code=422, detail="output_resolution must be 1024|2048")
        if seed is not None and seed < 0:
            raise HTTPException(status_code=422, detail="seed must be >= 0")

        from modules.runtime.paths import tmp_path

        suffix = Path(image.filename or "upload.png").suffix or ".png"
        tmp = tmp_path("api_edit", suffix.lstrip(".") or "png")
        tmp.write_bytes(await image.read())

        manager = await _ensure_manager()
        spec: dict[str, Any] = {
            "prompt": prompt,
            "input_path": str(tmp),
            "text_encoder": text_encoder,
        }
        if output_resolution is not None:
            spec["output_resolution"] = int(output_resolution)
        if negative_prompt:
            spec["negative_prompt"] = negative_prompt
        if num_steps is not None:
            spec["num_steps"] = int(num_steps)
        if seed is not None:
            spec["seed"] = int(seed)
        if lineage:
            spec["lineage"] = [x for x in lineage.split(",") if x]
        started = time.monotonic()
        try:
            job = manager.submit(spec, task="edit")
            await _wait_job(manager, job)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        elapsed = time.monotonic() - started
        adapter = get_adapter()
        return _file_payload(
            job.result["path"],
            prompt=prompt,
            seed=seed,
            width=None,
            height=output_resolution,
            model=getattr(adapter, "edit_model", None),
            elapsed_s=elapsed,
            inline=inline,
            filename=job.result.get("filename"),
            asset_id=job.result.get("asset_id"),
        )

    @app.get("/v1/files/{filename}")
    async def files(filename: str, _: None = Depends(require_token)) -> FileResponse:
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="invalid filename")
        # Prefer the asset library (content-addressed, deduped); fall back to
        # the legacy flat outputs directory.
        store = get_asset_store()
        record = store.find_by_filename(filename)
        if record:
            path = store.abs_path(record)
            if path.is_file():
                media_type = (record.get("mime")
                              or mimetypes.guess_type(filename)[0]
                              or "application/octet-stream")
                return FileResponse(path, media_type=media_type, filename=filename)
        path = _outputs_dir() / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type, filename=filename)

    # --------------------------------------------------------------- assets
    @app.get("/v1/assets/stats")
    async def asset_stats(_: None = Depends(require_token)) -> dict:
        return get_asset_store().stats()

    @app.get("/v1/assets/tags")
    async def asset_tags(
        q: Optional[str] = Query(default=None),
        _: None = Depends(require_token),
    ) -> dict:
        return {"tags": get_asset_store().distinct_tags(q=q)}

    @app.get("/v1/assets/export")
    async def export_assets(_: None = Depends(require_token)) -> FileResponse:
        from modules.runtime.paths import tmp_path

        path = tmp_path("assets_export", "zip")
        get_asset_store().export_zip(path)
        return FileResponse(path, media_type="application/zip",
                            filename="assets.zip")

    @app.post("/v1/assets/import", status_code=201)
    async def import_assets(
        file: UploadFile = File(...),
        _: None = Depends(require_token),
    ) -> dict:
        from modules.runtime.paths import tmp_path

        path = tmp_path("assets_import", "zip")
        path.write_bytes(await file.read())
        try:
            count = get_asset_store().import_zip(path)
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        return {"imported": count}

    @app.get("/v1/assets")
    async def list_assets(
        q: Optional[str] = Query(default=None),
        kind: Optional[str] = Query(default=None),
        model_id: Optional[str] = Query(default=None),
        tag: Optional[str] = Query(default=None),
        seed: Optional[int] = Query(default=None),
        sort: str = Query(default="created_at:desc"),
        limit: int = Query(default=50, ge=1, le=200),
        cursor: Optional[str] = Query(default=None),
        include_deleted: bool = Query(default=False),
        _: None = Depends(require_token),
    ) -> dict:
        records, next_cursor = get_asset_store().list(
            q=q, kind=kind, model_id=model_id, tag=tag, seed=seed, sort=sort,
            limit=limit, cursor=cursor, include_deleted=include_deleted)
        return {"assets": records, "next_cursor": next_cursor}

    @app.post("/v1/assets", status_code=201)
    async def upload_asset(
        file: UploadFile = File(...),
        kind: Optional[str] = Form(default=None),
        _: None = Depends(require_token),
    ) -> dict:
        data = await file.read()
        name = file.filename or "upload.png"
        suffix = Path(name).suffix.lstrip(".").lower()
        resolved_kind = kind or _KIND_BY_SUFFIX.get(suffix, "upload")
        mime = (file.content_type
                or mimetypes.guess_type(name)[0]
                or "application/octet-stream")
        record = get_asset_store().ingest_bytes(
            data, kind=resolved_kind, mime=mime, filename=name, source="upload")
        return {"asset": record.to_dict()}

    @app.get("/v1/assets/{asset_id}")
    async def get_asset(asset_id: str, _: None = Depends(require_token)) -> dict:
        record = get_asset_store().get(asset_id)
        if not record:
            raise HTTPException(status_code=404, detail="asset not found")
        return {"asset": record}

    @app.get("/v1/assets/{asset_id}/file")
    async def asset_file(asset_id: str,
                         _: None = Depends(require_token)) -> FileResponse:
        store = get_asset_store()
        record = store.get(asset_id)
        if not record:
            raise HTTPException(status_code=404, detail="asset not found")
        path = store.abs_path(record)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="asset blob missing")
        return FileResponse(path,
                            media_type=record.get("mime") or "application/octet-stream",
                            filename=record["filename"])

    @app.get("/v1/assets/{asset_id}/thumb")
    async def asset_thumb(asset_id: str,
                          _: None = Depends(require_token)) -> FileResponse:
        store = get_asset_store()
        record = store.get(asset_id)
        if not record:
            raise HTTPException(status_code=404, detail="asset not found")
        thumb = store.ensure_thumbnail(record)
        if thumb is None or not thumb.is_file():
            raise HTTPException(status_code=404, detail="no thumbnail for this asset")
        return FileResponse(thumb, media_type="image/webp")

    @app.get("/v1/assets/{asset_id}/parameters")
    async def asset_parameters(asset_id: str,
                               _: None = Depends(require_token)) -> dict:
        record = get_asset_store().get(asset_id)
        if not record:
            raise HTTPException(status_code=404, detail="asset not found")
        return {
            "parameters": record["parameters"],
            "reproducible": bool(record["parameters"].get("prompt")),
        }

    @app.get("/v1/assets/{asset_id}/lineage")
    async def asset_lineage(asset_id: str,
                            _: None = Depends(require_token)) -> dict:
        store = get_asset_store()
        if not store.get(asset_id):
            raise HTTPException(status_code=404, detail="asset not found")
        return store.lineage(asset_id)

    @app.post("/v1/assets/{asset_id}/reproduce", status_code=202)
    async def reproduce_asset(asset_id: str,
                              _: None = Depends(require_token)) -> dict:
        store = get_asset_store()
        record = store.get(asset_id)
        if not record:
            raise HTTPException(status_code=404, detail="asset not found")
        params = dict(record["parameters"])
        prompt = str(params.pop("prompt", "") or "")
        if not prompt:
            raise HTTPException(status_code=422,
                                detail="asset has no prompt to reproduce")
        task = str(params.pop("task", "text_to_image"))
        model = params.pop("model_id", None)
        spec = {k: v for k, v in params.items() if k in _REPRO_KEYS}
        spec["prompt"] = prompt
        if model:
            spec["model"] = model
        spec["lineage"] = [asset_id]
        manager = await _ensure_manager()
        try:
            job = manager.submit(spec, task=task)
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc))
        return {"job": job.public(), "reproduced_from": asset_id}

    @app.patch("/v1/assets/{asset_id}")
    async def patch_asset(asset_id: str, patch: AssetPatch,
                          _: None = Depends(require_token)) -> dict:
        store = get_asset_store()
        if not store.get(asset_id):
            raise HTTPException(status_code=404, detail="asset not found")
        for tag in patch.add_tags:
            store.add_tag(asset_id, tag)
        for tag in patch.remove_tags:
            store.remove_tag(asset_id, tag)
        if patch.pinned is not None:
            store.set_pinned(asset_id, patch.pinned)
        return {"asset": store.get(asset_id)}

    @app.delete("/v1/assets/{asset_id}")
    async def delete_asset(asset_id: str, hard: bool = Query(default=False),
                           _: None = Depends(require_token)) -> dict:
        store = get_asset_store()
        record = store.get(asset_id)
        if not record:
            raise HTTPException(status_code=404, detail="asset not found")
        if hard:
            if record.get("pinned"):
                raise HTTPException(status_code=409, detail="asset is pinned")
            blob = store.abs_path(record)
            sidecar = store.root / store.sidecar_relpath(asset_id)
            for path in (blob, sidecar):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            store.index.delete(asset_id)
        else:
            store.soft_delete(asset_id)
        return {"deleted": asset_id, "hard": hard}

    # Serve the built SPA when it is present. frontend/dist is committed, so a
    # checkout has a UI without Node. Mounted last, at "/", so it never shadows
    # the API routes above (/v1, /health, /docs, /openapi.json). Hash routing
    # means no server-side rewrite is required.
    dist = REPO_ROOT / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="ui")
        log.info("serving frontend from %s", dist)
    else:
        log.info("frontend/dist absent; API only (build it with scripts/frontend.sh)")

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=API_HOST, port=API_PORT)


if __name__ == "__main__":
    main()
