"""
The job queue: many submitted jobs, exactly one running at a time.

This is the accepted concurrency model (docs/plans/README.md D4): a single
resident pipeline means one job may run, but a user can line up work and watch
a queue. The manager is framework-agnostic (only ``asyncio``) so it can be
tested without FastAPI and reused by any control plane.

The runner is injected: a callable ``(job, progress_cb) -> result_dict`` that
does the blocking work. The manager runs it in a worker thread, streams
progress, and records the outcome. Cancellation is cooperative via a
``CancelToken`` on the job.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from modules.engine.protocol import CancelToken

from .events import EventBus

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"

TERMINAL = frozenset({DONE, FAILED, CANCELLED})

#: Event types the SSE stream can carry.
EVENT_QUEUED = "queued"
EVENT_STARTED = "started"
EVENT_PROGRESS = "progress"
EVENT_DONE = "done"
EVENT_ERROR = "error"
EVENT_CANCELLED = "cancelled"
EVENT_LOG = "log"


#: Loggers whose INFO records are worth showing in the job stream. WARNING and
#: above from any ``modules.*`` logger is always forwarded; INFO is limited to
#: these because diffusers/transformers are very chatty at that level.
_JOB_LOG_INFO_LOGGERS = (
    "modules.backends.prompt_rewriter",
    "modules.backends.image_21",
)


class _JobLogHandler(logging.Handler):
    """Forward this application's log records to a job's event stream.

    Third-party loggers are ignored so the queue stays readable; the point is
    to surface our own notices (e.g. "prompt rewriter weights not on disk")
    that would otherwise only reach the terminal.
    """

    def __init__(self, emit: Callable[[str, str], None]):
        super().__init__(level=logging.INFO)
        self._emit = emit
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        if not record.name.startswith("modules."):
            return
        if record.levelno < logging.WARNING and not record.name.startswith(
                _JOB_LOG_INFO_LOGGERS):
            return
        try:
            self._emit(record.levelname.lower(), self.format(record))
        except Exception:  # a log sink must never break a job
            pass


class JobNotFound(KeyError):
    pass


class QueueFull(RuntimeError):
    pass


Runner = Callable[["Job", Callable[[int, int], None]], dict]


@dataclass
class Job:
    id: str
    task: str
    spec: dict
    status: str = QUEUED
    priority: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    progress: tuple = (0, 0)
    result: Optional[dict] = None
    error: Optional[str] = None
    retry_of: Optional[str] = None
    cancel_token: CancelToken = field(default_factory=CancelToken)

    def public(self) -> dict:
        return {
            "id": self.id,
            "task": self.task,
            "status": self.status,
            "prompt": (self.spec or {}).get("prompt"),
            "priority": self.priority,
            "progress": {"step": self.progress[0], "total": self.progress[1]},
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "retry_of": self.retry_of,
        }


class JobManager:
    def __init__(self, runner: Runner, *, max_queued: int = 64):
        self._runner = runner
        self._max_queued = max_queued
        self._jobs: dict[str, Job] = {}
        self._queue: Optional[asyncio.PriorityQueue] = None
        self._worker: Optional[asyncio.Task] = None
        self._paused = False
        self._seq = itertools.count()
        self._bus = EventBus()
        self._events: dict[str, list[dict]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            # First start, or the previous loop is gone (e.g. a test client
            # that does not keep an app lifespan). Rebind fresh asyncio
            # primitives so a stale, closed loop cannot trap the queue.
            self._loop = loop
            self._bus.bind_loop(loop)
            self._queue = asyncio.PriorityQueue()
            for job in self.list_jobs(status=QUEUED):
                self._queue.put_nowait((job.priority, next(self._seq), job.id))
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run_forever())

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except (asyncio.CancelledError, Exception):
                pass
            self._worker = None

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    # ------------------------------------------------------------------ submit
    def submit(self, spec: dict, *, task: Optional[str] = None,
               priority: int = 0, retry_of: Optional[str] = None) -> Job:
        if self._queue is None:
            raise RuntimeError("JobManager.start() must be called first")
        queued = sum(1 for j in self._jobs.values() if j.status == QUEUED)
        if queued >= self._max_queued:
            raise QueueFull(f"queue is full ({self._max_queued} queued)")

        job = Job(
            id="job_" + uuid.uuid4().hex[:12],
            task=str(task or spec.get("task") or "text_to_image"),
            spec=dict(spec),
            priority=int(priority),
            retry_of=retry_of,
        )
        self._jobs[job.id] = job
        self._enqueue(job)
        self._emit(job, EVENT_QUEUED, {})
        return job

    def retry(self, job_id: str) -> Job:
        original = self.get(job_id)
        return self.submit(dict(original.spec), task=original.task,
                           priority=original.priority, retry_of=job_id)

    def _enqueue(self, job: Job) -> None:
        assert self._queue is not None
        # Lower priority number first; sequence keeps FIFO within a priority.
        self._queue.put_nowait((job.priority, next(self._seq), job.id))

    # ------------------------------------------------------------------- query
    def get(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFound(job_id) from None

    def list_jobs(self, status: Optional[str] = None) -> list[Job]:
        jobs = list(self._jobs.values())
        if status is not None:
            jobs = [j for j in jobs if j.status == status]
        return sorted(jobs, key=lambda j: (j.created_at, j.id))

    def events(self, job_id: str) -> list[dict]:
        return self._events.get(job_id, [])

    async def wait(self, job_id: str, timeout: Optional[float] = None) -> Job:
        """Wait until a job reaches a terminal state and return it."""
        job = self.get(job_id)

        async def poll() -> None:
            while job.status not in TERMINAL:
                await asyncio.sleep(0.05)

        if timeout is not None:
            await asyncio.wait_for(poll(), timeout)
        else:
            await poll()
        return job

    def subscribe(self, job_id: str) -> asyncio.Queue:
        self.get(job_id)  # 404 before subscribing to an unknown job
        return self._bus.subscribe(job_id)

    def unsubscribe(self, job_id: str, queue: asyncio.Queue) -> None:
        self._bus.unsubscribe(job_id, queue)

    # --------------------------------------------------------------- cancel
    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status in TERMINAL:
            return job
        if job.status == QUEUED:
            job.status = CANCELLED
            job.finished_at = time.time()
            self._emit(job, EVENT_CANCELLED, {"reason": "cancelled while queued"})
            self._bus.close(job_id)
            return job
        # running: cooperative, best-effort (a blocking inference call may not
        # observe the token until it returns).
        job.cancel_token.cancel()
        self._emit(job, "cancel_requested", {})
        return job

    # --------------------------------------------------------------- worker
    async def _run_forever(self) -> None:
        assert self._queue is not None
        while True:
            if self._paused:
                await asyncio.sleep(0.05)
                continue
            _priority, _seq, job_id = await self._queue.get()
            job = self._jobs.get(job_id)
            if job is None or job.status != QUEUED:
                continue
            await self._run_job(job)

    async def _run_job(self, job: Job) -> None:
        job.status = RUNNING
        job.started_at = time.time()
        self._emit(job, EVENT_STARTED, {})

        def progress(step: int, total: int) -> None:
            job.progress = (int(step), int(total))
            self._emit(job, EVENT_PROGRESS, {"step": int(step), "total": int(total)})

        def job_log(level: str, message: str) -> None:
            self._emit(job, EVENT_LOG, {"level": level, "message": message})

        handler = _JobLogHandler(job_log)
        root = logging.getLogger()
        root.addHandler(handler)
        # The notice loggers must actually emit INFO for the handler to see it;
        # the root logger defaults to WARNING and there is no logging config.
        saved_levels: dict[str, int] = {}
        for name in _JOB_LOG_INFO_LOGGERS:
            logger = logging.getLogger(name)
            if logger.getEffectiveLevel() > logging.INFO:
                saved_levels[name] = logger.level
                logger.setLevel(logging.INFO)
        try:
            result = await asyncio.to_thread(self._runner, job, progress)
            if job.cancel_token.cancelled:
                job.status = CANCELLED
                job.error = "cancelled"
                self._emit(job, EVENT_CANCELLED, {})
            else:
                job.status = DONE
                job.result = result
                self._emit(job, EVENT_DONE, {"result": result})
        except Exception as exc:  # noqa: BLE001  (a runner failure is data)
            job.status = FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            self._emit(job, EVENT_ERROR, {"error": job.error})
        finally:
            root.removeHandler(handler)
            for name, level in saved_levels.items():
                logging.getLogger(name).setLevel(level)
            job.finished_at = time.time()
            self._bus.close(job.id)

    # --------------------------------------------------------------- events
    def _emit(self, job: Job, event_type: str, data: dict) -> None:
        event = {"type": event_type, "job": job.id, "ts": time.time(), "data": data}
        self._events.setdefault(job.id, []).append(event)
        self._bus.publish(job.id, event)
