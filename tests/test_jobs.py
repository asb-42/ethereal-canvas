"""Tests for the job queue (modules/api/jobs.py) — no FastAPI required."""

import asyncio

import pytest

from modules.api.jobs import (
    CANCELLED,
    DONE,
    FAILED,
    QUEUED,
    QueueFull,
    JobManager,
    JobNotFound,
)
from modules.api.events import CLOSE


def _runner(record):
    def run(job, progress):
        record.append(job.id)
        if job.task == "fail":
            raise RuntimeError("boom")
        progress(1, 2)
        progress(2, 2)
        return {"job": job.id, "task": job.task}
    return run


async def _drain(mgr, timeout=5.0):
    async def wait():
        while any(j.status not in (DONE, FAILED, CANCELLED)
                  for j in mgr.list_jobs()):
            await asyncio.sleep(0.01)
    await asyncio.wait_for(wait(), timeout)


def _run(coro):
    return asyncio.run(coro)


def test_submit_runs_and_records_result():
    async def scenario():
        order = []
        mgr = JobManager(_runner(order))
        await mgr.start()
        a = mgr.submit({"prompt": "x"}, task="text_to_image")
        b = mgr.submit({"prompt": "y"}, task="edit")
        await _drain(mgr)
        await mgr.stop()
        assert order == [a.id, b.id]          # FIFO, one at a time
        assert a.status == DONE and b.status == DONE
        assert a.result == {"job": a.id, "task": "text_to_image"}
        assert a.progress == (2, 2)
    _run(scenario())


def test_failure_is_recorded_not_raised():
    async def scenario():
        mgr = JobManager(_runner([]))
        await mgr.start()
        job = mgr.submit({"prompt": "x"}, task="fail")
        await _drain(mgr)
        await mgr.stop()
        assert job.status == FAILED
        assert "boom" in job.error
    _run(scenario())


def test_priority_orders_the_queue():
    async def scenario():
        order = []
        mgr = JobManager(_runner(order))
        await mgr.start()
        mgr.submit({"prompt": "low"}, task="text_to_image", priority=10)
        high = mgr.submit({"prompt": "high"}, task="text_to_image", priority=0)
        mgr.submit({"prompt": "mid"}, task="text_to_image", priority=5)
        await _drain(mgr)
        await mgr.stop()
        assert order[0] == high.id
    _run(scenario())


def test_queue_full_is_refused():
    async def scenario():
        mgr = JobManager(_runner([]), max_queued=1)
        await mgr.start()
        mgr.pause()                     # keep the first job queued
        mgr.submit({"prompt": "a"})
        with pytest.raises(QueueFull):
            mgr.submit({"prompt": "b"})
        await mgr.stop()
    _run(scenario())


def test_cancel_queued_job():
    async def scenario():
        mgr = JobManager(_runner([]))
        await mgr.start()
        mgr.pause()
        job = mgr.submit({"prompt": "x"})
        mgr.cancel(job.id)
        await mgr.stop()
        assert job.status == CANCELLED
    _run(scenario())


def test_cancel_running_job_is_best_effort():
    async def scenario():
        def slow(job, progress):
            import time
            time.sleep(0.2)
            return {}
        mgr = JobManager(slow)
        await mgr.start()
        job = mgr.submit({"prompt": "x"})
        # wait until it is actually running
        while job.status == QUEUED:
            await asyncio.sleep(0.01)
        mgr.cancel(job.id)
        await _drain(mgr)
        await mgr.stop()
        assert job.status == CANCELLED
    _run(scenario())


def test_retry_creates_a_new_job():
    async def scenario():
        def flaky(job, progress):
            if not job.retry_of:
                raise RuntimeError("first time fails")
            return {"ok": True}
        mgr = JobManager(flaky)
        await mgr.start()
        first = mgr.submit({"prompt": "x"})
        await _drain(mgr)
        second = mgr.retry(first.id)
        await _drain(mgr)
        await mgr.stop()
        assert first.status == FAILED
        assert second.status == DONE and second.retry_of == first.id
    _run(scenario())


def test_pause_holds_the_queue():
    async def scenario():
        mgr = JobManager(_runner([]))
        await mgr.start()
        mgr.pause()
        job = mgr.submit({"prompt": "x"})
        await asyncio.sleep(0.1)
        assert job.status == QUEUED
        mgr.resume()
        await _drain(mgr)
        await mgr.stop()
        assert job.status == DONE
    _run(scenario())


def test_event_stream_yields_progress_then_close():
    async def scenario():
        mgr = JobManager(_runner([]), max_queued=4)
        await mgr.start()
        job = mgr.submit({"prompt": "x"})
        queue = mgr.subscribe(job.id)
        await _drain(mgr)
        types = []
        while True:
            event = await asyncio.wait_for(queue.get(), 2)
            if event is CLOSE:
                break
            types.append(event["type"])
        await mgr.stop()
        assert "started" in types
        assert "progress" in types
        assert types[-1] == "done"
        assert [e["type"] for e in mgr.events(job.id)][-1] == "done"
    _run(scenario())


def test_job_public_includes_prompt():
    async def scenario():
        mgr = JobManager(_runner([]))
        await mgr.start()
        job = mgr.submit({"prompt": "a lighthouse"}, task="text_to_image")
        await _drain(mgr)
        await mgr.stop()
        assert job.public()["prompt"] == "a lighthouse"
    _run(scenario())


def test_job_log_captures_module_warnings():
    async def scenario():
        def runner(job, progress):
            import logging

            logging.getLogger("modules.test.something").warning("rewriter missing")
            return {}

        mgr = JobManager(runner)
        await mgr.start()
        job = mgr.submit({"prompt": "x"})
        await _drain(mgr)
        await mgr.stop()
        logs = [e for e in mgr.events(job.id) if e["type"] == "log"]
        assert logs and "rewriter missing" in logs[-1]["data"]["message"]
    _run(scenario())


def test_job_log_keeps_rewriter_info_but_not_third_party_noise():
    async def scenario():
        def runner(job, progress):
            import logging

            logging.getLogger("modules.backends.prompt_rewriter").info(
                "prompt rewritten")
            logging.getLogger("diffusers").info("noisy step")
            return {}

        mgr = JobManager(runner)
        await mgr.start()
        job = mgr.submit({"prompt": "x"})
        await _drain(mgr)
        await mgr.stop()
        messages = [e["data"]["message"] for e in mgr.events(job.id)
                    if e["type"] == "log"]
        assert any("prompt rewritten" in m for m in messages)
        assert not any("noisy step" in m for m in messages)
    _run(scenario())


def test_unknown_job_raises():
    async def scenario():
        mgr = JobManager(_runner([]))
        await mgr.start()
        with pytest.raises(JobNotFound):
            mgr.get("nope")
        await mgr.stop()
    _run(scenario())


def test_list_jobs_filters_by_status():
    async def scenario():
        mgr = JobManager(_runner([]))
        await mgr.start()
        a = mgr.submit({"prompt": "x"})
        await _drain(mgr)
        await mgr.stop()
        assert [j.id for j in mgr.list_jobs(status=DONE)] == [a.id]
        assert mgr.list_jobs(status=QUEUED) == []
    _run(scenario())
