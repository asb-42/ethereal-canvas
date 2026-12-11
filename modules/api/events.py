"""
A tiny thread-safe event bus for job streams (Server-Sent Events).

Each subscriber gets its own ``asyncio.Queue``. Publishers may run in the
event-loop thread (the job scheduler) or in a worker thread (a blocking
inference call reporting progress), so publishing is routed through the loop
when one is bound.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

#: Sentinel pushed to subscribers to end their stream.
CLOSE = None


class EventBus:
    def __init__(self) -> None:
        self._queues: dict[str, list[asyncio.Queue]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    # --------------------------------------------------------------- subscribe
    def subscribe(self, key: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self._queues.setdefault(key, []).append(queue)
        return queue

    def unsubscribe(self, key: str, queue: asyncio.Queue) -> None:
        queues = self._queues.get(key)
        if not queues:
            return
        try:
            queues.remove(queue)
        except ValueError:
            pass
        if not queues:
            self._queues.pop(key, None)

    def subscriber_count(self, key: str) -> int:
        return len(self._queues.get(key, ()))

    # --------------------------------------------------------------- publish
    def publish(self, key: str, event: Any) -> None:
        """Deliver an event to every current subscriber of ``key``.

        Safe to call from any thread once a loop is bound.
        """
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(self._dispatch, key, event)
                return
            except RuntimeError:
                pass
        self._dispatch(key, event)

    def close(self, key: str) -> None:
        """Signal end-of-stream to every subscriber of ``key``."""
        self.publish(key, CLOSE)

    def _dispatch(self, key: str, event: Any) -> None:
        for queue in list(self._queues.get(key, ())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
