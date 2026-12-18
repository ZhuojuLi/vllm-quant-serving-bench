"""Single-worker serial task queue preventing concurrent GPU contention and OOM."""

from __future__ import annotations

import logging
import queue
import threading
import traceback
from collections.abc import Callable

logger = logging.getLogger(__name__)

_task_queue: queue.Queue[Callable[[], None] | None] = queue.Queue()
_worker_started = False
_lock = threading.Lock()


def _worker() -> None:
    """Execute queued callables strictly serially on one daemon thread."""
    while True:
        task_fn = _task_queue.get()
        try:
            if task_fn is None:
                logger.info("Task queue received shutdown signal")
                break
            task_fn()
        except Exception as exc:
            logger.error("Queued task raised unhandled exception: %s", exc)
            traceback.print_exc()
        finally:
            _task_queue.task_done()


def start_worker() -> None:
    """Start the background daemon worker thread at most once."""
    global _worker_started
    with _lock:
        if _worker_started:
            return
        thread = threading.Thread(
            target=_worker,
            daemon=True,
            name="menu-translate-worker",
        )
        thread.start()
        _worker_started = True
        logger.info("Background serial task worker started")


def enqueue(task_fn: Callable[[], None], task_label: str = "") -> None:
    """Enqueue a zero-argument callable for serial execution."""
    start_worker()
    qsize = _task_queue.qsize()
    if qsize > 0:
        logger.info("Queue depth=%d; enqueued task %s", qsize, task_label)
    _task_queue.put(task_fn)


def queue_size() -> int:
    """Return current pending queue length."""
    return _task_queue.qsize()
