"""Gunicorn worker hook preloading co-resident GPU models after fork."""

from __future__ import annotations

import logging
import os
import traceback
from typing import Any

logger = logging.getLogger(__name__)


def post_worker_init(worker: Any) -> None:
    """Warm up vLLM, ONNX Runtime OCR, and FreeType caches inside the forked worker."""
    logger.info("Worker %s booted; starting co-resident model warmup...", worker.pid)
    try:
        from menu_translate.warmup import warmup

        warmup()
        logger.info("Worker %s model warmup completed", worker.pid)
        os.environ["_WARMUP_DONE"] = "1"
    except Exception as exc:
        try:
            from menu_translate.warmup import _set_warmup_state

            _set_warmup_state(started=True, ready=False, error=str(exc))
        except Exception:
            pass
        logger.error("Worker %s warmup failed: %s", worker.pid, exc)
        traceback.print_exc()
