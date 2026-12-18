"""Thread- and process-safe file-backed task store using flock + atomic rename."""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any


class TaskStore:
    """Atomic JSON file-backed task status store."""

    def __init__(self, task_dir: str) -> None:
        self.task_dir = Path(task_dir)
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self._lock_file = self.task_dir / ".store.lock"

    def _task_path(self, task_id: str) -> Path:
        return self.task_dir / f"{task_id}.json"

    def _atomic_write(self, path: Path, data: dict[str, Any]) -> None:
        tmp_path = path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)

    def save(self, task_id: str, data: dict[str, Any]) -> None:
        """Persist full task state under an exclusive flock."""
        path = self._task_path(task_id)
        data["updated_at"] = int(time.time())
        with open(self._lock_file, "w", encoding="utf-8") as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                self._atomic_write(path, data)
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)

    def get(self, task_id: str) -> dict[str, Any] | None:
        """Read current task state or return None if missing/corrupt."""
        path = self._task_path(task_id)
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                return dict(json.load(handle))
        except (OSError, ValueError):
            return None

    def update_field(self, task_id: str, **kwargs: Any) -> None:
        """Atomically update selected fields on *task_id*."""
        with open(self._lock_file, "w", encoding="utf-8") as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                task = self.get(task_id) or {}
                task.update(kwargs)
                task["updated_at"] = int(time.time())
                self._atomic_write(self._task_path(task_id), task)
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
