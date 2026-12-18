"""Data schemas for asynchronous translation tasks and OCR blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskStatus:
    filename: str
    status: str = "processing"
    progress: int = 0
    finished: bool = False
    original_text: list[str] = field(default_factory=list)
    translated_text: list[str] = field(default_factory=list)
    input_path: str = ""
    output_path: str = ""
    error: str = ""
    created_at: int = 0
    updated_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "status": self.status,
            "progress": self.progress,
            "finished": self.finished,
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "input_path": self.input_path,
            "output_path": self.output_path,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class OCRBlock:
    """Single detected and recognized OCR text polygon."""

    text: str
    bbox: list[list[float]]
    confidence: float
    should_translate: bool = True


@dataclass
class TranslationResult:
    original_text: list[str]
    translated_text: list[str]
    blocks: list[dict[str, Any]]
    timing_ms: dict[str, int]
    output_path: str
