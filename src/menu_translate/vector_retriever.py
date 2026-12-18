"""FAISS vector glossary retriever with multilingual sentence-transformer embeddings."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)


def _resolve_models_dir() -> Path:
    candidates: list[Path] = []
    env_root = os.environ.get("MODELS_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(Path(__file__).resolve().parent.parent / "models")
    candidates.extend(
        [
            Path(str(get_runtime_config()["models"]["models_root"])),
            Path.cwd() / "models",
        ]
    )

    for path in candidates:
        if (path / "retrieval" / "faiss_index.bin").exists() or (path / "retrieval").is_dir():
            return path
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[1]


_MODELS_DIR = _resolve_models_dir()
_DEFAULT_INDEX = str(_MODELS_DIR / "retrieval" / "faiss_index.bin")
_DEFAULT_META = str(_MODELS_DIR / "retrieval" / "index_metadata.json")
_DEFAULT_EMBEDDING = str(
    _MODELS_DIR / "embeddings" / "paraphrase-multilingual-MiniLM-L12-v2"
)

_retriever: VectorRetriever | None = None


class VectorRetriever:
    """FAISS nearest-neighbor culinary term retriever."""

    def __init__(
        self,
        index_path: str | None = None,
        metadata_path: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.index_path = index_path or _DEFAULT_INDEX
        self.metadata_path = metadata_path or _DEFAULT_META
        self.embedding_model_name = embedding_model or _DEFAULT_EMBEDDING

        self.index: Any = None
        self.metadata: list[dict[str, Any]] = []
        self.model: Any = None
        self._loaded = False

    def load(self) -> None:
        """Load FAISS index, JSON metadata, and SentenceTransformer encoder."""
        if self._loaded:
            return
        import faiss
        from sentence_transformers import SentenceTransformer

        if not os.path.exists(self.index_path):
            logger.warning("FAISS index missing (%s); falling back to kb_retriever", self.index_path)
            return

        self.index = faiss.read_index(self.index_path)
        self.index.nprobe = 10
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, encoding="utf-8") as handle:
                self.metadata = json.load(handle)

        device = "cuda" if self._has_gpu() else "cpu"
        self.model = SentenceTransformer(self.embedding_model_name, device=device)
        self._loaded = True

    @staticmethod
    def _has_gpu() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Query top-k nearest glossary terms for a single string."""
        if not self._loaded:
            self.load()
        if self.index is None or self.model is None:
            return []

        emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        distances, indices = self.index.search(emb, min(top_k, self.index.ntotal))

        results: list[dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0], strict=False):
            if idx == -1 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            results.append(
                {
                    "term": meta["term"],
                    "zh": meta["zh"],
                    "lang": meta.get("lang", ""),
                    "score": float(dist),
                }
            )
        return results

    def search_batch(
        self,
        queries: list[str],
        top_k: int = 3,
    ) -> list[list[dict[str, Any]]]:
        """Batch-encode *queries* and execute a single vectorized FAISS search."""
        if not self._loaded:
            self.load()
        if self.index is None or self.model is None:
            return [[] for _ in queries]
        if not queries:
            return []

        emb = self.model.encode(
            queries,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        distances, indices = self.index.search(emb, min(top_k, self.index.ntotal))

        all_results: list[list[dict[str, Any]]] = []
        for dist_row, idx_row in zip(distances, indices, strict=False):
            row_hits: list[dict[str, Any]] = []
            for dist, idx in zip(dist_row, idx_row, strict=False):
                if idx == -1 or idx >= len(self.metadata):
                    continue
                meta = self.metadata[idx]
                row_hits.append(
                    {
                        "term": meta["term"],
                        "zh": meta["zh"],
                        "lang": meta.get("lang", ""),
                        "score": float(dist),
                    }
                )
            all_results.append(row_hits)
        return all_results

    @staticmethod
    def format_rag_hint(results: list[dict[str, Any]]) -> str:
        if not results:
            return ""
        return "; ".join(f"{r['term']}={r['zh']}" for r in results)

    @staticmethod
    def format_few_shot(results: list[dict[str, Any]]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for item in results[:3]:
            messages.append({"role": "user", "content": str(item["term"])})
            messages.append({"role": "assistant", "content": str(item["zh"])})
        return messages


def get_retriever() -> VectorRetriever:
    global _retriever
    if _retriever is None:
        _retriever = VectorRetriever()
        _retriever.load()
    return _retriever
