"""End-to-end menu translation pipeline: OCR -> price preservation -> resilient MT -> render."""

from __future__ import annotations

import gc
import logging
import os
import time
import traceback
from typing import Any

from menu_translate.config import get_runtime_config
from menu_translate.price_preserve import attach_price_regions, compose_translated_line
from menu_translate.utils import (
    merge_paragraph_blocks,
    should_skip_translation,
    sort_blocks_reading_order,
)

logger = logging.getLogger(__name__)

PROGRESS_OCR_DET = 10
PROGRESS_OCR_REC = 20
PROGRESS_CLEAN = 30
PROGRESS_TRANSLATE = 60
PROGRESS_ERASE = 75
PROGRESS_DRAW = 85
PROGRESS_SAVE = 95
PROGRESS_DONE = 100

_DEFAULT_CHUNK_SIZE = int(get_runtime_config()["thresholds"]["translate_chunk_size"])


def _translate_resilient(
    translator: Any,
    texts: list[str],
    task_id: str = "",
) -> list[str]:
    """Translate in chunks; bisect failing batches down to the single faulty line."""
    if not texts:
        return []

    chunk_size = max(
        1,
        int(os.environ.get("TRANSLATE_CHUNK_SIZE", str(_DEFAULT_CHUNK_SIZE))),
    )

    def translate_part(part: list[str]) -> list[str]:
        try:
            result = translator.translate(part, context={"task_id": task_id})
            if len(result) != len(part):
                raise RuntimeError(
                    f"translator length mismatch: input={len(part)} output={len(result)}"
                )
            return list(result)
        except Exception as exc:
            if len(part) == 1:
                logger.error(
                    "[%s] Single-line translation failed, preserving source: %r (%s)",
                    task_id,
                    part[0],
                    exc,
                )
                return [part[0]]
            middle = len(part) // 2
            logger.warning(
                "[%s] Batch translation failed (%d lines), bisecting %d+%d: %s",
                task_id,
                len(part),
                middle,
                len(part) - middle,
                exc,
            )
            return translate_part(part[:middle]) + translate_part(part[middle:])

    translated: list[str] = []
    for start in range(0, len(texts), chunk_size):
        translated.extend(translate_part(texts[start : start + chunk_size]))
    return translated


def _resolve_active_translator() -> Any:
    """Resolve the active translator singleton configured via ``TRANSLATOR``."""
    default_backend = str(get_runtime_config()["models"]["translator_backend"])
    backend = os.environ.get("TRANSLATOR", default_backend).strip().lower()
    if backend == "awq_rag":
        from menu_translate.translator_qwen import get_translator as get_awq_translator

        return get_awq_translator()
    from menu_translate.translator_mt import get_translator as get_mt_translator

    return get_mt_translator()


def _prepare_blocks_for_translation(
    blocks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Sort blocks in reading order, detach trailing prices, and collect translatable lines."""
    ordered = merge_paragraph_blocks(sort_blocks_reading_order(blocks))
    for block in ordered:
        attach_price_regions(block)
        cand = str(block.get("translation_text", block["text"]))
        block["should_translate"] = not block.get("price_only", False) and not (
            should_skip_translation(cand)
        )

    texts_to_translate = [
        str(b.get("translation_text", b["text"]))
        for b in ordered
        if b["should_translate"]
    ]
    return ordered, texts_to_translate


def _sanitize_ocr_noise_tokens(
    blocks: list[dict[str, Any]],
    translated_texts: list[str],
    task_id: str,
) -> None:
    """Restore original text whenever the MT model flags an OCR noise token."""
    trans_idx = 0
    for block in blocks:
        if block["should_translate"] and trans_idx < len(translated_texts):
            cand = translated_texts[trans_idx]
            if "[OCR噪点]" in cand or "[OCR错误]" in cand:
                translated_texts[trans_idx] = str(
                    block.get("translation_text", block["text"])
                )
                logger.info("[%s] OCR noise token preserved: %r", task_id, block["text"])
            trans_idx += 1


def _complete_empty_ocr_task(
    task_id: str,
    input_path: str,
    output_path: str,
    store: Any,
) -> None:
    from PIL import Image

    Image.open(input_path).convert("RGB").save(output_path, "JPEG", quality=95)
    store.save(
        task_id,
        {
            "status": "completed",
            "progress": PROGRESS_DONE,
            "finished": True,
            "original_text": [],
            "translated_text": [],
            "error": "",
        },
    )


def _finalize_completed_task(
    task_id: str,
    blocks: list[dict[str, Any]],
    translated_texts: list[str],
    store: Any,
) -> None:
    final_original: list[str] = []
    final_translated: list[str] = []
    trans_idx = 0
    for block in blocks:
        final_original.append(str(block["text"]))
        if block.get("should_translate", True) and trans_idx < len(translated_texts):
            final_translated.append(compose_translated_line(block, translated_texts[trans_idx]))
            trans_idx += 1
        else:
            final_translated.append(str(block["text"]))

    task_data = store.get(task_id) or {}
    task_data.update(
        {
            "status": "completed",
            "progress": PROGRESS_DONE,
            "finished": True,
            "original_text": final_original,
            "translated_text": final_translated,
            "error": "",
        }
    )
    store.save(task_id, task_data)


def run_pipeline_async(
    task_id: str,
    input_path: str,
    output_path: str,
    store: Any,
) -> None:
    """Execute full OCR -> price split -> resilient MT -> render pipeline for one image."""
    timing: dict[str, int] = {}
    t_start = time.time()

    try:
        store.update_field(task_id, progress=PROGRESS_OCR_DET)
        from menu_translate.ocr_paddle import run_ocr

        blocks = run_ocr(input_path)
        store.update_field(task_id, progress=PROGRESS_OCR_REC)
        timing["ocr_ms"] = int((time.time() - t_start) * 1000)

        if not blocks:
            logger.warning("[%s] OCR returned 0 text blocks; copying source image", task_id)
            _complete_empty_ocr_task(task_id, input_path, output_path, store)
            return

        blocks, texts_to_translate = _prepare_blocks_for_translation(blocks)
        store.update_field(task_id, progress=PROGRESS_CLEAN)
        logger.info(
            "[%s] Blocks=%d translate=%d skip=%d",
            task_id,
            len(blocks),
            len(texts_to_translate),
            len(blocks) - len(texts_to_translate),
        )

        translated_texts: list[str] = []
        if texts_to_translate:
            t_trans = time.time()
            try:
                translator = _resolve_active_translator()
                translated_texts = _translate_resilient(
                    translator,
                    texts_to_translate,
                    task_id=task_id,
                )
                timing["translate_ms"] = int((time.time() - t_trans) * 1000)
            except Exception as exc:
                logger.error("[%s] Translation stage failed: %s", task_id, exc)
                traceback.print_exc()
                _mark_failed(store, task_id, f"Translation failed: {exc}")
                return

        store.update_field(task_id, progress=PROGRESS_TRANSLATE)
        _sanitize_ocr_noise_tokens(blocks, translated_texts, task_id)

        from menu_translate.render import render_translated_image

        store.update_field(task_id, progress=PROGRESS_ERASE)
        try:
            t_render = time.time()
            render_translated_image(
                input_path=input_path,
                output_path=output_path,
                blocks=blocks,
                translated_texts=translated_texts,
            )
            timing["render_ms"] = int((time.time() - t_render) * 1000)
        except Exception as exc:
            logger.error("[%s] Image render failed: %s", task_id, exc)
            traceback.print_exc()
            _mark_failed(store, task_id, f"Image render failed: {exc}")
            return

        store.update_field(task_id, progress=PROGRESS_SAVE)
        _finalize_completed_task(task_id, blocks, translated_texts, store)
        timing["total_ms"] = int((time.time() - t_start) * 1000)
        logger.info("[%s] Completed in %dms (%s)", task_id, timing["total_ms"], timing)
        gc.collect()
    except Exception as exc:
        logger.error("[%s] Unhandled pipeline exception: %s", task_id, exc)
        traceback.print_exc()
        _mark_failed(store, task_id, f"Pipeline error: {exc}")


def _mark_failed(store: Any, task_id: str, error_msg: str) -> None:
    store.save(
        task_id,
        {
            "status": "failed",
            "progress": PROGRESS_DONE,
            "finished": True,
            "results": {},
            "error": error_msg,
        },
    )
