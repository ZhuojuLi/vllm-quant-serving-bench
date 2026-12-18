"""Ordered startup warmup for co-resident vLLM translation, OCR, and FreeType caches."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
from typing import Any

from menu_translate.config import get_runtime_config

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_state_lock = threading.Lock()
_warmup_state: dict[str, Any] = {
    "started": False,
    "ready": False,
    "error": "models not warmed up yet",
    "updated_at": 0.0,
}

_DUMMY_BATCH_64 = [
    "Caesar Salad",
    "Pasta",
    "Coffee",
    "Espresso",
    "Soup",
    "Grilled Fish",
    "Steak",
    "Pizza",
    "Ice Cream",
    "Cake",
    "Red Wine",
    "Beer",
    "Bread",
    "Cheese",
    "Fruit",
    "Water",
    "Rice",
    "Noodles",
    "Chicken",
    "Beef",
    "Pork",
    "Lamb",
    "Duck",
    "Tofu",
    "Vegetables",
    "Egg",
    "Butter",
    "Olive Oil",
    "Salt",
    "Black Pepper",
    "Sugar",
    "Honey",
    "Salmon",
    "Tuna",
    "Shrimp",
    "Crab",
    "Lobster",
    "Oyster",
    "Mussel",
    "Clam",
    "Tomato Soup",
    "Onion Rings",
    "French Fries",
    "Mashed Potato",
    "Green Salad",
    "Coleslaw",
    "Garlic Bread",
    "Corn",
    "Bacon",
    "Sausage",
    "Ham",
    "Turkey",
    "Apple Pie",
    "Pudding",
    "Chocolate",
    "Cookie",
    "Lemonade",
    "Orange Juice",
    "Milk",
    "Tea",
    "Whiskey",
    "Vodka",
    "Rum",
    "Gin",
]


def _set_warmup_state(**values: Any) -> None:
    with _state_lock:
        _warmup_state.update(values)
        _warmup_state["updated_at"] = time.time()


def get_warmup_status() -> dict[str, Any]:
    """Return current worker readiness state."""
    with _state_lock:
        return dict(_warmup_state)


def _load_translator_first() -> Any:
    """Load the largest contiguous VRAM consumer (target-mt-7b vLLM) before ORT/FAISS."""
    default_backend = str(get_runtime_config()["models"]["translator_backend"])
    backend = os.environ.get("TRANSLATOR", default_backend).strip().lower()
    if backend == "awq_rag":
        logger.info("Warming up AWQ-Marlin RAG translator (target-mt-7b)...")
        from menu_translate.translator_qwen import get_translator as get_awq

        return get_awq()

    logger.info("Warming up in-process vLLM translator (target-mt-7b, largest VRAM slab)...")
    from menu_translate.translator_mt import get_translator as get_mt

    return get_mt()


def _warmup_retriever_ocr_fonts() -> Any:
    """Warm up optional FAISS retriever, PP-OCRv6 + fallback engines, and font sizes 8..64."""
    try:
        from menu_translate.vector_retriever import get_retriever

        retriever = get_retriever()
        _ = retriever.search("test", top_k=3)
    except Exception as exc:
        logger.warning("Vector retriever warmup skipped (falling back to substring KB): %s", exc)

    from menu_translate.ocr_paddle import _get_fallback_engine, _init_engines, run_ocr

    _init_engines()
    for fb_name in ("thai", "arabic"):
        try:
            _get_fallback_engine(fb_name)
        except Exception as exc:
            logger.warning("Fallback OCR %s warmup skipped: %s", fb_name, exc)

    from menu_translate.render import get_font

    for font_size in range(8, 65, 2):
        get_font(font_size)
    return run_ocr


def warmup() -> bool:
    """Preload all co-resident GPU/CPU engines and capture CUDA Graphs."""
    t0 = time.time()
    _set_warmup_state(started=True, ready=False, error="warming up")

    import torch

    logger.info("PyTorch CUDA available: %s", torch.cuda.is_available())
    translator = _load_translator_first()
    run_ocr = _warmup_retriever_ocr_fonts()

    base_dir = os.path.dirname(os.path.dirname(__file__))
    candidates = (
        os.path.join(base_dir, "data", "menu.png"),
        os.path.join(base_dir, "warmup_test.jpg"),
        "/app/assets/warmup_test.jpg",
    )
    sample_img = next((p for p in candidates if os.path.exists(p)), None)
    if sample_img:
        try:
            blocks = run_ocr(sample_img)
            texts = [str(b["text"]) for b in blocks if str(b.get("text", "")).strip()]
            if texts:
                _ = translator.translate(texts[:3])
        except Exception as exc:
            logger.warning("Sample E2E warmup skipped: %s", exc)

    try:
        _ = translator.translate(_DUMMY_BATCH_64)
    except Exception as exc:
        logger.warning("CUDA Graph dummy-batch warmup skipped: %s", exc)

    logger.info("All co-resident engines warmed up in %.1fs", time.time() - t0)
    _set_warmup_state(started=True, ready=True, error="")
    return True


if __name__ == "__main__":
    try:
        warmup()
        print("WARMUP_OK")
    except Exception as exc:
        _set_warmup_state(started=True, ready=False, error=str(exc))
        logger.error("Warmup failed: %s", exc)
        traceback.print_exc()
        sys.exit(1)
