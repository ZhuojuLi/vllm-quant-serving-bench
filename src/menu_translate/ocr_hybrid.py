"""Optional hybrid vision-language OCR router with Thai hallucination fallback to PP-OCRv6."""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)

_DEFAULT_VL_DIR = str(get_runtime_config()["models"]["vl_ocr_model_dir"])
VL_MODEL_PATH = os.environ.get("VL_MODEL", _DEFAULT_VL_DIR)
VL_MAX_PIXELS = int(os.environ.get("VL_MAX_PIXELS", "1280"))
VL_GPU_MEM = float(os.environ.get("VL_GPU_MEM", "0.05"))
VL_MAX_TOKENS = int(os.environ.get("VL_MAX_TOKENS", "2048"))

_SPOTTING_PROMPT = "Spotting:"
_LINE_RE = re.compile(r"^(.*?)((?:<\|LOC_\d+\|>){4,10})\s*$")
_LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")

_LATEX_RE = re.compile(r"\\\(|\\frac|\\times|\\mu|\^")
_NO_VOWEL_RE = re.compile(r"^[A-Za-z]{5,}$")
_THAI_GIBBERISH_RE = re.compile(r"oundrlo|counau|ound\b|IIGV|hibou", re.IGNORECASE)
_REPEAT_CHAR_RE = re.compile(r"([A-Za-z])\1{2,}")
_LONG_TOKEN_RE = re.compile(r"^[A-Za-z]{12,}$")
_SCRIPT_RE = re.compile(r"[؀-ۿก-๙぀-ヿ一-鿿]")


def _has_vowel(text: str) -> bool:
    return bool(re.search(r"[aeiouAEIOU]", text))


def detect_thai_signature(texts: list[str]) -> bool:
    """Detect LaTeX/gibberish signatures emitted when VL OCR encounters Thai scripts."""
    n = len(texts)
    if n == 0:
        return False
    latex = sum(1 for t in texts if _LATEX_RE.search(t) and not _SCRIPT_RE.search(t))
    gib = sum(
        1
        for t in texts
        if _THAI_GIBBERISH_RE.search(t)
        or _REPEAT_CHAR_RE.search(t.strip())
        or _LONG_TOKEN_RE.match(t.strip())
        or (_NO_VOWEL_RE.match(t.strip()) and not _has_vowel(t.strip()))
    )
    if n <= 5 and gib >= 1:
        return True
    return latex >= 3 or gib >= 3


def parse_spotting(output: str, img_w: int, img_h: int) -> list[dict[str, Any]]:
    """Parse ``<|LOC_n|>`` spotting lines into deduplicated OCR blocks."""
    blocks: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for line in output.splitlines():
        match = _LINE_RE.match(line.strip())
        if not match:
            continue
        text = match.group(1).strip()
        locs = [int(v) for v in _LOC_RE.findall(match.group(2))]
        if not text or len(locs) < 4:
            continue
        if len(locs) >= 8:
            locs = locs[:8]
            pts = [
                [locs[i] / 1000.0 * img_w, locs[i + 1] / 1000.0 * img_h]
                for i in range(0, 8, 2)
            ]
        else:
            x1, y1, x2, y2 = locs[:4]
            pts = [
                [x1 / 1000.0 * img_w, y1 / 1000.0 * img_h],
                [x2 / 1000.0 * img_w, y1 / 1000.0 * img_h],
                [x2 / 1000.0 * img_w, y2 / 1000.0 * img_h],
                [x1 / 1000.0 * img_w, y2 / 1000.0 * img_h],
            ]
        key = (text, tuple(round(p) for pt in pts for p in pt))
        if key in seen:
            continue
        seen.add(key)
        blocks.append(
            {
                "text": text,
                "bbox": [[round(x, 1), round(y, 1)] for x, y in pts],
                "confidence": 1.0,
            }
        )
    return blocks


class OcrVL:
    """Lazy singleton PaddleOCR-VL vLLM spotting engine."""

    _instance: OcrVL | None = None

    def __init__(self) -> None:
        from vllm import LLM, SamplingParams

        logger.info("Loading PaddleOCR-VL: %s (gpu_mem=%s)", VL_MODEL_PATH, VL_GPU_MEM)
        self.llm = LLM(
            model=VL_MODEL_PATH,
            trust_remote_code=True,
            max_model_len=8192,
            gpu_memory_utilization=VL_GPU_MEM,
            limit_mm_per_prompt={"image": 1},
            mm_processor_kwargs={
                "images_kwargs": {
                    "size": {
                        "shortest_edge": 28 * 28,
                        "longest_edge": VL_MAX_PIXELS * 28 * 28,
                    }
                }
            },
        )
        self.sampling = SamplingParams(
            temperature=0.0,
            max_tokens=VL_MAX_TOKENS,
            repetition_penalty=1.1,
        )

    @classmethod
    def get(cls) -> OcrVL:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def spotting(self, image: Any) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_pil", "image_pil": image},
                    {"type": "text", "text": _SPOTTING_PROMPT},
                ],
            }
        ]
        out = self.llm.chat(messages, self.sampling)
        return str(out[0].outputs[0].text)


def run_ocr_hybrid(
    image_path: str,
    legacy_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Run VL spotting with automatic fallback to PP-OCRv6 on Thai signatures."""
    from PIL import Image

    t0 = time.time()
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    output = OcrVL.get().spotting(image)
    blocks = parse_spotting(output, w, h)

    if legacy_fallback and detect_thai_signature([str(b["text"]) for b in blocks]):
        from menu_translate import ocr_paddle

        return ocr_paddle.run_ocr(image_path)

    logger.info("Hybrid VL OCR: %d blocks in %dms", len(blocks), int((time.time() - t0) * 1000))
    return blocks
