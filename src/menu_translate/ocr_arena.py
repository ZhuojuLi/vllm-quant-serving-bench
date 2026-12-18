"""ORT BFCArena canonical dimension bucketing, OOM recovery state, and box geometry.

Pure NumPy at import time so canonical ``2560x2560`` padding, aspect-ratio width
bucketing, OOM classification, circuit-breaker state, and bounding-box de-overlapping
can be exercised in lightweight CPU-only CI without OpenCV or ONNX Runtime installed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from menu_translate.config import get_runtime_config

_CFG = get_runtime_config()
DET_FIXED_SIZE: int = int(_CFG["ocr_buckets"]["det_canonical_padded_size"])
DET_NATIVE_MAX: int = int(_CFG["ocr_buckets"]["det_native_max_side"])
WATERMARK_ANGLE_THRESHOLD: float = float(_CFG["thresholds"]["watermark_angle_deg"])
OCR_REC_WIDE_RATIO: float = float(
    os.environ.get("OCR_REC_WIDE_RATIO", str(_CFG["ocr_buckets"]["rec_wide_aspect_ratio"]))
)
OCR_REC_ULTRAWIDE_RATIO: float = float(
    os.environ.get(
        "OCR_REC_ULTRAWIDE_RATIO",
        str(_CFG["ocr_buckets"]["rec_ultrawide_aspect_ratio"]),
    )
)
UPSCALE_MIN_SIDE: int = int(_CFG["ocr_buckets"]["upscale_min_side"])
UPSCALE_MAX_FACTOR: float = float(_CFG["ocr_buckets"]["upscale_max_factor"])
UPSCALE_MEDIAN_BOX_HEIGHT: float = float(_CFG["ocr_buckets"]["upscale_median_box_height_px"])
MAX_REBUILDS_BEFORE_TRIP: int = int(
    _CFG["vram_budget"]["ocr_max_rebuilds_before_circuit_break"]
)

_LETTER_RE = re.compile(r"[A-Za-zÀ-ɏ一-鿿぀-ヿ가-힯฀-๿؀-ۿ]")


@dataclass
class ArenaCircuitBreaker:
    """Track ORT session rebuilds and trip upscale retries after repeated OOMs."""

    max_rebuilds: int = MAX_REBUILDS_BEFORE_TRIP
    rebuild_count: int = 0
    rebuilding: bool = False
    upscale_retry_disabled: bool = False

    def record_rebuild_attempt(self) -> bool:
        """Increment rebuild counter and return True when the circuit first trips."""
        self.rebuild_count += 1
        if self.rebuild_count >= self.max_rebuilds and not self.upscale_retry_disabled:
            self.upscale_retry_disabled = True
            return True
        return False

    def reset(self) -> None:
        self.rebuild_count = 0
        self.rebuilding = False
        self.upscale_retry_disabled = False


def pad_det_input(
    img: np.ndarray,
    native_max: int = DET_NATIVE_MAX,
    canonical_size: int = DET_FIXED_SIZE,
) -> np.ndarray:
    """Converge high-resolution detector inputs to a single canonical square bucket.

    Images with ``max(H, W) <= native_max`` (2048) pass through untouched.
    Images with ``max(H, W) > native_max`` are right- and bottom-padded with zeros
    to ``L x L`` where ``L = max(canonical_size, max(H, W))`` (``2560x2560`` for
    ``(2048, 2560]``). Because top and left padding are strictly ``0``, detector
    output coordinates have zero offset relative to the original image while
    ONNX Runtime's BFCArena caches only one high-resolution workspace shape.
    """
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= native_max:
        return img
    target = max(canonical_size, long_side)
    if h == target and w == target:
        return img
    out_shape = (target, target, *img.shape[2:])
    padded = np.zeros(out_shape, dtype=img.dtype)
    padded[:h, :w] = img
    return padded


def is_ort_oom(exc: BaseException) -> bool:
    """Return True when *exc* matches an ONNX Runtime BFCArena / CUDA OOM signature."""
    msg = str(exc)
    return (
        "Available memory" in msg
        or "out of memory" in msg.lower()
        or "RUNTIME_EXCEPTION" in msg
    )


def crop_img_list(img: np.ndarray, boxes: Any) -> list[np.ndarray]:
    """Crop axis-aligned bounding regions from *img* for recognition."""
    h, w = img.shape[:2]
    crops: list[np.ndarray] = []
    for box in boxes:
        pts = np.asarray(box)
        x_min = max(0, int(pts[:, 0].min()))
        x_max = min(w, int(pts[:, 0].max()))
        y_min = max(0, int(pts[:, 1].min()))
        y_max = min(h, int(pts[:, 1].max()))
        if x_min >= x_max or y_min >= y_max:
            crops.append(np.full((48, 48, 3), 255, dtype=np.uint8))
        else:
            crops.append(img[y_min:y_max, x_min:x_max, :])
    return crops


def calc_box_angle(bbox: Any) -> float:
    """Return absolute top-edge tilt angle in degrees."""
    if bbox is None or len(bbox) < 2:
        return 0.0
    pts = np.asarray(bbox, dtype=np.float64)
    top_edge = pts[1] - pts[0]
    angle = float(np.arctan2(top_edge[1], top_edge[0]) * 180.0 / np.pi)
    return abs(angle)


def adaptive_watermark_threshold(det_boxes: Any) -> float:
    """Compute tilt-adaptive watermark angle cutoff for tilted camera captures."""
    if det_boxes is None or len(det_boxes) == 0:
        return 30.0
    angles = np.array([calc_box_angle(b) for b in det_boxes], dtype=np.float64)
    p50 = float(np.median(angles))
    if p50 < 5.0:
        return 30.0
    if p50 < 15.0:
        return max(30.0, float(np.percentile(angles, 75)) + 15.0)
    return max(35.0, float(np.percentile(angles, 90)) + 15.0)


def bucket_crops_by_width(
    crops: list[np.ndarray],
    wide_ratio: float | None = None,
    ultrawide_ratio: float | None = None,
) -> dict[str, list[tuple[int, np.ndarray]]]:
    """Group recognition crops by width/height ratio to avoid batch padding waste."""
    w_ratio = OCR_REC_WIDE_RATIO if wide_ratio is None else wide_ratio
    uw_ratio = OCR_REC_ULTRAWIDE_RATIO if ultrawide_ratio is None else ultrawide_ratio
    buckets: dict[str, list[tuple[int, np.ndarray]]] = {
        "regular": [],
        "wide": [],
        "ultrawide": [],
    }
    for i, crop in enumerate(crops):
        h, w = crop.shape[:2]
        ratio = w / max(1.0, float(h))
        if w_ratio <= 0 or ratio <= w_ratio:
            buckets["regular"].append((i, crop))
        elif ratio <= uw_ratio:
            buckets["wide"].append((i, crop))
        else:
            buckets["ultrawide"].append((i, crop))
    return buckets


def is_price_block(block: dict[str, Any]) -> bool:
    """Return True when *block* looks like a short numeric/currency price box."""
    text = str(block.get("text", "")).strip()
    if not text or len(text) > 12:
        return False
    has_digit = any(ch.isdigit() for ch in text)
    has_currency = any(ch in text for ch in "$€£¥円.")
    if not (has_digit or has_currency):
        return False
    letters = sum(1 for ch in text if ch.isalpha())
    return letters == 0 or letters / max(1, len(text)) <= 0.5


def _trim_price_text_overlaps(
    rects: list[list[float]],
    price_flags: list[bool],
) -> None:
    n = len(rects)
    for i in range(n):
        for j in range(i + 1, n):
            if price_flags[i] == price_flags[j]:
                continue
            p_idx, t_idx = (i, j) if price_flags[i] else (j, i)
            pr, tr = rects[p_idx], rects[t_idx]
            v_overlap = min(pr[3], tr[3]) - max(pr[1], tr[1])
            min_h = min(pr[3] - pr[1], tr[3] - tr[1])
            if v_overlap <= 0.2 * max(1.0, min_h):
                continue
            p_center = (pr[0] + pr[2]) / 2.0
            t_center = (tr[0] + tr[2]) / 2.0
            if p_center > t_center and tr[0] + 2 < pr[0] < tr[2]:
                tr[2] = pr[0]
            elif p_center < t_center and tr[0] < pr[2] < tr[2] - 2:
                tr[0] = pr[2]


def _trim_vertical_overlaps(rects: list[list[float]]) -> None:
    n = len(rects)
    for _ in range(2):
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                upper, lower = rects[i], rects[j]
                if upper[1] >= lower[1]:
                    continue
                x_ov = min(upper[2], lower[2]) - max(upper[0], lower[0])
                if x_ov <= 0.2 * min(upper[2] - upper[0], lower[2] - lower[0]):
                    continue
                if upper[3] > lower[1]:
                    mid = (upper[3] + lower[1]) / 2.0
                    if upper[1] + 2 < mid < lower[3] - 2:
                        upper[3] = mid
                        lower[1] = mid


def deoverlap_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trim horizontal price-vs-text overlaps and same-column vertical overlaps."""
    if os.environ.get("OCR_DEOVERLAP", "1").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return blocks
    if len(blocks) <= 1:
        return blocks

    rects: list[list[float]] = []
    for block in blocks:
        pts = np.asarray(block["bbox"], dtype=np.float64)
        rects.append(
            [
                float(pts[:, 0].min()),
                float(pts[:, 1].min()),
                float(pts[:, 0].max()),
                float(pts[:, 1].max()),
            ]
        )
    price_flags = [is_price_block(b) for b in blocks]
    _trim_price_text_overlaps(rects, price_flags)
    _trim_vertical_overlaps(rects)

    for block, (x1, y1, x2, y2) in zip(blocks, rects, strict=False):
        block["bbox"] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return blocks


def is_weak_result(blocks: list[dict[str, Any]]) -> bool:
    """Return True when no block contains alphabetic/script characters."""
    return not any(_LETTER_RE.search(str(b.get("text", ""))) for b in blocks)


def content_score(blocks: list[dict[str, Any]]) -> int:
    """Count total alphabetic/script characters across *blocks*."""
    return sum(len(_LETTER_RE.findall(str(b.get("text", "")))) for b in blocks)


def needs_upscale_retry(blocks: list[dict[str, Any]], long_side: int) -> bool:
    """Return True when small median box height or sparse large-image recall suggests upscaling."""
    letter_blocks = [b for b in blocks if _LETTER_RE.search(str(b.get("text", "")))]
    heights: list[float] = []
    for block in letter_blocks:
        pts = np.asarray(block["bbox"], dtype=np.float64)
        h = float((np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])) / 2.0)
        heights.append(h)
    if heights and float(np.median(heights)) < UPSCALE_MEDIAN_BOX_HEIGHT:
        return True
    return len(letter_blocks) < 40 and long_side >= 1000


def enhance_weak_image(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Apply dark-menu inversion, CLAHE, bilateral denoising, and small-image 2x upscale."""
    import cv2

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    if (gray < 60).mean() >= 0.6 and gray.mean() < 90:
        out = clahe.apply(cv2.bitwise_not(gray))
    else:
        out = clahe.apply(gray)
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    out = cv2.bilateralFilter(out, d=5, sigmaColor=30, sigmaSpace=30)

    if min(h, w) < 800:
        out = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        kernel = np.array(
            [[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]],
            dtype=np.float32,
        )
        out = cv2.filter2D(out, -1, kernel)

    eh, ew = out.shape[:2]
    return out, w / ew, h / eh


# Internal aliases preserved for backward compatibility
_pad_det_input = pad_det_input
_is_ort_oom = is_ort_oom
_crop_img_list = crop_img_list
_calc_box_angle = calc_box_angle
_adaptive_watermark_threshold = adaptive_watermark_threshold
_bucket_crops_by_width = bucket_crops_by_width
_is_price_block = is_price_block
_deoverlap_blocks = deoverlap_blocks
_is_weak_result = is_weak_result
_content_score = content_score
_needs_upscale_retry = needs_upscale_retry
_enhance_weak_image = enhance_weak_image
