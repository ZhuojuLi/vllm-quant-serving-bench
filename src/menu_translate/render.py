"""Translated menu image renderer: foreground color sampling, price-safe inpainting, and layout."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from menu_translate.config import get_runtime_config
from menu_translate.render_typography import (
    FONT_SEARCH_PATHS,
    _bbox_angle_and_true_size,
    _bbox_to_xywh,
    _draw_rotated_text,
    _draw_rotated_text_legacy,
    _draw_text_fast,
    _draw_vertical_text,
    _estimate_fit_size,
    _is_cjk,
    _line_h,
    _load_font_bytes,
    _quantize_font_size,
    _quantize_font_sizes,
    _text_w,
    _wrap_cjk,
    draw_chinese_text,
    get_font,
)

logger = logging.getLogger(__name__)
_CFG = get_runtime_config()
_STROKE_STD_THRESH = float(_CFG["render"]["stroke_bg_std_threshold"])
_DEFAULT_MASK_DILATION = int(_CFG["render"]["mask_dilation_px"])
_JPEG_QUALITY = int(_CFG["render"]["jpeg_quality"])


def _luma(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _choose_text_color(bg_color: tuple[int, int, int]) -> tuple[int, int, int]:
    """Pick high-contrast near-black or near-white foreground color for *bg_color*."""
    return (15, 15, 15) if _luma(bg_color) > 128 else (245, 245, 245)


def _sample_background_color(
    image: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    margin: int = 4,
) -> tuple[int, int, int]:
    """Sample median inner-border background color around a text box."""
    inner_top = min(y + margin, y + h)
    inner_bottom = max(y + h - margin, y)
    inner_left = min(x + margin, x + w)
    inner_right = max(x + w - margin, x)

    strips: list[np.ndarray] = []
    if inner_top > y:
        strips.append(image[y:inner_top, x : x + w].reshape(-1, 3))
    if inner_bottom < y + h:
        strips.append(image[inner_bottom : y + h, x : x + w].reshape(-1, 3))
    if inner_left > x:
        strips.append(image[inner_top:inner_bottom, x:inner_left].reshape(-1, 3))
    if inner_right < x + w:
        strips.append(image[inner_top:inner_bottom, inner_right : x + w].reshape(-1, 3))
    if not strips:
        strips.append(image[y : y + h, x : x + w].reshape(-1, 3))

    all_samples = np.concatenate(strips, axis=0)
    if len(all_samples) == 0:
        return (255, 255, 255)
    med = np.median(all_samples, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _erase_polygon(
    image: np.ndarray,
    bbox: list[list[float]],
    pad: int = 2,
    bg_color: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Erase a rotated polygon region using ``cv2.fillPoly``."""
    import cv2

    pts = np.asarray(bbox, dtype=np.float32)
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    if pad > 0:
        directions = pts - np.array([[cx, cy]], dtype=np.float32)
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        expanded = (pts + (directions / norms) * pad).astype(np.int32)
    else:
        expanded = pts.astype(np.int32)

    if bg_color is None:
        x_int, y_int = int(cx), int(cy)
        h_img, w_img = image.shape[:2]
        region = image[
            max(0, y_int - 5) : min(h_img, y_int + 5),
            max(0, x_int - 5) : min(w_img, x_int + 5),
        ]
        if region.size > 0:
            med = np.median(region.reshape(-1, 3), axis=0)
            bg_color = (int(med[0]), int(med[1]), int(med[2]))
        else:
            bg_color = (255, 255, 255)

    cv2.fillPoly(image, [expanded], bg_color)
    return image


def erase_text_region(
    image: np.ndarray,
    bbox: list[list[float]],
    pad: int = 3,
    bg_color: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Erase text inside *bbox* via polygon mask (tilted) or axis-aligned fill."""
    angle, _, _ = _bbox_angle_and_true_size(bbox)
    if abs(angle) >= 3.0:
        return _erase_polygon(image, bbox, pad, bg_color)

    x, y, w, h = _bbox_to_xywh(bbox)
    h_img, w_img = image.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
    fill_color = bg_color or _sample_background_color(image, x, y, w, h)
    image[y0:y1, x0:x1] = fill_color
    return image


def _sample_text_colors(
    orig_bgr: np.ndarray,
    boxes: list[Any],
) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """Extract eroded Otsu foreground and background RGB pairs for each text box."""
    import cv2

    h, w = orig_bgr.shape[:2]
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    results: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []

    for raw_box in boxes:
        bbox = raw_box.get("bbox", raw_box) if isinstance(raw_box, dict) else raw_box
        pts = np.asarray(bbox)
        x1 = max(0, int(np.min(pts[:, 0])))
        y1 = max(0, int(np.min(pts[:, 1])))
        x2 = min(w, int(np.max(pts[:, 0])))
        y2 = min(h, int(np.max(pts[:, 1])))
        if x2 <= x1 + 1 or y2 <= y1 + 1:
            results.append(((30, 30, 30), (255, 255, 255)))
            continue

        roi_gray = gray[y1:y2, x1:x2]
        roi_bgr = orig_bgr[y1:y2, x1:x2]
        try:
            _, binimg = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except cv2.error:
            bg = _sample_background_color(orig_bgr, x1, y1, x2 - x1, y2 - y1)
            results.append(((30, 30, 30), bg))
            continue

        white = int((binimg == 255).sum())
        black = int(binimg.size - white)
        if min(white, black) < 0.02 * binimg.size:
            bg_bgr_t = _sample_background_color(orig_bgr, x1, y1, x2 - x1, y2 - y1)
            bg_rgb_f = (bg_bgr_t[2], bg_bgr_t[1], bg_bgr_t[0])
            results.append((_choose_text_color(bg_rgb_f), bg_rgb_f))
            continue

        mask = binimg == (255 if white <= black else 0)
        core = cv2.erode(mask.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        sel = core if int(core.sum()) >= 4 else mask
        if int(sel.sum()) >= 4:
            fg_bgr = np.median(roi_bgr[sel], axis=0)
        else:
            sel2 = roi_gray <= np.percentile(roi_gray, 25)
            fg_bgr = (
                np.median(roi_bgr[sel2], axis=0)
                if int(sel2.sum()) > 0
                else np.array([0, 0, 0])
            )

        bg_sel = ~mask
        bg_bgr = (
            np.median(roi_bgr[bg_sel], axis=0)
            if int(bg_sel.sum()) >= 4
            else np.median(roi_bgr.reshape(-1, 3), axis=0)
        )
        fg_rgb = (int(fg_bgr[2]), int(fg_bgr[1]), int(fg_bgr[0]))
        bg_rgb = (int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))
        results.append((fg_rgb, bg_rgb))

    return results


def _needs_stroke(plate_bgr: np.ndarray, bbox: Any) -> bool:
    """Return True when background luminance variance requires a readability stroke."""
    if os.environ.get("DRAW_STROKE", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    import cv2

    pts = np.asarray(bbox)
    x1 = max(0, int(np.min(pts[:, 0])))
    y1 = max(0, int(np.min(pts[:, 1])))
    x2 = min(plate_bgr.shape[1], int(np.max(pts[:, 0])))
    y2 = min(plate_bgr.shape[0], int(np.max(pts[:, 1])))
    roi = plate_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(gray.std()) > _STROKE_STD_THRESH


def _collect_drawable_blocks(
    blocks: list[dict[str, Any]],
    translated_texts: list[str],
) -> list[dict[str, Any]]:
    trans_idx = 0
    out: list[dict[str, Any]] = []
    for block in blocks:
        if block.get("should_translate", True):
            if trans_idx >= len(translated_texts):
                break
            out.append(
                {
                    "bbox": block.get("render_bbox", block["bbox"]),
                    "text": translated_texts[trans_idx],
                    "vertical": block.get("vertical", False),
                    "preserve_bboxes": block.get("preserve_bboxes", []),
                }
            )
            trans_idx += 1
    return out


def _clear_preserved_price_mask(
    erase_mask: np.ndarray,
    blocks_to_draw: list[dict[str, Any]],
) -> None:
    """Zero out dilated erase-mask pixels inside protected price bounding boxes."""
    h_img, w_img = erase_mask.shape[:2]
    for item in blocks_to_draw:
        for preserve_bbox in item.get("preserve_bboxes", []):
            pts = np.asarray(preserve_bbox, dtype=np.float64)
            x1 = max(0, int(np.floor(np.min(pts[:, 0]))))
            y1 = max(0, int(np.floor(np.min(pts[:, 1]))))
            x2 = min(w_img, int(np.ceil(np.max(pts[:, 0]))))
            y2 = min(h_img, int(np.ceil(np.max(pts[:, 1]))))
            if x2 > x1 and y2 > y1:
                erase_mask[y1:y2, x1:x2] = 0


def _save_rgb_jpeg(pil_img: Image.Image, output_path: str) -> str:
    if pil_img.mode != "RGB":
        bg = Image.new("RGB", pil_img.size, (255, 255, 255))
        bg.paste(pil_img, mask=pil_img.split()[3])
        pil_img = bg
    pil_img.save(output_path, "JPEG", quality=_JPEG_QUALITY)
    return output_path


def render_translated_image(
    input_path: str,
    output_path: str,
    blocks: list[dict[str, Any]],
    translated_texts: list[str],
) -> str:
    """Inpaint source text while preserving price pixels, then typeset Chinese translations."""
    if os.environ.get("RENDER_NEW", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return _render_legacy(input_path, output_path, blocks, translated_texts)

    import cv2

    from menu_translate.inpaint import build_text_mask, dilate_mask, inpaint

    pil_img = Image.open(input_path).convert("RGB")
    blocks_to_draw = _collect_drawable_blocks(blocks, translated_texts)
    if not blocks_to_draw:
        return _save_rgb_jpeg(pil_img, output_path)

    orig_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    boxes = [
        [
            float(np.min(np.asarray(it["bbox"])[:, 0])),
            float(np.min(np.asarray(it["bbox"])[:, 1])),
            float(np.max(np.asarray(it["bbox"])[:, 0])),
            float(np.max(np.asarray(it["bbox"])[:, 1])),
        ]
        for it in blocks_to_draw
    ]

    color_info = _sample_text_colors(orig_bgr, blocks_to_draw)
    dilate_px = int(os.environ.get("MASK_DILATION", str(_DEFAULT_MASK_DILATION)))
    erase_mask = dilate_mask(build_text_mask(orig_bgr, boxes), dilate_px)
    _clear_preserved_price_mask(erase_mask, blocks_to_draw)

    plate_bgr = inpaint(orig_bgr, erase_mask, boxes=boxes)
    del erase_mask

    font_sizes = _quantize_font_sizes(blocks_to_draw)
    canvas = Image.fromarray(cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB))
    has_rotated = any(
        abs(_bbox_angle_and_true_size(it["bbox"])[0]) >= 3.0 for it in blocks_to_draw
    )
    if has_rotated:
        canvas = canvas.convert("RGBA")
    draw = ImageDraw.Draw(canvas)

    for i, (item, (fg_rgb, _bg_rgb)) in enumerate(zip(blocks_to_draw, color_info, strict=False)):
        stroke_w = 0
        stroke_color = None
        if _needs_stroke(plate_bgr, item["bbox"]):
            size = font_sizes.get(i, 14)
            stroke_w = max(1, size // 14)
            stroke_color = (255, 255, 255) if _luma(fg_rgb) < 140 else (0, 0, 0)
        _draw_text_fast(
            draw,
            item["text"],
            item["bbox"],
            color=fg_rgb,
            pil_image=canvas if has_rotated else None,
            vertical=item.get("vertical", False),
            size=font_sizes.get(i),
            stroke_width=stroke_w,
            stroke_fill=stroke_color,
        )

    return _save_rgb_jpeg(canvas, output_path)


def _render_legacy(
    input_path: str,
    output_path: str,
    blocks: list[dict[str, Any]],
    translated_texts: list[str],
) -> str:
    """Fallback solid-box erasure renderer when ``RENDER_NEW=0``."""
    pil_img = Image.open(input_path).convert("RGB")
    blocks_to_draw = _collect_drawable_blocks(blocks, translated_texts)
    if not blocks_to_draw:
        return _save_rgb_jpeg(pil_img, output_path)

    image = np.array(pil_img)
    color_info: list[dict[str, tuple[int, int, int]]] = []
    for item in blocks_to_draw:
        x, y, w, h = _bbox_to_xywh(item["bbox"])
        bg = (
            _sample_background_color(image, x, y, w, h)
            if (w > 0 and h > 0)
            else (255, 255, 255)
        )
        color_info.append({"bg": bg, "text": _choose_text_color(bg)})

    for item, ci in zip(blocks_to_draw, color_info, strict=False):
        image = erase_text_region(image, item["bbox"], pad=3, bg_color=ci["bg"])

    has_rotated = any(
        abs(_bbox_angle_and_true_size(it["bbox"])[0]) >= 3.0 for it in blocks_to_draw
    )
    canvas = Image.fromarray(image)
    if has_rotated:
        canvas = canvas.convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    for item, ci in zip(blocks_to_draw, color_info, strict=False):
        _draw_text_fast(
            draw,
            item["text"],
            item["bbox"],
            color=ci["text"],
            pil_image=canvas if has_rotated else None,
            vertical=item.get("vertical", False),
        )
    return _save_rgb_jpeg(canvas, output_path)


__all__ = [
    "FONT_SEARCH_PATHS",
    "_bbox_angle_and_true_size",
    "_bbox_to_xywh",
    "_clear_preserved_price_mask",
    "_draw_rotated_text",
    "_draw_rotated_text_legacy",
    "_draw_text_fast",
    "_draw_vertical_text",
    "_estimate_fit_size",
    "_is_cjk",
    "_line_h",
    "_load_font_bytes",
    "_quantize_font_size",
    "_quantize_font_sizes",
    "_sample_text_colors",
    "_text_w",
    "_wrap_cjk",
    "draw_chinese_text",
    "erase_text_region",
    "get_font",
    "render_translated_image",
]
