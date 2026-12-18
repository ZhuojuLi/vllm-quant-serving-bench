"""Font byte caching, analytical line-fitting, and horizontal/rotated/vertical text drawing."""

from __future__ import annotations

import io
import logging
import math
import os
import statistics
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)

_CFG = get_runtime_config()
_FONT_STEP = int(_CFG["render"]["font_quantize_step"])
_FONT_CLUSTER_REL = float(_CFG["render"]["font_cluster_rel_tol"])

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_SEARCH_PATHS: list[str] = [
    "/app/assets/NotoSansCJK-Regular.ttc",
    os.path.join(_PROJECT_ROOT, "NotoSansCJK-Regular.ttc"),
    os.path.join(
        os.environ.get("MODELS_ROOT", str(_CFG["models"]["models_root"])),
        "NotoSansCJK-Regular.ttc",
    ),
    "/models/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
]

_font_cache: dict[int, ImageFont.FreeTypeFont] = {}
_font_bytes: bytes | None = None
_WIDTH_CACHE: dict[tuple[int, str], float] = {}
_LINEH_CACHE: dict[int, int] = {}


def _load_font_bytes() -> None:
    """Read font bytes once into RAM so subsequent FreeType instances incur zero disk I/O."""
    global _font_bytes
    for path in FONT_SEARCH_PATHS:
        try:
            if os.path.exists(path):
                with open(path, "rb") as handle:
                    _font_bytes = handle.read()
                logger.info(
                    "Font cached in memory: %s (%.1f MiB)",
                    path,
                    len(_font_bytes) / 1024 / 1024,
                )
                return
        except OSError:
            continue
    raise FileNotFoundError(f"No readable font found in FONT_SEARCH_PATHS: {FONT_SEARCH_PATHS}")


def get_font(size: int) -> ImageFont.FreeTypeFont:
    """Return cached FreeTypeFont for *size*."""
    if size in _font_cache:
        return _font_cache[size]
    if _font_bytes is None:
        _load_font_bytes()
    assert _font_bytes is not None
    font = ImageFont.truetype(io.BytesIO(_font_bytes), size)
    _font_cache[size] = font
    return font


def _bbox_to_xywh(bbox: list[list[float]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))
    return x1, y1, x2 - x1, y2 - y1


def _text_w(draw: ImageDraw.ImageDraw, text: str, font: Any, size: int) -> float:
    key = (size, text)
    width = _WIDTH_CACHE.get(key)
    if width is None:
        width = float(draw.textlength(text, font=font))
        _WIDTH_CACHE[key] = width
    return width


def _line_h(font: Any, size: int) -> int:
    height = _LINEH_CACHE.get(size)
    if height is None:
        bb = font.getbbox("国Ag")
        height = int(bb[3] - bb[1])
        _LINEH_CACHE[size] = height
    return height


def _estimate_fit_size(
    text_w_at_size: float,
    size0: int,
    w: int,
    h: int,
    min_size: int = 8,
) -> int:
    """Analytically estimate largest font size across 1..9 wrapped lines."""
    ratio = text_w_at_size / max(1, size0)
    best_s, best_l = min_size, 99
    for lines_n in range(1, 10):
        s_w = int(w * 0.95 * lines_n / max(ratio, 1e-6))
        s_h = int(h / (1.3 * lines_n))
        cand = min(size0, s_w, s_h)
        if cand < min_size:
            continue
        if cand > best_s or (cand == best_s and lines_n < best_l):
            best_s, best_l = cand, lines_n
    return best_s


def _bbox_angle_and_true_size(bbox: list[list[float]]) -> tuple[float, float, float]:
    """Compute bounding-box tilt angle (deg) and true text-axis width/height."""
    pts = np.asarray(bbox, dtype=np.float32)
    try:
        import cv2

        (_cx, _cy), (w, h), cv_angle = cv2.minAreaRect(pts)
        if w < h:
            w, h = h, w
            cv_angle += 90.0
        return float(cv_angle), float(w), float(h)
    except ImportError:
        top = pts[1] - pts[0]
        left = pts[3] - pts[0]
        w = float(np.linalg.norm(top))
        h = float(np.linalg.norm(left))
        angle = math.degrees(math.atan2(float(top[1]), float(top[0])))
        if w < h:
            w, h = h, w
            angle += 90.0
        return angle, w, h


def _quantize_font_size(size: int, step: int = _FONT_STEP) -> int:
    return max(8, ((size + step // 2) // step) * step)


def _is_cjk(text: str) -> bool:
    if not text:
        return False
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff")
    return cjk > len(text) * 0.3


def _quantize_font_sizes(
    blocks_to_draw: list[dict[str, Any]],
    rel: float = _FONT_CLUSTER_REL,
) -> dict[int, int]:
    """Cluster similar row heights into uniform font sizes across a menu page."""
    if not blocks_to_draw:
        return {}

    def _base(item: dict[str, Any]) -> int:
        pts = np.asarray(item["bbox"], dtype=np.float64)
        h = max(1, int(np.max(pts[:, 1]) - np.min(pts[:, 1])))
        return int(round(h * 0.78))

    vals = [_base(item) for item in blocks_to_draw]
    uniq = sorted(set(vals))
    clusters = [[uniq[0]]]
    for val in uniq[1:]:
        if val <= clusters[-1][-1] * (1.0 + rel):
            clusters[-1].append(val)
        else:
            clusters.append([val])

    rep: dict[int, int] = {}
    for cluster in clusters:
        med = int(round(statistics.median(cluster)))
        for val in cluster:
            rep[val] = med

    return {i: rep.get(vals[i], vals[i]) for i in range(len(blocks_to_draw))}


def _wrap_cjk(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_w: int,
) -> list[str]:
    """Wrap CJK character-by-character while keeping Latin words intact."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(" ")
        elif _is_cjk(ch):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))

    size = int(font.size)
    lines: list[str] = []
    cur = ""
    cur_w = 0.0
    for tok in tokens:
        tok_w = _text_w(draw, tok, font, size)
        if cur and cur_w + tok_w > max_w:
            lines.append(cur.rstrip())
            cur = "" if tok == " " else tok
            cur_w = 0.0 if tok == " " else tok_w
        else:
            cur += tok
            cur_w += tok_w
    if cur.strip():
        lines.append(cur.rstrip())
    return lines or [text]


def _fit_wrapped_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    w: int,
    h: int,
    initial_size: int,
    min_size: int,
) -> tuple[ImageFont.FreeTypeFont, int, list[str], list[int], int]:
    """Fit single-line or bounded 3-step wrapped text inside ``(w, h)``."""
    font_size = _quantize_font_size(initial_size)
    font = get_font(font_size)
    tw = _text_w(draw, text, font, font_size)
    th = _line_h(font, font_size)
    if tw <= w and th <= h:
        return font, font_size, [text], [th], max(1, font_size // 10)

    cand_size = _estimate_fit_size(tw, font_size, w, h, min_size)
    cand_font = get_font(cand_size)
    cand_lines = _wrap_cjk(draw, text, cand_font, w)
    for _ in range(3):
        cand_font = get_font(cand_size)
        cand_lines = _wrap_cjk(draw, text, cand_font, w)
        sp = max(1, cand_size // 10)
        lh = _line_h(cand_font, cand_size)
        fits_w = bool(cand_lines) and all(
            _text_w(draw, ln, cand_font, cand_size) <= w for ln in cand_lines
        )
        fits_h = lh * len(cand_lines) + sp * (len(cand_lines) - 1) <= h
        if fits_w and fits_h:
            break
        cand_size = max(min_size, cand_size - 2)
    else:
        cand_font = get_font(cand_size)
        cand_lines = _wrap_cjk(draw, text, cand_font, w)

    line_heights = [_line_h(cand_font, cand_size)] * len(cand_lines)
    return cand_font, cand_size, cand_lines, line_heights, max(1, cand_size // 10)


def draw_chinese_text(
    pil_image: Image.Image,
    text: str,
    bbox: list[list[float]],
    color: tuple[int, int, int] = (50, 50, 50),
) -> Image.Image:
    """Draw wrapped Chinese text inside *bbox* on *pil_image*."""
    draw = ImageDraw.Draw(pil_image)
    x, y, w, h = _bbox_to_xywh(bbox)
    if w <= 0 or h <= 0:
        return pil_image

    init_size = max(int(h * 0.65), 10)
    min_size = max(8, min(10, h // 4))
    font, used_size, lines, line_heights, spacing = _fit_wrapped_lines(
        draw,
        text,
        w,
        h,
        init_size,
        min_size,
    )
    total_h = sum(line_heights) + (len(lines) - 1) * spacing
    current_y = y + max(0, (h - total_h) // 2) - max(1, used_size // 10)
    for line, lh in zip(lines, line_heights, strict=False):
        draw.text((x + 3, current_y), line, fill=color, font=font)
        current_y += lh + spacing
    return pil_image


def _draw_text_fast(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: list[list[float]],
    color: tuple[int, int, int] = (30, 30, 30),
    pil_image: Image.Image | None = None,
    vertical: bool = False,
    size: int | None = None,
    stroke_width: int = 0,
    stroke_fill: tuple[int, int, int] | None = None,
) -> None:
    """Dispatch vertical, rotated, or cached horizontal CJK text rendering."""
    if vertical and _is_cjk(text):
        _draw_vertical_text(draw, text, bbox, color)
        return

    angle, true_w, true_h = _bbox_angle_and_true_size(bbox)
    if abs(angle) >= 3.0:
        if pil_image is not None:
            _draw_rotated_text(pil_image, text, bbox, color, angle, true_w, true_h)
        else:
            _draw_rotated_text_legacy(draw, text, bbox, color, angle, true_w, true_h)
        return

    x, y, w, h = _bbox_to_xywh(bbox)
    if w <= 0 or h <= 0:
        return

    init_size = size if size is not None else max(int(h * 0.65), 10)
    min_size = 8 if size is not None else max(8, min(10, h // 4))
    best_font, best_size, lines, line_heights, spacing = _fit_wrapped_lines(
        draw,
        text,
        w,
        h,
        init_size,
        min_size,
    )

    total_h = sum(line_heights) + (len(lines) - 1) * spacing
    current_y = y + max(0, (h - total_h) // 2) - max(1, best_size // 10)
    for line, lh in zip(lines, line_heights, strict=False):
        draw.text(
            (x + 3, current_y),
            line,
            fill=color,
            font=best_font,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        current_y += lh + spacing


def _draw_rotated_text(
    pil_image: Image.Image,
    text: str,
    bbox: list[list[float]],
    color: tuple[int, int, int],
    angle: float,
    true_w: float,
    true_h: float,
) -> None:
    """Render text on an RGBA scratch canvas, rotate to match *angle*, and paste centered."""
    if true_w <= 0 or true_h <= 0:
        return
    w_int = max(1, int(true_w))
    h_int = max(1, int(true_h))
    init_size = max(int(h_int * 0.65), 10)
    min_size = max(8, min(10, h_int // 4))

    tmp_img = Image.new("RGBA", (max(w_int * 2, 100), max(h_int * 2, 100)), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp_img)
    best_font, best_size, lines, line_heights, spacing = _fit_wrapped_lines(
        tmp_draw,
        text,
        w_int,
        h_int,
        init_size,
        min_size,
    )
    total_h = sum(line_heights) + spacing * (len(lines) - 1)

    pad = 4
    canvas_w = w_int + pad * 2
    canvas_h = max(1, total_h) + pad * 2
    text_img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    text_draw = ImageDraw.Draw(text_img)

    current_y = max(0, (canvas_h - total_h) // 2 - max(1, best_size // 10))
    for line, lh in zip(lines, line_heights, strict=False):
        text_draw.text((pad, current_y), line, fill=(*color, 255), font=best_font)
        current_y += lh + spacing

    rotated = text_img.rotate(
        -angle,
        expand=True,
        resample=Image.BICUBIC,
        fillcolor=(0, 0, 0, 0),
    )
    pts = np.asarray(bbox, dtype=np.float64)
    rw, rh = rotated.size
    paste_x = int(pts[:, 0].mean() - rw / 2.0)
    paste_y = int(pts[:, 1].mean() - rh / 2.0)
    pil_image.paste(rotated, (paste_x, paste_y), rotated)


def _draw_rotated_text_legacy(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: list[list[float]],
    color: tuple[int, int, int],
    angle: float,
    true_w: float,
    true_h: float,
) -> None:
    target = getattr(draw, "_image", None) or Image.new("RGBA", (1, 1))
    _draw_rotated_text(target, text, bbox, color, angle, true_w, true_h)


def _draw_vertical_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: list[list[float]],
    color: tuple[int, int, int],
) -> None:
    """Render CJK text top-to-bottom, right-to-left inside a vertical bounding box."""
    x, y, w, h = _bbox_to_xywh(bbox)
    if w <= 0 or h <= 0:
        return
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return

    font_size = _quantize_font_size(max(int(w * 0.72), 8))
    min_font_size = max(8, min(10, w // 2))
    best: tuple[ImageFont.FreeTypeFont, int, int, int, int] | None = None

    for fsize in range(font_size, min_font_size - 1, -1):
        font = get_font(fsize)
        per_col = max(1, int(h // fsize))
        n_cols = (len(chars) + per_col - 1) // per_col
        total_w = n_cols * fsize + max(0, n_cols - 1)
        if total_w <= w:
            best = (font, fsize, per_col, n_cols, fsize)
            break
        if best is None:
            best = (font, fsize, per_col, n_cols, fsize)

    if best is None:
        font = get_font(min_font_size)
        per_col = max(1, int(h // min_font_size))
        n_cols = (len(chars) + per_col - 1) // per_col
        best = (font, min_font_size, per_col, n_cols, min_font_size)

    font, cell_h, per_col, _n_cols, fsize = best
    columns = [chars[i : i + per_col] for i in range(0, len(chars), per_col)]
    total_h = min(cell_h * per_col, cell_h * max(len(c) for c in columns))
    start_y = y + max(0, (h - total_h) // 2)

    for col_idx, column in enumerate(columns):
        x_col = x + w - (col_idx + 1) * (fsize + 1)
        col_h = cell_h * len(column)
        y_offset = start_y + max(0, (total_h - col_h) // 2)
        for char_idx, ch in enumerate(column):
            char_w = draw.textbbox((0, 0), ch, font=font)[2]
            char_x = x_col + max(0.0, (fsize - char_w) / 2.0)
            draw.text((char_x, y_offset + char_idx * cell_h), ch, fill=color, font=font)
