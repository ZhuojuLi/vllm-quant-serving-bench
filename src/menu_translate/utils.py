"""Filename sanitization, multi-column reading-order sort, skip filters, and paragraph merging."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

import numpy as np

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)

_THRESH = get_runtime_config()["thresholds"]
MERGE_GAP_RATIO = float(os.environ.get("MERGE_GAP_RATIO", str(_THRESH["merge_gap_ratio"])))
MERGE_X_OVERLAP = float(os.environ.get("MERGE_X_OVERLAP", str(_THRESH["merge_x_overlap"])))

_CURRENCY_CODES = (
    "SAR|EGP|AED|QAR|OMR|BHD|KWD|JOD|LBP|USD|EUR|GBP|JPY|CNY|THB|KRW|INR|RUB|"
    "AUD|CAD|CHF|SEK|NOK|DKK|NZD|SGD|HKD|TWD|MOP|ZAR|BRL|ARS|MXN|CLP|COP|PEN|"
    "UYU|VES|BOB|PYG|GYD|SRD|XOF|XAF|CVE|GMD|GNF|SLL|LRD|GHS|NGN|ETB|KES|UGX|"
    "TZS|RWF|BIF|CDF|AOA|ZMW|MWK|MZN|BWP|NAD|LSL|SZL|ERN|DJF|SOS|KMF|MGA|SCR|"
    "MUR|BND|MYR|IDR|PHP|VND|MMK|KHR|LAK|BDT|NPR|PKR|LKR|MVR|BYN|UAH|PLN|CZK|"
    "HUF|RON|BGN|HRK|RSD|MKD|ALL|BAM|ISK|KGS|TJS|UZS|AFN|IRR|IQD|SYP|YER|SDG|"
    "TND|DZD|MAD|MRU|LYD|XCD|FJD|PGK|WST|TOP|VUV|SBD|KID|TVD|"
    "baht|yen|yuan|won|rupees?|pesos?|dirhams?|riyals?|rials?|rubles?|pence|"
    "pounds?|euros?|dollars?|francs?"
)

_PRICE_PATTERNS = (
    r"^[\-\.\s]*[A-Za-z]{0,3}\s*[\$\£\€\¥R]\s*[\-\d][\d\.,\s]*[\€\$£¥円]?\s*[\.]?$",
    r"^[\d\s\.,]+[\€\$£¥%円]\.?$",
    r"^[\-\.\s]*\d+[\d\.,\-\s]*[A-Za-z]?[\$\€£¥円]?\s*$",
    r"^[A-Za-z]{1,3}\s+[\-\d][\d\.,\s]*[\€\$£¥円]?\s*\.?$",
    r"^[\d\s\.,]+\s*[\€\$£¥Rm]?[\$\€£¥円]?\s*\.?$",
    rf"^[\d\.,\s]+\s*(?:{_CURRENCY_CODES})\.?$",
    r"^[\d\.,\s]+[\€\$£¥円]\s*[\/\.][A-Za-z]+$",
    r"^\(\d+\)\s*[\d\.,]+(?:\s+\(\d+\)\s*[\d\.,]+)+$",
)

_CONNECTING_STARTS = (
    "y ",
    "de ",
    "con ",
    "en ",
    "por ",
    "sin ",
    "sobre ",
    "para ",
    "del ",
    "al ",
    "el ",
    "la ",
    "los ",
    "las ",
    "un ",
    "una ",
    "su ",
    "sus ",
    "and ",
    "with ",
    "or ",
    "in ",
    "on ",
    "by ",
    "for ",
    "to ",
    "of ",
    "und ",
    "mit ",
    "von ",
    "zu ",
    "auf ",
    "bei ",
    "aus ",
    "et ",
    "sur ",
    "avec ",
    "dans ",
    "pour ",
    "sans ",
    "aux ",
    "des ",
    "e ",
    "di ",
    "da ",
    "su ",
    "per ",
    "tra ",
    "fra ",
)

_QUOTE_FRAGMENTS = {'"', "'", "“", "”", "‘", "’", '",', ',"', ",'", "',"}


def sanitize_filename(filename: str) -> str:
    """Extract basename without image suffix and replace unsafe path chars."""
    base = os.path.basename(filename)
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    return re.sub(r"[^\w\-\.]", "_", base)


def sort_blocks_reading_order(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort OCR blocks into top-to-bottom within left-to-right columns."""
    if not blocks:
        return []

    def center_y(block: dict[str, Any]) -> float:
        ys = [float(p[1]) for p in block["bbox"]]
        return sum(ys) / len(ys)

    def center_x(block: dict[str, Any]) -> float:
        xs = [float(p[0]) for p in block["bbox"]]
        return sum(xs) / len(xs)

    def height(block: dict[str, Any]) -> float:
        ys = [float(p[1]) for p in block["bbox"]]
        return max(ys) - min(ys)

    sorted_by_x = sorted(blocks, key=center_x)
    if len(sorted_by_x) <= 1:
        return sorted(blocks, key=center_y)

    columns: list[list[dict[str, Any]]] = []
    current_col = [sorted_by_x[0]]
    avg_h = sum(height(b) for b in blocks) / len(blocks)
    threshold = max(avg_h * 2.0, 30.0)

    for block in sorted_by_x[1:]:
        if abs(center_x(block) - center_x(current_col[-1])) > threshold:
            columns.append(current_col)
            current_col = [block]
        else:
            current_col.append(block)
    columns.append(current_col)

    result: list[dict[str, Any]] = []
    for col in sorted(columns, key=lambda c: center_x(c[0])):
        result.extend(sorted(col, key=center_y))
    return result


def should_skip_translation(text: str) -> bool:
    """Return True for standalone prices, single category letters, or punctuation noise."""
    stripped = text.strip()
    if not stripped:
        return True
    if re.match(r"^[A-Z]$", stripped):
        return True
    if re.match(r"^[一二三四五六七八九十百千]$", stripped):
        return True

    for pat in _PRICE_PATTERNS:
        if re.match(pat, stripped, re.IGNORECASE):
            alpha_ratio = sum(1 for c in stripped if c.isalpha()) / max(len(stripped), 1)
            if alpha_ratio < 0.6:
                return True

    if re.match(r"^[^\w一-鿿぀-ゟ゠-ヿ가-힯]+$", stripped):
        return True
    if len(stripped) <= 2 and not re.search(
        r"[A-Za-z一-鿿぀-ゟ゠-ヿ가-힯؀-ۿ฀-๿]",
        stripped,
    ):
        return True
    return stripped in _QUOTE_FRAGMENTS


def _starts_with_connection(text: str) -> bool:
    lowered = text.strip().lower()
    return any(lowered.startswith(cw) or lowered == cw.strip() for cw in _CONNECTING_STARTS)


def _share_content_words(text1: str, text2: str, min_len: int = 4) -> int:
    def _words(raw: str) -> set[str]:
        return {
            w.lower().strip(",;:.!?()[]\"'")
            for w in raw.split()
            if len(w) >= min_len
        }

    return len(_words(text1) & _words(text2))


def _is_price_like(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 12:
        return False
    has_digit = any(ch.isdigit() for ch in stripped)
    has_currency = any(ch in stripped for ch in "$€£¥円.")
    if not (has_digit or has_currency):
        return False
    letters = sum(1 for ch in stripped if ch.isalpha())
    return letters == 0 or letters / max(1, len(stripped)) <= 0.5


def _is_continuation(text: str) -> bool:
    stripped = text.strip()
    if not stripped or _is_price_like(stripped):
        return False
    if any(ch in stripped for ch in ",;:"):
        return True
    if len(stripped.split()) > 4:
        return True
    return _starts_with_connection(stripped)


def _prev_ends_open(prev_text: str) -> bool:
    cleaned = prev_text.strip()
    if not cleaned:
        return False
    if cleaned[-1] in ",:":
        return True
    words = cleaned.split()
    if not words:
        return False
    last_word = words[-1].strip(",;:.").lower()
    return _starts_with_connection(last_word + " ")


def _should_merge_pair(
    prev_block: dict[str, Any],
    curr_block: dict[str, Any],
    prev_bounds: tuple[float, tuple[float, float], tuple[float, float]],
    curr_bounds: tuple[float, tuple[float, float], tuple[float, float]],
    median_h: float,
) -> bool:
    prev_h, (xi0, xi1), (_yi0, yi1) = prev_bounds
    curr_h, (xj0, xj1), (yj0, _yj1) = curr_bounds

    ov = min(xi1, xj1) - max(xi0, xj0)
    h_ov = ov / max(1.0, min(xi1 - xi0, xj1 - xj0)) if ov > 0 else 0.0
    if h_ov < MERGE_X_OVERLAP:
        return False

    max_h = max(prev_h, curr_h)
    edge_gap = yj0 - yi1
    if not (-max_h <= edge_gap < MERGE_GAP_RATIO * max(max_h, median_h)):
        return False

    prev_txt, curr_txt = str(prev_block["text"]), str(curr_block["text"])
    if _is_price_like(prev_txt) or _is_price_like(curr_txt):
        return False
    if _share_content_words(prev_txt, curr_txt) > 0:
        return False

    prev_cont = _is_continuation(prev_txt)
    curr_cont = _is_continuation(curr_txt)
    return (prev_cont and curr_cont) or (prev_cont and _prev_ends_open(prev_txt))


def _merge_group(
    blocks: list[dict[str, Any]],
    group: list[int],
) -> dict[str, Any]:
    if len(group) == 1:
        return blocks[group[0]]
    merged_text = " ".join(str(blocks[i]["text"]).strip() for i in group)
    xs = [float(p[0]) for i in group for p in blocks[i]["bbox"]]
    ys = [float(p[1]) for i in group for p in blocks[i]["bbox"]]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    avg_conf = sum(float(blocks[i].get("confidence", 0.0)) for i in group) / len(group)
    is_vert = any(bool(blocks[i].get("vertical", False)) for i in group)
    return {
        "text": merged_text,
        "bbox": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "confidence": avg_conf,
        "vertical": is_vert,
    }


def merge_paragraph_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Conservatively merge multi-line prose descriptions when ``MERGE_PARAGRAPHS=1``."""
    default_flag = "1" if _THRESH["merge_paragraphs"] else "0"
    if os.environ.get("MERGE_PARAGRAPHS", default_flag).strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return blocks
    if len(blocks) <= 1:
        return blocks

    bounds: list[tuple[float, tuple[float, float], tuple[float, float]]] = []
    for block in blocks:
        pts = np.asarray(block["bbox"], dtype=np.float64)
        h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
        bounds.append(
            (
                h,
                (float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))),
                (float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))),
            )
        )
    median_h = float(np.median([b[0] for b in bounds]))

    groups: list[list[int]] = []
    current = [0]
    for i in range(1, len(blocks)):
        prev = current[-1]
        if _should_merge_pair(blocks[prev], blocks[i], bounds[prev], bounds[i], median_h):
            current.append(i)
        else:
            groups.append(current)
            current = [i]
    groups.append(current)

    return [_merge_group(blocks, grp) for grp in groups]
