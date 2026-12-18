"""Multilingual OCR script probing heuristics, Arabic RTL/digit repair, and spacing cleanup."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)

_FALLBACK_MIN_CONF = float(get_runtime_config()["thresholds"]["fallback_min_confidence"])

_COMMON_ACCENTS = set(
    "éèêëàâäùûüôöîïçñáíóúýâêôãõåäö"
    "ÉÈÊËÀÂÄÙÛÜÔÖÎÏÇÑÁÍÓÚÝÂÊÔÃÕÅÄÖ"
    "ßøØæÆœŒ"
)

_V6_SUPPORTED_RANGES = (
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x3040, 0x30FF),  # Hiragana + Katakana
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0xFF66, 0xFF9D),  # Halfwidth Katakana
    (0xAC00, 0xD7AF),  # Hangul Syllables
)

_AR_DIGIT_TRANS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

_COMMON_SHORT_PREPOSITIONS = {
    "AU",
    "DU",
    "DE",
    "LE",
    "LA",
    "LES",
    "DES",
    "UN",
    "UNE",
    "ET",
    "EN",
    "EL",
    "AL",
    "DEL",
    "OF",
    "TO",
    "IN",
    "ON",
    "AT",
}

_SHORT_WORDS = _COMMON_SHORT_PREPOSITIONS | {
    "CE",
    "D",
    "L",
    "N",
    "S",
    "THE",
    "AN",
    "BE",
    "BY",
    "CON",
    "POR",
    "LOS",
    "LAS",
    "Y",
    "O",
    "E",
    "MIT",
    "VON",
    "ZUM",
    "ZUR",
    "UND",
    "DER",
    "DIE",
    "DAS",
    "DI",
    "DA",
    "IL",
    "LO",
    "GLI",
}

_COMMON_VOCAB = (
    "lobster",
    "bisque",
    "chocolate",
    "brownie",
    "oysters",
    "olives",
    "mushroom",
    "mushrooms",
    "chicken",
    "carrot",
    "potato",
    "cheese",
    "cheeses",
    "artisan",
    "artisanal",
    "vanilla",
    "brioche",
    "lemon",
    "orange",
    "onion",
    "bacon",
    "tomato",
    "cauliflower",
    "seaweed",
    "pumpkin",
    "cannelloni",
    "parmesan",
    "balsamic",
    "pecan",
    "praline",
    "caramel",
    "whiskey",
    "sorbet",
    "trout",
    "chardonnay",
    "pinot",
    "seafood",
    "chive",
    "asparagus",
    "sugared",
    "farfalle",
    "braised",
    "charred",
    "grilled",
    "seasonal",
    "traditional",
    "selection",
    "lifestyle",
    "members",
    "available",
    "subject",
    "service",
    "charge",
    "prevailing",
    "goods",
    "taxes",
    "notify",
    "allergies",
    "dietary",
    "restrictions",
    "certified",
    "sustainable",
    "regionally",
    "sourced",
    "recommended",
    "vegetarian",
    "vegan",
    "courses",
    "glass",
    "white",
    "red",
    "flat",
    "bread",
    "anchovy",
    "herb",
    "egg",
    "dressing",
    "salad",
    "warm",
    "sea",
    "bass",
    "stew",
    "beef",
    "pearl",
    "soup",
    "leek",
    "foam",
    "aged",
    "curd",
    "cocktail",
    "mocktail",
    "bloom",
    "aurora",
    "fizzy",
    "lifting",
    "dream",
    "juice",
    "prosecco",
    "soda",
    "water",
    "cranberry",
    "yuzu",
    "peche",
    "liqueur",
    "fraise",
    "bois",
    "diplomat",
    "market",
    "chef",
    "main",
    "oil",
    "zest",
    "confit",
    "papillote",
    "tarte",
    "pissaladiere",
    "loup",
    "daube",
    "provencale",
    "boeuf",
    "tropezi",
    "coq",
    "vin",
    "terroirs",
    "france",
    "provence",
    "diner",
    "maison",
    "boulud",
    "marina",
    "sands",
    "menu",
    "mac",
    "jean",
    "loron",
    "edouard",
    "delaunay",
    "bourgogne",
    "septembre",
    "armagnac",
    "aioli",
    "frisee",
    "frise",
    "creme",
    "fraiche",
    "barigoule",
    "beurre",
    "blanc",
    "puree",
    "noir",
    "pesto",
    "spatzle",
)

_MENU_VOCAB: set[str] | None = None


def _script_ratio(text: str, lo: int, hi: int) -> float:
    if not text:
        return 0.0
    n = sum(1 for ch in text if lo <= ord(ch) <= hi)
    return n / len(text)


def _thai_ratio(text: str) -> float:
    return _script_ratio(text, 0x0E00, 0x0E7F)


def _arabic_ratio(text: str) -> float:
    return _script_ratio(text, 0x0600, 0x06FF)


def _is_suspicious_gibberish(text: str) -> bool:
    """Detect non-supported script hallucinations emitted by PP-OCRv6 rec."""
    if not text or len(text.strip()) < 2:
        return False
    alpha = 0
    weird = 0
    for ch in text:
        if ch.isalpha():
            alpha += 1
            cp = ord(ch)
            if (
                cp > 0x7F
                and ch not in _COMMON_ACCENTS
                and not any(lo <= cp <= hi for lo, hi in _V6_SUPPORTED_RANGES)
            ):
                weird += 1
    return alpha >= 2 and weird >= 1


def _should_probe_fallback(v6_txts: list[str], v6_scores: list[float]) -> bool:
    """Decide whether v6 outputs warrant probing Thai/Arabic fallback recognizers."""
    n = len(v6_txts)
    if n == 0:
        return True
    non_empty = [(t, s) for t, s in zip(v6_txts, v6_scores, strict=False) if t.strip()]
    if not non_empty:
        return True

    for text, score in non_empty:
        if _is_suspicious_gibberish(text) or score < 0.60:
            return True

    avg_conf = sum(s for _, s in non_empty) / len(non_empty)
    empty_rate = 1.0 - len(non_empty) / n
    if avg_conf < 0.55 or empty_rate >= 0.25:
        return True

    ascii_only = sum(1 for t, _ in non_empty if re.match(r"^[\x00-\x7F\s]+$", t))
    ascii_ratio = ascii_only / len(non_empty)
    if ascii_ratio > 0.6 and avg_conf < 0.70:
        return True

    low_conf_blocks = sum(1 for _, s in non_empty if s < 0.65)
    return low_conf_blocks >= 3 and low_conf_blocks / len(non_empty) >= 0.25


def _use_fallback(fb_text: str, fb_score: float) -> bool:
    return bool(fb_text.strip()) and fb_score >= _FALLBACK_MIN_CONF


def _is_arabic(text: str) -> bool:
    if not text:
        return False
    return len(re.findall(r"[؀-ۿ]", text)) > len(text) * 0.3


def _is_thai(text: str) -> bool:
    if not text:
        return False
    return len(re.findall(r"[฀-๿]", text)) > len(text) * 0.3


def _arabic_digit_suspicion(ar_text: str, v6_text: str) -> bool:
    normalized = ar_text.translate(_AR_DIGIT_TRANS)
    ar_digits = re.findall(r"\d+", normalized)
    v6_digits = re.findall(r"\d+", v6_text or "")
    if ar_digits and ar_digits != v6_digits:
        return True
    return "سعر" in normalized or "عر" in normalized


def _audit_arabic_digits(ar_text: str, v6_text: str) -> str:
    """Cross-check Arabic mobile recognizer digits against PP-OCRv6 Latin digits."""
    text = ar_text.translate(_AR_DIGIT_TRANS)
    raw_v6 = re.findall(r"\d+", v6_text or "")
    v6_digits = [d[1:] if len(d) > 3 and d.startswith("8") else d for d in raw_v6]
    ar_digits = re.findall(r"\d+", text)
    if not v6_digits:
        return text
    if ar_digits and len(ar_digits) == len(v6_digits) and ar_digits != v6_digits:
        it = iter(v6_digits)
        text = re.sub(r"\d+", lambda _m: next(it), text)
        logger.info("Arabic digit audit: %s -> %s", ar_digits, v6_digits)
    elif not ar_digits and "سعر" in text:
        cands = [d for d in v6_digits if len(d) <= 3]
        if cands:
            best = max(cands, key=len)
            text = re.sub(r"سعر", best + " سعر", text, count=1)
    return text


def _is_likely_noise(text: str, conf: float) -> bool:
    """Filter decorative punctuation fragments and low-confidence single-char noise."""
    cleaned = text.strip()
    if not cleaned:
        return True
    if re.match(r"^[^\w一-鿿぀-ゟ゠-ヿ가-힯]+$", cleaned):
        return True
    if len(cleaned) == 1 and conf < 0.7:
        return True
    if re.match(r"^[一-鿿぀-ゟ゠-ヿ]+$", cleaned) and conf < 0.5:
        return True
    return len(cleaned) <= 2 and bool(re.match(r"^[\d\s\W]+$", cleaned)) and conf < 0.6


def _reorder_arabic(text: str) -> str:
    """Convert PP-OCRv5 LTR Arabic character and word ordering back to logical RTL."""
    words = re.split(r"(\s+)", text)
    char_reversed = [
        w[::-1] if w.strip() and _is_arabic(w) else w
        for w in words
    ]
    rejoined = "".join(char_reversed)

    tokens = re.split(r"(\s+)", rejoined)
    content_words = [t for t in tokens if t.strip()]
    if content_words and all(_is_arabic(t) for t in content_words) and len(content_words) > 1:
        reversed_words = list(reversed(content_words))
        out: list[str] = []
        idx = 0
        for tok in tokens:
            if tok.strip():
                out.append(reversed_words[idx])
                idx += 1
            else:
                out.append(tok)
        return "".join(out)
    return rejoined


def _get_menu_vocab() -> set[str]:
    """Lazily build culinary vocabulary set for OCR spacing repair."""
    global _MENU_VOCAB
    if _MENU_VOCAB is not None:
        return _MENU_VOCAB

    vocab = set(_COMMON_VOCAB)
    glossary_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data",
        "glossary.json",
    )
    if os.path.exists(glossary_path):
        try:
            with open(glossary_path, encoding="utf-8") as handle:
                glossary = json.load(handle)
            for lang_dict in glossary.values():
                if isinstance(lang_dict, dict):
                    for k, v in lang_dict.items():
                        vocab.add(str(k).lower())
                        if isinstance(v, str):
                            vocab.add(v.lower())
        except Exception:
            pass

    _MENU_VOCAB = vocab
    return _MENU_VOCAB


def _restore_merged_prepositions(text: str, vocab: set[str]) -> str:
    for word in sorted(_COMMON_SHORT_PREPOSITIONS, key=len, reverse=True):
        pattern = re.compile(r"\b" + re.escape(word) + r"([A-Z]{2,})\b")

        def _maybe_split(match: re.Match[str], prefix: str = word) -> str:
            full = match.group(0)
            right = match.group(1)
            if full.lower() in vocab:
                return full
            if right.lower() not in vocab and len(right) > 2:
                return full
            return f"{prefix} {right}"

        text = pattern.sub(_maybe_split, text)
    return text


def _fix_wide_spacing(text: str) -> str:
    """Repair spurious spaces inserted inside tracked/kerning-heavy Latin words."""
    vocab = _get_menu_vocab()

    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\b([A-Z])\s+([A-Z]{2,})\b", r"\1\2", text)

    text = _restore_merged_prepositions(text, vocab)
    text = re.sub(r"\b([A-Za-z]{2,})\s+([sS])\b", r"\1\2", text)

    def _join_upper(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        combined = left + right
        if combined.lower() in vocab:
            return combined
        if left.upper() in _SHORT_WORDS or right.upper() in _SHORT_WORDS:
            return match.group(0)
        return match.group(0)

    def _join_mixed(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        combined = left + right
        if combined.lower() in vocab:
            return combined
        if left.lower() in vocab and right.lower() in vocab:
            return match.group(0)
        if len(left) <= 4 and len(right) <= 5:
            return combined
        return match.group(0)

    def _join_single(match: re.Match[str]) -> str:
        combined = match.group(1) + match.group(2)
        return combined if combined.lower() in vocab else match.group(0)

    text = re.sub(r"\b([A-Z]{2,})\s+([A-Z]{2,})\b", _join_upper, text)
    text = re.sub(r"\b([A-Z][a-z]{2,})\s+([a-z]{2,})\b", _join_mixed, text)
    text = re.sub(r"\b([a-z]{3,})\s+([a-z]{3,})\b", _join_mixed, text)
    text = re.sub(r"\b([A-Z])\s+([a-zà-ÿ]{2,})\b", _join_mixed, text)
    return re.sub(r"\b([A-Za-zÀ-ÿ]{2,})\s+([a-zà-ÿ])\b", _join_single, text)


def _split_by_glossary(text: str) -> str:
    """Split glued all-caps compound tokens when known glossary entries match."""
    glossary_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data",
        "glossary.json",
    )
    if not os.path.exists(glossary_path):
        return text

    try:
        with open(glossary_path, encoding="utf-8") as handle:
            glossary = json.load(handle)
    except Exception:
        return text

    raw_terms: list[str] = []
    for lang_dict in glossary.values():
        if isinstance(lang_dict, dict):
            raw_terms.extend(str(k) for k in lang_dict)
    all_terms = sorted(set(raw_terms), key=len, reverse=True)
    all_terms_lower = {t.lower() for t in all_terms}
    vocab = _get_menu_vocab()

    result = text
    for term in all_terms:
        if len(term) < 3:
            continue
        idx = result.lower().find(term.lower())
        if idx < 0:
            continue
        end = idx + len(term)
        if (0 < idx <= 1) or (0 < len(result) - end <= 1) or result.lower() == term.lower():
            continue

        w_start, w_end = idx, end
        while w_start > 0 and result[w_start - 1].isalpha():
            w_start -= 1
        while w_end < len(result) and result[w_end].isalpha():
            w_end += 1
        full_word = result[w_start:w_end].lower()
        if full_word != term.lower() and (full_word in vocab or full_word in all_terms_lower):
            continue

        prefix = result[:idx] + (" " if idx > 0 and result[idx - 1] != " " else "")
        suffix = (" " if end < len(result) and result[end] != " " else "") + result[end:]
        result = prefix + result[idx:end] + suffix
    return result


def _fix_merged_words(text: str) -> str:
    """Repair OCR wide-kerning splits and glued camel/number tokens."""
    fixed = _fix_wide_spacing(text)
    fixed = re.sub(r"([a-zà-ü])([A-ZÁÉÍÓÚÑ])", r"\1 \2", fixed)
    fixed = re.sub(r"(\d)([A-Za-zÁÉÍÓÚÑ])", r"\1 \2", fixed)
    return _split_by_glossary(fixed)


def _extract_txts_scores(result: Any) -> list[tuple[list[str], list[float]]]:
    if result is None or getattr(result, "txts", None) is None:
        return [([], [])]
    n = len(result.txts)
    txts = [str(result.txts[i]) if i < n and result.txts[i] else "" for i in range(n)]
    scores = [
        float(result.scores[i]) if i < n and result.scores[i] else 0.0
        for i in range(n)
    ]
    return [(txts, scores)]
