"""Language-specific culinary glossary loader with longest-substring and fuzzy matching."""

from __future__ import annotations

import functools
import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_OCR_FIXES = (
    (r"\bEMEL\b", "MEL"),
    (r"\bFOMNA\b", "FORNO"),
    (r"\bALIVE\b", "OLIVE"),
    (r"\bSAY\s+SAUCE\b", "SOY SAUCE"),
    (r"\bCOMCONEY\b", "COM CARNE"),
    (r"\bORTUQU[EÊ]S\b", "PORTUGUÊS"),
)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_LANG_FILES = {
    "ar": "glossary_ar.json",
    "th": "glossary_th.json",
    "ja": "glossary_ja.json",
    "de": "glossary_de.json",
    "fr": "glossary_fr.json",
    "es": "glossary_es.json",
    "pt": "glossary_pt.json",
    "it": "glossary_it.json",
    "en": "glossary_en.json",
}

_glossary_cache: dict[str, dict[str, str]] = {}
_latin_merged: dict[str, str] | None = None


def _normalize_ocr(text: str) -> str:
    for pattern, repl in _OCR_FIXES:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text


def _detect_lang(text: str) -> str:
    if re.search(r"[؀-ۿ]", text):
        return "ar"
    if re.search(r"[฀-๿]", text):
        return "th"
    if re.search(r"[぀-ゟ゠-ヿ]", text):
        return "ja"
    if re.search(r"[가-힯]", text):
        return "ko"
    if re.search(r"[äöüßÄÖÜ]", text):
        return "de"
    if re.search(r"[éèêëàâîïôùûçœ]", text):
        return "fr"
    if re.search(r"[ñáéíóúü]", text):
        return "es"
    if re.search(r"[ãõÃÕâêô]", text):
        return "pt"
    if re.search(r"[ìÌùÙ]", text):
        return "it"
    return "en"


def _load_glossary(lang: str) -> dict[str, str]:
    if lang in _glossary_cache:
        return _glossary_cache[lang]

    filename = _LANG_FILES.get(lang, "glossary_en.json")
    filepath = _DATA_DIR / filename
    glossary: dict[str, str] = {}
    if filepath.exists():
        try:
            with open(filepath, encoding="utf-8") as handle:
                glossary = json.load(handle)
        except Exception as exc:
            logger.warning("Failed to load glossary %s: %s", filepath, exc)

    ordered = dict(sorted(glossary.items(), key=lambda item: -len(item[0])))
    _glossary_cache[lang] = ordered
    return ordered


def _get_latin_merged() -> dict[str, str]:
    global _latin_merged
    if _latin_merged is not None:
        return _latin_merged
    merged: dict[str, str] = {}
    for lang in ("en", "de", "fr", "es", "it", "pt"):
        merged.update(_load_glossary(lang))
    _latin_merged = dict(sorted(merged.items(), key=lambda item: -len(item[0])))
    return _latin_merged


def _match_terms(text: str, glossary: dict[str, str]) -> list[tuple[str, str]]:
    if not glossary or not text.strip():
        return []

    text_clean = re.sub(r"[\s\-_\.\,]+", " ", _normalize_ocr(text).strip().lower())
    text_len = len(text_clean)
    matches: list[tuple[str, str]] = []
    seen_terms: set[str] = set()

    for term, translation in glossary.items():
        if not term or not translation or term == translation:
            continue
        term_lower = term.lower()
        term_len = len(term_lower)
        if term_lower in seen_terms:
            continue

        if term_lower in text_clean:
            covered = any(
                len(existing) > term_len and term_lower in existing.lower()
                for existing, _ in matches
            )
            if not covered:
                matches.append((term, translation))
                seen_terms.add(term_lower)
            continue

        if term_len < 3 or text_len < 5:
            continue
        try:
            from rapidfuzz import fuzz

            partial = fuzz.partial_ratio(term_lower, text_clean)
            token_set = fuzz.token_set_ratio(term_lower, text_clean)
            score = max(partial, token_set)
        except ImportError:
            continue

        if text_len <= 6:
            threshold = 92
        elif term_len * 3 < text_len:
            threshold = 93
        elif term_len * 2 < text_len:
            threshold = 90
        else:
            threshold = 85

        if score >= threshold and not (text_len > 20 and token_set < 60):
            covered = any(
                len(existing) > term_len and term_lower in existing.lower()
                for existing, _ in matches
            )
            if not covered:
                matches.append((term, translation))
                seen_terms.add(term_lower)
    return matches


@functools.lru_cache(maxsize=2048)
def get_rag_hint(text: str, top_k: int = 5) -> str:
    """Return ``term1=zh1; term2=zh2`` glossary hints for *text*."""
    if not text or not text.strip():
        return ""
    lang = _detect_lang(text)
    glossary = (
        _get_latin_merged()
        if lang in ("en", "de", "fr", "es", "it", "pt")
        else _load_glossary(lang)
    )
    if not glossary:
        return ""
    matches = _match_terms(text, glossary)
    return "; ".join(f"{term}={trans}" for term, trans in matches[:top_k])


def search(
    query: str,
    top_k: int = 5,
    min_score: float = 0.0,
    lang: str | None = None,
) -> list[dict[str, Any]]:
    """Return structured substring/fuzzy glossary matches for *query*."""
    _ = min_score
    if not query or not query.strip():
        return []
    detected = lang or _detect_lang(query)
    glossary = (
        _get_latin_merged()
        if detected in ("en", "de", "fr", "es", "it", "pt")
        else _load_glossary(detected)
    )
    if not glossary:
        return []
    return [
        {
            "original": term,
            "zh_name": trans,
            "language": detected,
            "category": "",
            "score": 1.0,
            "match_type": "substring",
        }
        for term, trans in _match_terms(query, glossary)[:top_k]
    ]


def lookup_exact(text: str) -> str | None:
    """Case-insensitive exact lookup across language glossaries."""
    if not text or not text.strip():
        return None
    key_lower = re.sub(r"^[\•\-\*\–\—\·\►\▸]\s*", "", text.strip()).lower()
    lang = _detect_lang(text)
    for check_lang in [lang, *(code for code in _LANG_FILES if code != lang)]:
        glossary = _load_glossary(check_lang)
        for term, trans in glossary.items():
            if term.strip().lower() == key_lower and term != trans:
                return trans
    return None


def init_kb() -> None:
    """Preload all present language glossary files into memory."""
    for lang, filename in _LANG_FILES.items():
        if (_DATA_DIR / filename).exists():
            _load_glossary(lang)
