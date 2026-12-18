"""Multilingual PP-OCRv6 ONNX engine with canonical 2560^2 BFCArena convergence.

Coordinates engine initialization, single-bucket high-resolution detection padding,
in-process ORT arena OOM self-healing with a 5-rebuild circuit breaker, width-bucketed
recognition, active Thai/Arabic fallback script arbitration, and perspective deskew.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np

from menu_translate.config import get_runtime_config
from menu_translate.ocr_arena import (
    DET_FIXED_SIZE,
    DET_NATIVE_MAX,
    OCR_REC_ULTRAWIDE_RATIO,
    OCR_REC_WIDE_RATIO,
    UPSCALE_MAX_FACTOR,
    UPSCALE_MIN_SIDE,
    WATERMARK_ANGLE_THRESHOLD,
    ArenaCircuitBreaker,
    _adaptive_watermark_threshold,
    _bucket_crops_by_width,
    _calc_box_angle,
    _content_score,
    _crop_img_list,
    _deoverlap_blocks,
    _enhance_weak_image,
    _is_ort_oom,
    _is_price_block,
    _is_weak_result,
    _needs_upscale_retry,
    _pad_det_input,
    pad_det_input,
)
from menu_translate.ocr_postprocess import (
    _arabic_digit_suspicion,
    _arabic_ratio,
    _audit_arabic_digits,
    _extract_txts_scores,
    _fix_merged_words,
    _fix_wide_spacing,
    _get_menu_vocab,
    _is_arabic,
    _is_likely_noise,
    _is_suspicious_gibberish,
    _is_thai,
    _reorder_arabic,
    _should_probe_fallback,
    _split_by_glossary,
    _thai_ratio,
    _use_fallback,
)

logger = logging.getLogger(__name__)

_CFG = get_runtime_config()
_initialized = False
_master: Any = None
_rec_engines: dict[str, Any] = {}
_arena_breaker = ArenaCircuitBreaker()

_MODELS_ROOT = os.environ.get("MODELS_ROOT", str(_CFG["models"]["models_root"]))
_MODELS_DIR = os.path.join(_MODELS_ROOT, "rapidocr_multilang")
if not os.path.isdir(_MODELS_DIR):
    _MODELS_DIR = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "models",
        "rapidocr_multilang",
    )
_V6_DIR = os.path.join(_MODELS_DIR, "v6")

REC_MODELS = {
    "v6": os.path.join(_V6_DIR, "PP-OCRv6_medium_rec.onnx"),
}
FALLBACK_REC_MODELS = {
    "thai": os.path.join(_MODELS_DIR, "th_PP-OCRv5_rec_mobile.onnx"),
    "arabic": os.path.join(_MODELS_DIR, "arabic_PP-OCRv5_rec_mobile.onnx"),
}
REC_KEYS = {
    "v6": os.path.join(_V6_DIR, "ppocr_keys_v6.txt"),
}


def _preload_cudnn9() -> None:
    """Preload cuDNN 9 into the global dynamic linker table without LD_LIBRARY_PATH edits."""
    try:
        import nvidia.cudnn

        cudnn_lib = os.path.join(nvidia.cudnn.__path__[0], "lib", "libcudnn.so.9")
        if os.path.exists(cudnn_lib):
            ctypes.CDLL(cudnn_lib, mode=ctypes.RTLD_GLOBAL)
    except Exception:
        logger.debug("cuDNN 9 preload skipped; falling back to system/CPU runtime")


def _build_rapidocr_params() -> dict[str, Any]:
    """Construct RapidOCR ONNX Runtime parameters from runtime config and env overrides."""
    arena_gib = float(
        os.environ.get(
            "OCR_DET_ARENA_GB",
            str(_CFG["vram_budget"]["ort_det_arena_gib"]),
        )
    )
    return {
        "Det.model_path": os.path.join(_V6_DIR, "PP-OCRv6_medium_det.onnx"),
        "Det.limit_side_len": DET_FIXED_SIZE,
        "Det.limit_type": "max",
        "Det.mean": [0.485, 0.456, 0.406],
        "Det.std": [0.229, 0.224, 0.225],
        "Det.thresh": 0.2,
        "Det.box_thresh": 0.45,
        "Det.max_candidates": 3000,
        "Det.unclip_ratio": 1.4,
        "Cls.model_path": os.path.join(
            _MODELS_DIR,
            "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
        ),
        "Rec.model_path": REC_MODELS["v6"],
        "Rec.rec_keys_path": REC_KEYS["v6"],
        "Rec.rec_batch_num": int(_CFG["ocr_buckets"]["rec_batch_size"]),
        "EngineConfig.onnxruntime.use_cuda": True,
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
        "EngineConfig.onnxruntime.cuda_ep_cfg.gpu_mem_limit": int(arena_gib * 1024**3),
    }


def _init_engines() -> None:
    """Initialize primary PP-OCRv6 ONNX engine and pre-warm canonical tensor shapes."""
    global _initialized, _master, _rec_engines
    if _initialized:
        return

    _preload_cudnn9()
    from rapidocr import RapidOCR

    logger.info("Initializing PP-OCRv6 ONNX engine (5 GiB kNextPowerOfTwo BFCArena)...")
    t0 = time.time()
    _master = RapidOCR(params=_build_rapidocr_params())
    _rec_engines = {}

    try:
        import onnxruntime as ort

        logger.info("ORT device=%s providers=%s", ort.get_device(), ort.get_available_providers())
    except Exception as exc:
        logger.warning("ORT provider probe failed: %s", exc)

    _warmup_multi_width()
    try:
        dummy_big = np.full((DET_FIXED_SIZE, DET_FIXED_SIZE, 3), 128, dtype=np.uint8)
        _master.text_det(dummy_big)
    except Exception as exc:
        logger.debug("Canonical 2560x2560 det warmup skipped: %s", exc)

    warmup_paths = (
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "menu.png"),
        "/app/assets/warmup_test.jpg",
    )
    _initialized = True
    for wp in warmup_paths:
        if os.path.exists(wp):
            try:
                _ = run_ocr(wp)
                break
            except Exception as exc:
                logger.debug("Sample image warmup skipped: %s", exc)

    logger.info("PP-OCRv6 OCR ready (%.1fs)", time.time() - t0)


def _warmup_multi_width() -> None:
    """Pre-compile recognition kernels across representative crop widths."""
    if _master is None:
        return
    try:
        from rapidocr.ch_ppocr_rec import TextRecInput

        batch_size = int(_master.cfg.Rec.get("rec_batch_num", 6))
        for width in (64, 160, 320, 640, 960, 1400):
            dummy = [
                np.full((48, width, 3), 128, dtype=np.uint8)
                for _ in range(min(batch_size, 2))
            ]
            try:
                _master.text_rec(TextRecInput(img=dummy, return_word_box=False))
            except Exception:
                pass
    except Exception as exc:
        logger.debug("Multi-width rec warmup skipped: %s", exc)


def _get_fallback_engine(name: str) -> Any:
    """Lazily initialize on-demand Thai or Arabic mobile recognition engine."""
    if name in _rec_engines:
        return _rec_engines[name]
    if name not in FALLBACK_REC_MODELS:
        return None
    rec_path = FALLBACK_REC_MODELS[name]
    if not os.path.exists(rec_path):
        logger.warning("Fallback model missing: %s (%s)", name, rec_path)
        return None

    from omegaconf import OmegaConf
    from rapidocr.ch_ppocr_rec import TextRecognizer

    new_cfg = OmegaConf.create(OmegaConf.to_container(_master.cfg.Rec))
    new_cfg.model_path = rec_path
    new_cfg.rec_keys_path = None
    new_cfg.rec_batch_num = int(_CFG["ocr_buckets"]["fallback_rec_batch_size"])
    engine = TextRecognizer(new_cfg)
    _rec_engines[name] = engine
    logger.info("Fallback recognizer loaded: %s", name)
    return engine


def _detect_fallback_scripts(
    v6_txts: list[str],
    v6_scores: list[float],
    crops: list[np.ndarray],
    thai_crops: list[np.ndarray] | None = None,
) -> set[str]:
    """Probe Thai/Arabic recognizers on suspicious crops and arbitrate winner-take-all."""
    scripts: set[str] = set()
    combined = " ".join(v6_txts)
    if any("\u0600" <= ch <= "\u06ff" for ch in combined):
        scripts.add("arabic")
    if any("\u0e00" <= ch <= "\u0e7f" for ch in combined):
        scripts.add("thai")
    if scripts or not _should_probe_fallback(v6_txts, v6_scores):
        return scripts

    n_sample = min(10, len(crops))
    if n_sample == 0:
        return scripts

    order = sorted(
        range(len(crops)),
        key=lambda i: (
            not _is_suspicious_gibberish(v6_txts[i] if i < len(v6_txts) else ""),
            v6_scores[i] if i < len(v6_scores) else 0.0,
        ),
    )
    sample_idx = order[:n_sample]
    from rapidocr.ch_ppocr_rec import TextRecInput

    evidence: dict[str, float] = {}
    for name in ("thai", "arabic"):
        engine = _get_fallback_engine(name)
        if engine is None:
            continue
        try:
            pool = thai_crops if (name == "thai" and thai_crops is not None) else crops
            sample_crops = [pool[i] for i in sample_idx]
            result = engine(TextRecInput(img=sample_crops, return_word_box=False))
            sample_txts, sample_scores = _extract_txts_scores(result)[0]
            ratio_fn = _thai_ratio if name == "thai" else _arabic_ratio
            evidence[name] = sum(
                ratio_fn(t) * s for t, s in zip(sample_txts, sample_scores, strict=False)
            )
        except Exception as exc:
            logger.debug("Fallback probe %s failed: %s", name, exc)

    if not evidence:
        return scripts
    winner = max(evidence, key=lambda k: evidence[k])
    if evidence[winner] >= 0.5:
        scripts.add(winner)
        logger.info("Fallback script arbitration %s -> %s", evidence, winner)
    return scripts


def _deskew_crop(
    img: np.ndarray,
    bbox: Any,
    rec_engine: Any,
) -> tuple[str, float] | None:
    """Perspective-rectify a tilted detection box and re-run recognition."""
    if bbox is None or len(bbox) < 4:
        return None
    import cv2

    src_pts = np.asarray(bbox, dtype=np.float32)
    top_edge = src_pts[1] - src_pts[0]
    angle = float(np.arctan2(top_edge[1], top_edge[0]) * 180.0 / np.pi)
    if abs(angle) < 1.5:
        return None

    max_w = max(
        1,
        int(max(np.linalg.norm(src_pts[1] - src_pts[0]), np.linalg.norm(src_pts[2] - src_pts[3]))),
    )
    max_h = max(
        1,
        int(max(np.linalg.norm(src_pts[3] - src_pts[0]), np.linalg.norm(src_pts[2] - src_pts[1]))),
    )
    dst_pts = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    deskewed = cv2.warpPerspective(
        img,
        matrix,
        (max_w, max_h),
        borderMode=cv2.BORDER_REPLICATE,
    )

    from rapidocr.ch_ppocr_rec import TextRecInput

    try:
        result = rec_engine(TextRecInput(img=[deskewed], return_word_box=False))
        txts, scores = _extract_txts_scores(result)[0]
        new_text = txts[0].strip() if txts else ""
        new_conf = float(scores[0]) if scores else 0.0
        return (new_text, new_conf) if new_text else None
    except Exception:
        return None


def _rebuild_engines() -> None:
    """Destroy and recreate ORT sessions to release fragmented BFCArena blocks."""
    global _initialized, _master, _rec_engines
    if _arena_breaker.record_rebuild_attempt():
        logger.error(
            "OCR engine rebuilt %d times; circuit breaker disabling 2560 upscale retries",
            _arena_breaker.rebuild_count,
        )
    logger.warning("ORT arena OOM detected; rebuilding OCR sessions...")
    _master = None
    _rec_engines = {}
    _initialized = False
    gc.collect()
    _arena_breaker.rebuilding = True
    try:
        _init_engines()
    finally:
        _arena_breaker.rebuilding = False


def _text_det_guarded(img: np.ndarray) -> Any:
    """Run text detection with single-shot ORT BFCArena rebuild on OOM."""
    try:
        return _master.text_det(img)
    except Exception as exc:
        if not _is_ort_oom(exc) or _arena_breaker.rebuilding:
            raise
        logger.warning("det OOM triggered arena self-healing: %s", str(exc)[:160])
        _rebuild_engines()
        return _master.text_det(img)


def _v6_read_on_upscaled_crop(crop: np.ndarray) -> str:
    """Re-read a 2x upscaled crop with v6 rec to audit inline Arabic numerals."""
    try:
        import cv2
        from rapidocr.ch_ppocr_rec import TextRecInput

        up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        result = _master.text_rec(TextRecInput(img=[up], return_word_box=False))
        txts, _ = _extract_txts_scores(result)[0]
        return txts[0] if txts else ""
    except Exception:
        return ""


def _recognize_v6_buckets(
    crops: list[np.ndarray],
) -> tuple[list[str], list[float], set[int]]:
    """Rotate vertical crops, run width-bucketed v6 recognition, and pick best orientation."""
    import cv2
    from rapidocr.ch_ppocr_rec import TextRecInput

    vertical_idx = [i for i, c in enumerate(crops) if c.shape[0] > 1.5 * c.shape[1]]
    vertical_cw = [cv2.rotate(crops[i], cv2.ROTATE_90_CLOCKWISE) for i in vertical_idx]
    for i in vertical_idx:
        crops[i] = cv2.rotate(crops[i], cv2.ROTATE_90_COUNTERCLOCKWISE)

    n_boxes = len(crops)
    v6_txts = [""] * n_boxes
    v6_scores = [0.0] * n_boxes
    buckets = _bucket_crops_by_width(crops)

    for bucket_name in ("regular", "wide", "ultrawide"):
        items = buckets.get(bucket_name, [])
        if not items:
            continue
        indices = [idx for idx, _ in items]
        imgs = [c for _, c in items]
        try:
            res = _master.text_rec(TextRecInput(img=imgs, return_word_box=False))
            txts, scores = _extract_txts_scores(res)[0]
            for j, idx in enumerate(indices):
                if j < len(txts):
                    v6_txts[idx] = txts[j] or ""
                    v6_scores[idx] = float(scores[j]) if j < len(scores) else 0.0
        except Exception as exc:
            logger.warning("v6 rec %s bucket failed: %s", bucket_name, exc)

    if vertical_idx:
        try:
            cw_res = _master.text_rec(TextRecInput(img=vertical_cw, return_word_box=False))
            cw_txts, cw_scores = _extract_txts_scores(cw_res)[0]
            for j, i in enumerate(vertical_idx):
                if j < len(cw_scores) and cw_scores[j] > v6_scores[i]:
                    v6_txts[i], v6_scores[i] = cw_txts[j], float(cw_scores[j])
        except Exception as exc:
            logger.debug("Vertical CW fallback failed: %s", exc)

    return v6_txts, v6_scores, set(vertical_idx)


def _merge_fallback_recognitions(
    v6_txts: list[str],
    v6_scores: list[float],
    crops: list[np.ndarray],
) -> tuple[list[str], list[float], list[str]]:
    """Run winning fallback script engine (if any) and merge per-block results."""
    scripts = _detect_fallback_scripts(v6_txts, v6_scores, crops)
    if not scripts:
        return v6_txts, v6_scores, []

    from rapidocr.ch_ppocr_rec import TextRecInput

    fallback_results: dict[str, tuple[list[str], list[float]]] = {}
    fallback_used: list[str] = []

    def _run_fb(name: str) -> tuple[str, tuple[list[str], list[float]]]:
        engine = _get_fallback_engine(name)
        if engine is None:
            return name, ([], [])
        try:
            res = _extract_txts_scores(engine(TextRecInput(img=crops, return_word_box=False)))
            return name, (res[0][0], res[0][1])
        except Exception:
            return name, ([], [])

    with ThreadPoolExecutor(max_workers=len(scripts)) as pool:
        futures = [pool.submit(_run_fb, s) for s in scripts]
        for fut in as_completed(futures):
            name, pair = fut.result()
            fallback_results[name] = pair
            fallback_used.append(name)

    final_txts: list[str] = []
    final_scores: list[float] = []
    for i, (v6_t, v6_s) in enumerate(zip(v6_txts, v6_scores, strict=False)):
        best_t, best_s = v6_t, v6_s
        for fb_name in scripts:
            fb_txts, fb_scores = fallback_results.get(fb_name, ([], []))
            fb_t = fb_txts[i] if i < len(fb_txts) else ""
            fb_s = fb_scores[i] if i < len(fb_scores) else 0.0
            if fb_name == "arabic" and not _is_arabic(fb_t):
                continue
            if fb_name == "thai" and not _is_thai(fb_t):
                continue
            if _use_fallback(fb_t, fb_s):
                best_t, best_s = fb_t, fb_s
        final_txts.append(best_t)
        final_scores.append(best_s)
    return final_txts, final_scores, fallback_used


def _apply_low_conf_deskew(
    img: np.ndarray,
    det_boxes: Any,
    blocks: list[dict[str, Any]],
) -> None:
    """Rectify and re-recognize up to ``deskew_max_attempts`` low-confidence Latin/CJK boxes."""
    conf_thresh = float(_CFG["thresholds"]["deskew_confidence_threshold"])
    max_attempts = int(_CFG["thresholds"]["deskew_max_attempts"])
    attempts = 0
    for block in blocks:
        if block["confidence"] >= conf_thresh:
            continue
        if _is_arabic(block["text"]) or _is_thai(block["text"]):
            continue
        if attempts >= max_attempts:
            break
        attempts += 1
        res = _deskew_crop(img, np.asarray(det_boxes[block["_di"]]), _master.text_rec)
        if res is not None and res[1] > block["confidence"]:
            block["text"], block["confidence"] = res[0], res[1]
    for block in blocks:
        block.pop("_di", None)


def _ocr_pass(
    img: np.ndarray,
    scale_x: float,
    scale_y: float,
    start: float,
    adaptive_wm: bool = False,
) -> list[dict[str, Any]]:
    """Execute one full detection + orientation + recognition + post-filter pass."""
    t_det = time.time()
    det_output = _text_det_guarded(pad_det_input(img))
    det_boxes = det_output.boxes if det_output.boxes is not None else []
    det_ms = int((time.time() - t_det) * 1000)
    if len(det_boxes) == 0:
        return []

    crops = _crop_img_list(img, det_boxes)
    t_cls = time.time()
    if _master.use_cls:
        try:
            _master.text_cls(crops)
        except Exception:
            pass
    cls_ms = int((time.time() - t_cls) * 1000)

    t_rec = time.time()
    v6_txts, v6_scores, vertical_set = _recognize_v6_buckets(crops)
    rec_ms = int((time.time() - t_rec) * 1000)
    final_txts, final_scores, fb_used = _merge_fallback_recognitions(
        v6_txts,
        v6_scores,
        crops,
    )

    wm_threshold = (
        _adaptive_watermark_threshold(det_boxes)
        if adaptive_wm
        else WATERMARK_ANGLE_THRESHOLD
    )

    blocks: list[dict[str, Any]] = []
    for i, (raw_txt, raw_conf) in enumerate(zip(final_txts, final_scores, strict=False)):
        text = _fix_merged_words(raw_txt.strip()) if raw_txt.strip() else ""
        conf = float(raw_conf)
        if not text or _is_likely_noise(text, conf):
            continue
        if _calc_box_angle(det_boxes[i]) >= wm_threshold:
            continue
        if _is_arabic(text):
            v6_line = v6_txts[i] if i < len(v6_txts) else ""
            if _arabic_digit_suspicion(text, v6_line) and i < len(crops):
                v6_line = _v6_read_on_upscaled_crop(crops[i]) or v6_line
            text = _reorder_arabic(_audit_arabic_digits(text, v6_line))

        box = np.asarray(det_boxes[i], dtype=np.float64).copy()
        box[:, 0] *= scale_x
        box[:, 1] *= scale_y
        blocks.append(
            {
                "text": text,
                "bbox": [[float(p[0]), float(p[1])] for p in box],
                "confidence": conf,
                "_di": i,
                "vertical": i in vertical_set,
            }
        )

    if blocks:
        blocks = _deoverlap_blocks(blocks)
        _apply_low_conf_deskew(img, det_boxes, blocks)

    total_ms = int((time.time() - start) * 1000)
    fb_tag = f" +{','.join(fb_used)}" if fb_used else ""
    logger.info(
        "OCR: %dms det=%dms cls=%dms rec=%dms -> %d blocks%s",
        total_ms,
        det_ms,
        cls_ms,
        rec_ms,
        len(blocks),
        fb_tag,
    )
    return blocks


def run_ocr(image_path: str) -> list[dict[str, Any]]:
    """Run PP-OCRv6 with 2560^2 arena padding, OOM fallback, and adaptive retries."""
    import cv2

    if not _initialized:
        _init_engines()
    if _master is None:
        return []

    img = cv2.imread(image_path)
    if img is None:
        return []

    try:
        blocks = _ocr_pass(img, scale_x=1.0, scale_y=1.0, start=time.time())
    except Exception as exc:
        logger.error("Primary OCR pass failed (%s); falling back to <=2048 resize", str(exc)[:180])
        try:
            h, w = img.shape[:2]
            factor = min(1.0, float(DET_NATIVE_MAX) / max(h, w))
            resized = (
                cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
                if factor < 1.0
                else img
            )
            blocks = _ocr_pass(resized, 1.0 / factor, 1.0 / factor, start=time.time())
        except Exception as exc2:
            logger.error("<=2048 OCR fallback failed (%s); returning empty blocks", str(exc2)[:180])
            blocks = []

    long_side = max(img.shape[0], img.shape[1])
    if (
        UPSCALE_MIN_SIDE <= long_side < DET_FIXED_SIZE
        and not _arena_breaker.upscale_retry_disabled
        and _needs_upscale_retry(blocks, long_side)
    ):
        factor = min(float(DET_FIXED_SIZE) / long_side, UPSCALE_MAX_FACTOR)
        if factor > 1.15:
            img_up = cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            try:
                cand = _ocr_pass(
                    img_up,
                    1.0 / factor,
                    1.0 / factor,
                    start=time.time(),
                    adaptive_wm=True,
                )
                if _content_score(cand) > _content_score(blocks) * 1.2:
                    blocks = cand
            except Exception as exc:
                logger.warning("Upscale OCR retry skipped (%s)", str(exc)[:160])

    if _is_weak_result(blocks):
        img_enh, sx, sy = _enhance_weak_image(img)
        try:
            cand = _ocr_pass(img_enh, sx, sy, start=time.time(), adaptive_wm=True)
            if _content_score(cand) > _content_score(blocks):
                blocks = cand
        except Exception as exc:
            logger.warning("Enhanced weak-image OCR retry skipped (%s)", str(exc)[:160])

    return blocks


__all__ = [
    "DET_FIXED_SIZE",
    "DET_NATIVE_MAX",
    "OCR_REC_ULTRAWIDE_RATIO",
    "OCR_REC_WIDE_RATIO",
    "WATERMARK_ANGLE_THRESHOLD",
    "_bucket_crops_by_width",
    "_deoverlap_blocks",
    "_fix_wide_spacing",
    "_get_fallback_engine",
    "_get_menu_vocab",
    "_init_engines",
    "_is_ort_oom",
    "_is_price_block",
    "_ocr_pass",
    "_pad_det_input",
    "_rebuild_engines",
    "_split_by_glossary",
    "_text_det_guarded",
    "pad_det_input",
    "run_ocr",
]
