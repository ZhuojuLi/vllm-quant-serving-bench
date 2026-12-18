"""Text-stroke mask extraction and background inpainting (LaMa / adaptive Telea / median bgfill)."""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)

_CFG = get_runtime_config()
_RENDER_CFG = _CFG["render"]
_MODELS_ROOT = os.environ.get("MODELS_ROOT", str(_CFG["models"]["models_root"]))

_lama_model: tuple[Any, Any, str] | None = None
_lama_load_failed = False

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LAMA_PATH = os.environ.get("LAMA_MODEL_PATH", "")
if not DEFAULT_LAMA_PATH:
    _candidates = [
        os.path.join(_PROJECT_ROOT, "models", "lama", "big-lama.pth"),
        os.path.join(_MODELS_ROOT, "lama", "big-lama.pth"),
    ]
    DEFAULT_LAMA_PATH = next((c for c in _candidates if os.path.exists(c)), _candidates[0])

INPAINT_METHOD = os.environ.get(
    "INPAINT_METHOD",
    str(_RENDER_CFG["inpaint_method"]),
).lower()
INPAINT_DEVICE = os.environ.get("INPAINT_DEVICE", str(_RENDER_CFG["inpaint_device"]))
INPAINT_MAX_SIZE = int(os.environ.get("INPAINT_MAX_SIZE", str(_RENDER_CFG["inpaint_max_size"])))
INPAINT_BG_STD_THRESHOLD = float(
    os.environ.get("INPAINT_BG_STD_THRESHOLD", str(_RENDER_CFG["inpaint_bg_std_threshold"]))
)
INPAINT_CONTEXT_PAD = int(
    os.environ.get("INPAINT_CONTEXT_PAD", str(_RENDER_CFG["inpaint_context_pad"]))
)
TELEA_RADIUS = float(os.environ.get("TELEA_RADIUS", str(_RENDER_CFG["telea_radius"])))


def build_text_mask(img_bgr: np.ndarray, boxes: list[Any]) -> np.ndarray:
    """Build tight Otsu ink-stroke mask (uint8 0/255) inside each text box."""
    import cv2

    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    for x1_f, y1_f, x2_f, y2_f in boxes:
        x1 = max(0, min(w - 1, int(x1_f)))
        x2 = max(0, min(w, int(x2_f)))
        y1 = max(0, min(h - 1, int(y1_f)))
        y2 = max(0, min(h, int(y2_f)))
        if x2 <= x1 or y2 <= y1:
            continue

        roi = gray[y1:y2, x1:x2]
        try:
            _, binimg = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except cv2.error:
            mask[y1:y2, x1:x2] = 255
            continue

        white = int((binimg == 255).sum())
        black = int(binimg.size - white)
        text_val = 255 if white <= black else 0
        roi_mask = np.where(binimg == text_val, 255, 0).astype(np.uint8)

        min_ratio = min(white, black) / float(binimg.size)
        min_evidence = max(4, int(roi_mask.size * 0.0005))
        if min_ratio < 0.02 and cv2.countNonZero(roi_mask) < min_evidence:
            continue
        mask[y1:y2, x1:x2] = roi_mask

    return mask


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """Dilate stroke mask by *px* pixels to cover anti-aliased halos."""
    if not px or px <= 0:
        return mask
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))
    return cv2.dilate(mask, kernel)


def _bgfill_inpaint(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    boxes: list[Any] | None,
    pad: int = 7,
) -> np.ndarray:
    """In-place per-box median background fill to avoid extra full-frame allocations."""
    out = img_bgr
    h_img, w_img = img_bgr.shape[:2]
    if not boxes:
        return out

    for x1_f, y1_f, x2_f, y2_f in boxes:
        x1b = max(0, int(x1_f) - pad)
        y1b = max(0, int(y1_f) - pad)
        x2b = min(w_img, int(x2_f) + pad)
        y2b = min(h_img, int(y2_f) + pad)
        if x2b <= x1b or y2b <= y1b:
            continue

        m = mask[y1b:y2b, x1b:x2b] > 0
        if not m.any():
            continue

        reg = out[y1b:y2b, x1b:x2b]
        bg = reg[~m]
        if bg.shape[0] < 3:
            continue
        reg[m] = np.median(bg, axis=0)
    return out


def _box_to_rect(box: Any, width: int, height: int) -> tuple[int, int, int, int]:
    arr = np.asarray(box, dtype=np.float32)
    if arr.size == 4:
        x1, y1, x2, y2 = arr.reshape(-1).tolist()
    else:
        pts = arr.reshape(-1, 2)
        x1, y1 = pts.min(axis=0).tolist()
        x2, y2 = pts.max(axis=0).tolist()
    return (
        max(0, min(width, int(np.floor(x1)))),
        max(0, min(height, int(np.floor(y1)))),
        max(0, min(width, int(np.ceil(x2)))),
        max(0, min(height, int(np.ceil(y2)))),
    )


def _adaptive_inpaint(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    boxes: list[Any] | None,
) -> np.ndarray:
    """Median fill on flat regions and Telea repair on textured backgrounds."""
    import cv2

    out = img_bgr
    height, width = img_bgr.shape[:2]
    pending = mask.astype(bool).copy()
    updates: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []

    for box in boxes or []:
        x1, y1, x2, y2 = _box_to_rect(box, width, height)
        if x2 <= x1 or y2 <= y1:
            continue
        pending_view = pending[y1:y2, x1:x2]
        processed = pending_view.copy()
        if not processed.any():
            continue

        pad = max(1, INPAINT_CONTEXT_PAD)
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(width, x2 + pad), min(height, y2 + pad)
        roi = img_bgr[ry1:ry2, rx1:rx2]
        roi_mask = mask[ry1:ry2, rx1:rx2]
        background = roi[roi_mask == 0]
        if background.size == 0:
            background = img_bgr[mask == 0]

        if background.size:
            lum = cv2.cvtColor(background.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY).reshape(-1)
            bg_std = float(lum.std())
        else:
            bg_std = float("inf")

        if bg_std <= INPAINT_BG_STD_THRESHOLD and background.size:
            fill = np.median(background, axis=0).astype(np.uint8)
            updates.append((x1, y1, x2, y2, processed, fill))
        else:
            repaired = cv2.inpaint(roi, roi_mask.astype(np.uint8), TELEA_RADIUS, cv2.INPAINT_TELEA)
            core = repaired[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1]
            updates.append((x1, y1, x2, y2, processed, core[processed].copy()))
        pending_view[processed] = False

    if pending.any():
        repaired = cv2.inpaint(
            img_bgr,
            pending.astype(np.uint8) * 255,
            TELEA_RADIUS,
            cv2.INPAINT_TELEA,
        )
        out[pending] = repaired[pending]

    for x1, y1, x2, y2, selected, replacement in updates:
        out[y1:y2, x1:x2][selected] = replacement
    return out


def _load_lama() -> tuple[Any, Any, str] | None:
    """Lazily load Big-LaMa FFCResNet checkpoint once."""
    global _lama_model, _lama_load_failed
    if _lama_model is not None or _lama_load_failed:
        return _lama_model

    ckpt_path = DEFAULT_LAMA_PATH
    if not os.path.exists(ckpt_path):
        for ext in (".pth", ".ckpt", ".pt"):
            alt = ckpt_path.replace(".pth", ext).replace(".ckpt", ext).replace(".pt", ext)
            if os.path.exists(alt):
                ckpt_path = alt
                break
        else:
            logger.warning("LaMa checkpoint not found: %s", DEFAULT_LAMA_PATH)
            _lama_load_failed = True
            return None

    try:
        import torch

        from menu_translate.lama_ffc import make_big_lama

        device = INPAINT_DEVICE
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        model = make_big_lama()
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state = {}
            for k, v in checkpoint["state_dict"].items():
                clean_k = k[6:] if k.startswith("model.") else k
                clean_k = clean_k[10:] if clean_k.startswith("generator.") else clean_k
                state[clean_k] = v
        elif "model" in checkpoint:
            state = checkpoint["model"]
        else:
            state = checkpoint
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        _lama_model = (model, torch, device)
    except Exception as exc:
        logger.warning("LaMa load failed (%s); falling back to bgfill", exc)
        _lama_load_failed = True
        _lama_model = None
    return _lama_model


def _pad_to_mod(tensor: Any, mod: int = 8) -> tuple[Any, int, int]:
    import torch

    _, _, h, w = tensor.shape
    ph = (mod - h % mod) % mod
    pw = (mod - w % mod) % mod
    if ph or pw:
        tensor = torch.nn.functional.pad(tensor, (0, pw, 0, ph), mode="reflect")
    return tensor, int(h), int(w)


def _lama_inpaint(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    loaded = _load_lama()
    if loaded is None:
        return None
    import cv2

    model, torch, device = loaded
    h_img, w_img = img_bgr.shape[:2]
    long_side = max(h_img, w_img)
    scale = INPAINT_MAX_SIZE / float(long_side) if (INPAINT_MAX_SIZE and long_side > INPAINT_MAX_SIZE) else 1.0

    if scale != 1.0:
        small = cv2.resize(
            img_bgr,
            (int(round(w_img * scale)), int(round(h_img * scale))),
            interpolation=cv2.INTER_AREA,
        )
        small_mask = cv2.resize(
            mask,
            (small.shape[1], small.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        small, small_mask = img_bgr, mask

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    m = (small_mask > 0).astype(np.float32)
    with torch.no_grad():
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)
        inp, h0, w0 = _pad_to_mod(torch.cat([img_t, mask_t], dim=1), 8)
        out = model(inp)[:, :, :h0, :w0]
        out_np = out[0].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()

    out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
    if scale != 1.0:
        out_bgr = cv2.resize(out_bgr, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
    return out_bgr


def inpaint(
    img_bgr: np.ndarray,
    mask: np.ndarray | None,
    boxes: list[Any] | None = None,
    method: str | None = None,
) -> np.ndarray:
    """Inpaint masked text strokes while leaving unmasked pixels untouched."""
    if mask is None or int((mask > 0).sum()) == 0:
        return img_bgr.copy()

    chosen = (method or INPAINT_METHOD).lower()
    if chosen == "none":
        return img_bgr.copy()
    if chosen == "adaptive":
        return _adaptive_inpaint(img_bgr, mask, boxes)
    if chosen == "lama":
        result = _lama_inpaint(img_bgr, mask)
        if result is not None:
            return np.where((mask > 0)[:, :, None], result, img_bgr)
    return _bgfill_inpaint(img_bgr, mask, boxes)


def warmup_lama() -> None:
    if INPAINT_METHOD == "lama":
        _load_lama()
