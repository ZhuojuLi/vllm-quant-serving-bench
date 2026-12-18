"""Centralized runtime budget, bucket dimension, and threshold configuration."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "vram_budget": {
        "total_vram_gib": 20.0,
        "vllm_gpu_memory_utilization": 0.45,
        "vllm_max_num_seqs": 64,
        "vllm_max_model_len": 1024,
        "vllm_enable_v1_multiprocessing": False,
        "ort_det_arena_gib": 5.0,
        "ort_arena_extend_strategy": "kNextPowerOfTwo",
        "ocr_max_rebuilds_before_circuit_break": 5,
    },
    "ocr_buckets": {
        "det_native_max_side": 2048,
        "det_canonical_padded_size": 2560,
        "rec_batch_size": 16,
        "fallback_rec_batch_size": 6,
        "rec_wide_aspect_ratio": 32.0,
        "rec_ultrawide_aspect_ratio": 48.0,
        "upscale_min_side": 640,
        "upscale_max_factor": 2.5,
        "upscale_median_box_height_px": 24.0,
    },
    "thresholds": {
        "watermark_angle_deg": 5.0,
        "fallback_min_confidence": 0.50,
        "deskew_confidence_threshold": 0.75,
        "deskew_max_attempts": 40,
        "translate_chunk_size": 64,
        "merge_paragraphs": False,
        "merge_gap_ratio": 1.0,
        "merge_x_overlap": 0.25,
        "price_safety_margin_ratio": 0.02,
    },
    "render": {
        "inpaint_method": "bgfill",
        "inpaint_device": "cuda",
        "inpaint_max_size": 1600,
        "inpaint_bg_std_threshold": 18.0,
        "inpaint_context_pad": 24,
        "telea_radius": 3.0,
        "mask_dilation_px": 5,
        "font_quantize_step": 2,
        "font_cluster_rel_tol": 0.16,
        "stroke_bg_std_threshold": 24.0,
        "jpeg_quality": 85,
    },
    "models": {
        "models_root": "/models",
        "translator_backend": "mt",
        "translator_model_dir": "/models/target-mt-7b-autoround",
        "base_mt_model_name": "target-mt-7b",
        "vl_ocr_model_dir": "/models/PaddleOCR-VL-1.6",
    },
    "quantization_benchmark": {
        "reference_model": "Qwen2.5-7B-Instruct",
        "hardware": "NVIDIA A100-SXM4-80GB",
        "hbm_bandwidth_gbs": 2039.0,
        "param_count": 7_600_000_000,
        "configs": [
            "BF16",
            "GPTQ-INT8",
            "GPTQ-INT4",
            "AWQ-INT4",
            "AWQ-Marlin",
            "AutoRound-INT4",
        ],
        "prompt_lengths": [128, 1024, 4096],
        "concurrencies": [1, 8, 32],
        "output_len": 256,
        "ppl_crosscheck_max_rel_diff": 0.0003,
    },
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CACHED_CONFIG: dict[str, dict[str, Any]] | None = None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge user YAML overrides into the default configuration dict."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def resolve_default_config_path() -> Path | None:
    """Resolve optional YAML config file path from env or repo root."""
    env_path = os.environ.get("MENU_SERVING_CONFIG", "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate
    for name in ("config.yaml", "config.example.yaml"):
        candidate = _REPO_ROOT / name
        if candidate.is_file():
            return candidate
    return None


def load_runtime_config(config_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load runtime and benchmark settings, merging YAML overrides over defaults."""
    path = Path(config_path) if config_path is not None else resolve_default_config_path()
    if path is None or not path.is_file():
        return copy.deepcopy(DEFAULT_CONFIG)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return copy.deepcopy(DEFAULT_CONFIG)
    return _deep_merge(DEFAULT_CONFIG, raw)


def get_runtime_config() -> dict[str, dict[str, Any]]:
    """Return cached runtime configuration."""
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None:
        _CACHED_CONFIG = load_runtime_config()
    return _CACHED_CONFIG
