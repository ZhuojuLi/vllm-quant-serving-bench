"""Offline CPU unit tests for canonical 2560x2560 arena bucketing, self-healing, and prices."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import menu_translate.ocr_paddle as ocr_paddle
from menu_translate.config import DEFAULT_CONFIG, load_runtime_config
from menu_translate.ocr_arena import (
    DET_FIXED_SIZE,
    DET_NATIVE_MAX,
    ArenaCircuitBreaker,
    bucket_crops_by_width,
    deoverlap_blocks,
    is_ort_oom,
    pad_det_input,
)
from menu_translate.price_preserve import (
    attach_price_regions,
    compose_translated_line,
    is_price_only,
    split_menu_line,
)
from menu_translate.render import _clear_preserved_price_mask

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_canonical_2560_padding_passthrough_and_single_bucket_convergence() -> None:
    rng = np.random.default_rng(42)

    # <= 2048 images pass through natively without allocation copy
    small = rng.integers(0, 256, size=(1200, 1600, 3), dtype=np.uint8)
    edge = rng.integers(0, 256, size=(2048, 1536, 3), dtype=np.uint8)
    assert pad_det_input(small) is small
    assert pad_det_input(edge) is edge
    assert DET_NATIVE_MAX == 2048
    assert DET_FIXED_SIZE == 2560

    # Diverse shapes in (2048, 2560] all converge to the single canonical 2560x2560 bucket
    for h, w in ((2049, 1400), (1500, 2200), (2400, 2100), (2560, 1920)):
        src = rng.integers(1, 256, size=(h, w, 3), dtype=np.uint8)
        padded = pad_det_input(src)
        assert padded.shape == (2560, 2560, 3)
        # Zero top-left offset invariance: source pixels stay at [0:h, 0:w] byte-for-byte
        assert np.array_equal(padded[:h, :w], src)
        # Right and bottom padding margins are strictly zero
        if h < 2560:
            assert int(padded[h:, :].sum()) == 0
        if w < 2560:
            assert int(padded[:, w:].sum()) == 0

    # Ultra-large (>2560) inputs pad cleanly to square L x L with zero top-left offset
    huge = rng.integers(1, 256, size=(2800, 2100, 3), dtype=np.uint8)
    padded_huge = pad_det_input(huge)
    assert padded_huge.shape == (2800, 2800, 3)
    assert np.array_equal(padded_huge[:2800, :2100], huge)
    assert int(padded_huge[:, 2100:].sum()) == 0


def test_ort_oom_detection_circuit_breaker_and_guarded_self_healing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert is_ort_oom(RuntimeError("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Available memory of 0 is smaller than requested bytes"))
    assert is_ort_oom(RuntimeError("CUDA out of memory"))
    assert not is_ort_oom(ValueError("invalid polygon dimensions"))

    breaker = ArenaCircuitBreaker(max_rebuilds=5)
    for _ in range(4):
        assert not breaker.record_rebuild_attempt()
        assert not breaker.upscale_retry_disabled
    assert breaker.record_rebuild_attempt()
    assert breaker.upscale_retry_disabled

    # Verify _text_det_guarded rebuilds once on ORT arena OOM and returns recovered boxes
    calls = {"det": 0, "rebuilds": 0}

    class _MockMaster:
        def text_det(self, img: np.ndarray) -> SimpleNamespace:
            calls["det"] += 1
            if calls["det"] == 1:
                raise RuntimeError("RUNTIME_EXCEPTION: Available memory of 0")
            return SimpleNamespace(boxes=[[[0, 0], [10, 0], [10, 10], [0, 10]]], shape=img.shape)

    def _fake_rebuild() -> None:
        calls["rebuilds"] += 1

    monkeypatch.setattr(ocr_paddle, "_master", _MockMaster())
    monkeypatch.setattr(ocr_paddle, "_rebuild_engines", _fake_rebuild)
    monkeypatch.setattr(ocr_paddle, "_arena_breaker", ArenaCircuitBreaker())

    out = ocr_paddle._text_det_guarded(np.zeros((64, 64, 3), dtype=np.uint8))
    assert calls == {"det": 2, "rebuilds": 1}
    assert len(out.boxes) == 1


def test_crop_width_bucketing_and_block_deoverlap() -> None:
    crops = [
        np.zeros((48, 400, 3), dtype=np.uint8),   # ratio ~8.3 -> regular
        np.zeros((48, 1800, 3), dtype=np.uint8),  # ratio 37.5 -> wide
        np.zeros((48, 2600, 3), dtype=np.uint8),  # ratio ~54.2 -> ultrawide
    ]
    buckets = bucket_crops_by_width(crops, wide_ratio=32.0, ultrawide_ratio=48.0)
    assert [idx for idx, _ in buckets["regular"]] == [0]
    assert [idx for idx, _ in buckets["wide"]] == [1]
    assert [idx for idx, _ in buckets["ultrawide"]] == [2]

    blocks: list[dict[str, Any]] = [
        {"text": "Grilled Sea Bass", "bbox": [[10, 20], [220, 20], [220, 50], [10, 50]]},
        {"text": "$24.00", "bbox": [[190, 22], [260, 22], [260, 48], [190, 48]]},
    ]
    deoverlapped = deoverlap_blocks(blocks)
    # Text box right edge trimmed to price box left edge (190.0), price box untouched
    assert deoverlapped[0]["bbox"][1][0] == 190.0
    assert deoverlapped[1]["bbox"][0][0] == 190.0


def test_price_preservation_multilingual_and_erase_mask_protection() -> None:
    # Thai dot-dash price and currency codes detach cleanly
    thai = split_menu_line("Pad Kra Pao 120.-")
    assert thai["main_text"] == "Pad Kra Pao"
    assert thai["preserve_suffix"] == "120.-"

    # Dish names with numbers remain intact
    for dish in ("FRENCH 75", "serves 2", "Caesar 16", "4 Queijos"):
        res = split_menu_line(dish)
        assert res["main_text"] == dish
        assert res["preserve_suffix"] == ""
        assert not is_price_only(dish)

    # Arabic RTL line places preserved price region on the left edge of the box
    rtl_block: dict[str, Any] = {
        "text": "شاورما دجاج 25 SAR",
        "bbox": [[0, 0], [240, 0], [240, 40], [0, 40]],
        "vertical": False,
    }
    attach_price_regions(rtl_block)
    assert rtl_block["preserve_bboxes"][0][0][0] == 0.0
    assert rtl_block["render_bbox"][0][0] > 0.0
    assert compose_translated_line(rtl_block, "鸡肉沙威玛") == "鸡肉沙威玛 25 SAR"

    # Dilated erase mask clears every pixel inside preserve_bboxes
    mask = np.full((60, 320), 255, dtype=np.uint8)
    ltr_block: dict[str, Any] = {
        "text": "Tiramisu ... €8.50",
        "bbox": [[10, 10], [310, 10], [310, 40], [10, 40]],
    }
    attach_price_regions(ltr_block)
    _clear_preserved_price_mask(mask, [ltr_block])
    px1 = int(np.floor(min(p[0] for p in ltr_block["preserve_bboxes"][0])))
    assert int(mask[10:40, px1:310].sum()) == 0
    assert int(mask[10:40, 10 : px1 - 1].sum()) > 0


def test_config_example_yaml_matches_runtime_defaults(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "config.example.yaml"
    assert cfg_path.is_file()
    loaded = load_runtime_config(cfg_path)
    assert loaded == DEFAULT_CONFIG
    assert loaded["models"]["base_mt_model_name"] == "target-mt-7b"
    assert loaded["quantization_benchmark"]["reference_model"] == "Qwen2.5-7B-Instruct"

    # Override merging preserves unspecified defaults
    custom = tmp_path / "custom.yaml"
    custom.write_text("vram_budget:\n  ort_det_arena_gib: 3.0\n", encoding="utf-8")
    merged = load_runtime_config(custom)
    assert merged["vram_budget"]["ort_det_arena_gib"] == 3.0
    assert merged["ocr_buckets"]["det_canonical_padded_size"] == 2560


def test_multilingual_ocr_postprocess_and_layout_sorting(tmp_path: Path) -> None:
    from menu_translate.ocr_hybrid import detect_thai_signature, parse_spotting
    from menu_translate.ocr_postprocess import (
        _audit_arabic_digits,
        _fix_wide_spacing,
        _reorder_arabic,
    )
    from menu_translate.task_store import TaskStore
    from menu_translate.utils import should_skip_translation, sort_blocks_reading_order

    # Wide-kerning Latin OCR spacing repair without clobbering prepositions
    assert _fix_wide_spacing("L OBST ER") == "LOBSTER"
    assert _fix_wide_spacing("Olive s") == "Olives"

    # Arabic digit cross-audit and LTR->RTL logical word/character restoration
    audited = _audit_arabic_digits("٢٠ سعرة", "20")
    assert "20" in audited
    assert _reorder_arabic("ينانبل لوف") == "فول لبناني"

    # Two-column menu reading order: left column top->bottom, then right column top->bottom
    blocks = [
        {"text": "R1", "bbox": [[400, 10], [500, 10], [500, 30], [400, 30]]},
        {"text": "L2", "bbox": [[20, 80], [120, 80], [120, 100], [20, 100]]},
        {"text": "L1", "bbox": [[20, 10], [120, 10], [120, 30], [20, 30]]},
        {"text": "R2", "bbox": [[400, 80], [500, 80], [500, 100], [400, 100]]},
    ]
    ordered = [b["text"] for b in sort_blocks_reading_order(blocks)]
    assert ordered == ["L1", "L2", "R1", "R2"]
    assert should_skip_translation("25.00 €")
    assert not should_skip_translation("4 Queijos")

    # Hybrid VL spotting parser deduplicates repeated lines and flags Thai gibberish
    spotting_raw = (
        "Caesar Salad<|LOC_100|><|LOC_200|><|LOC_500|><|LOC_250|>\n"
        "Caesar Salad<|LOC_100|><|LOC_200|><|LOC_500|><|LOC_250|>\n"
    )
    parsed = parse_spotting(spotting_raw, img_w=1000, img_h=1000)
    assert len(parsed) == 1
    assert detect_thai_signature(["counau", "oundrlo", "IIGVSLM"])

    # Atomic file-backed TaskStore persistence
    store = TaskStore(str(tmp_path / "tasks"))
    store.save("menu_01", {"status": "processing", "progress": 10})
    store.update_field("menu_01", status="completed", progress=100)
    saved = store.get("menu_01")
    assert saved is not None and saved["status"] == "completed" and saved["progress"] == 100


def test_clean_autoround_export_removes_duplicate_extra_shard(tmp_path: Path) -> None:
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "clean_autoround_export",
        REPO_ROOT / "scripts" / "clean_autoround_export.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    index_path = tmp_path / "model.safetensors.index.json"
    extra_path = tmp_path / "model_extra_tensors.safetensors"
    extra_path.write_bytes(b"0" * 1024)
    index_path.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 2048},
                "weight_map": {
                    "model.layers.0.qweight": "model-00001-of-00001.safetensors",
                    "model.language_model.layers.0.weight": "model_extra_tensors.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    dry = mod.clean_autoround_dir(tmp_path, apply=False)
    assert dry["extra_tensors"] == 1 and not dry["removed"] and extra_path.exists()

    applied = mod.clean_autoround_dir(tmp_path, apply=True)
    assert applied["removed"] and not extra_path.exists()
    updated = json.loads(index_path.read_text(encoding="utf-8"))
    assert list(updated["weight_map"].keys()) == ["model.layers.0.qweight"]

