#!/usr/bin/env python3
"""Merge a LoRA adapter into target-mt-7b and export an AWQ INT4 checkpoint.

Usage:
  python scripts/merge_and_quantize.py <lora_path> [output_name]

Output:
  models/translation/<output_name>/  -- AWQ-quantized model ready for vLLM
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "translation"
BASE_MODEL = os.environ.get("BASE_MT_MODEL", str(MODELS_DIR / "target-mt-7b"))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def merge_lora(lora_path: str, output_dir: str, base_model: str = BASE_MODEL) -> str:
    """Merge a LoRA adapter into *base_model* and save weights + base tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading base checkpoint: %s", base_model)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        local_files_only=True,
    )

    logger.info("Loading LoRA adapter: %s", lora_path)
    model = PeftModel.from_pretrained(base, lora_path, local_files_only=True)
    merged = model.merge_and_unload()

    logger.info("Saving merged checkpoint to: %s", output_dir)
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="5GB")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=True,
        local_files_only=True,
    )
    tokenizer.save_pretrained(output_dir)
    logger.info("Merge complete")
    return output_dir


def quantize_awq(merged_dir: str, output_dir: str) -> str:
    """AWQ-quantize the merged checkpoint using local calibration lines."""
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer

    logger.info("Loading merged checkpoint for AWQ: %s", merged_dir)
    calib_path = PROJECT_ROOT / "training_data" / "ocr_test_sample.txt"
    if calib_path.exists():
        with open(calib_path, encoding="utf-8") as handle:
            samples = [line.strip() for line in handle if line.strip()][:256]
    else:
        samples = [
            "Grilled Salmon with Lemon Butter",
            "Spaghetti Carbonara",
            "Caesar Salad",
            "Tomato Soup",
            "Roasted Chicken",
            "Paella",
            "Wiener Schnitzel",
            "Coq au Vin",
        ] * 32
    logger.info("Using %d local calibration samples", len(samples))

    model = AutoAWQForCausalLM.from_pretrained(
        merged_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        merged_dir,
        trust_remote_code=True,
        local_files_only=True,
    )

    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM",
    }
    logger.info("Running AWQ INT4 quantization...")
    model.quantize(tokenizer, quant_config=quant_config, calib_data=samples)

    logger.info("Saving AWQ checkpoint to: %s", output_dir)
    model.save_quantized(output_dir, safetensors=True)
    tokenizer.save_pretrained(output_dir)

    chat_template = os.path.join(merged_dir, "chat_template.jinja")
    if os.path.exists(chat_template):
        shutil.copy(chat_template, output_dir)

    logger.info("AWQ quantization complete")
    return output_dir


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/merge_and_quantize.py <lora_path> [output_name]")
        sys.exit(1)

    lora_path = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else "target-mt-7b-awq"

    merged_dir = str(MODELS_DIR / f"{output_name}-merged")
    awq_dir = str(MODELS_DIR / output_name)
    t0 = time.time()

    if not os.path.exists(merged_dir):
        merge_lora(lora_path, merged_dir)
    else:
        logger.info("Merged checkpoint exists, skipping: %s", merged_dir)

    if not os.path.exists(awq_dir):
        quantize_awq(merged_dir, awq_dir)
    else:
        logger.info("AWQ checkpoint exists, skipping: %s", awq_dir)

    logger.info("Done in %.0fs: %s", time.time() - t0, awq_dir)
    merged_size = sum(f.stat().st_size for f in Path(merged_dir).rglob("*.safetensors"))
    awq_size = sum(f.stat().st_size for f in Path(awq_dir).rglob("*.safetensors"))
    print(f"\nMerged BF16: {merged_size / 1e9:.1f} GB")
    print(f"AWQ 4-bit:   {awq_size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
