#!/usr/bin/env python3
"""Independent HuggingFace transformers PPL cross-check against vLLM prompt_logprobs.

Uses the exact same evaluation protocol: identical WikiText-2 test corpus,
``add_special_tokens=False``, first 100k tokens, and 2048-token non-overlapping windows.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

BASE_DIR = Path(os.environ.get("EXP_DIR", str(Path(__file__).resolve().parent.parent)))
CKPT_DIR = Path(os.environ.get("CKPT_DIR", str(BASE_DIR / "checkpoints")))
WIKITEXT = BASE_DIR / "data" / "wikitext2_test.txt"

CONFIG_SPECS: dict[str, tuple[str, str]] = {
    "BF16": ("Qwen2.5-7B-Instruct", "bfloat16"),
    "GPTQ-INT8": ("Qwen2.5-7B-Instruct-GPTQ-Int8", "bfloat16"),
    "GPTQ-INT4": ("Qwen2.5-7B-Instruct-GPTQ-Int4", "bfloat16"),
    "AWQ-INT4": ("Qwen2.5-7B-Instruct-AWQ-Int4", "float16"),
    "AutoRound-INT4": ("Qwen2.5-7B-Instruct-AutoRound-Int4", "bfloat16"),
}

PPL_MAX_TOKENS = 100_000
PPL_WINDOW = 2048


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIG_SPECS.keys()))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rel_path, dtype_name = CONFIG_SPECS[args.config]
    dtype = getattr(torch, dtype_name)
    model_path = str(CKPT_DIR / rel_path)
    print(f"=== HF PPL cross-check: {args.config} ===")

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.eval()

    token_ids = tok(
        WIKITEXT.read_text(encoding="utf-8"),
        add_special_tokens=False,
    ).input_ids[:PPL_MAX_TOKENS]
    windows = [token_ids[i : i + PPL_WINDOW] for i in range(0, len(token_ids), PPL_WINDOW)]

    total_nll = 0.0
    total_cnt = 0
    with torch.no_grad():
        for window in windows:
            ids = torch.tensor([window], device=model.device)
            logits = model(ids).logits[0, :-1].float()
            logp = torch.log_softmax(logits, dim=-1)
            total_nll += float(-logp.gather(1, ids[0, 1:].unsqueeze(1)).sum().item())
            total_cnt += len(window) - 1

    print(f"  HF PPL = {math.exp(total_nll / total_cnt):.4f} (n={total_cnt})")


if __name__ == "__main__":
    main()
