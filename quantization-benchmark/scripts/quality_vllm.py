#!/usr/bin/env python3
"""vLLM quality evaluation: WikiText-2 PPL (via prompt_logprobs) + 20-prompt Golden set."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(os.environ.get("EXP_DIR", str(Path(__file__).resolve().parent.parent)))
CKPT_DIR = Path(os.environ.get("CKPT_DIR", str(BASE_DIR / "checkpoints")))
RESULTS_DIR = BASE_DIR / "results"
WIKITEXT = BASE_DIR / "data" / "wikitext2_test.txt"
GOLDEN_REF = RESULTS_DIR / "golden_outputs_bf16.json"

CONFIGS: dict[str, dict[str, str | None]] = {
    "BF16": {"path": "Qwen2.5-7B-Instruct", "quant": None, "dtype": "bfloat16"},
    "GPTQ-INT8": {"path": "Qwen2.5-7B-Instruct-GPTQ-Int8", "quant": "gptq", "dtype": "bfloat16"},
    "GPTQ-INT4": {"path": "Qwen2.5-7B-Instruct-GPTQ-Int4", "quant": "gptq", "dtype": "bfloat16"},
    "AWQ-INT4": {
        "path": "Qwen2.5-7B-Instruct-AWQ-Int4",
        "quant": "awq_marlin",
        "dtype": "float16",
    },
    "AutoRound-INT4": {
        "path": "Qwen2.5-7B-Instruct-AutoRound-Int4",
        "quant": "gptq",
        "dtype": "bfloat16",
    },
}

GOLDEN_PROMPTS = [
    "Explain the difference between process and thread in one paragraph.",
    "Write a Python function to compute Fibonacci numbers using memoization.",
    "What is the capital of France?",
    "Translate to Chinese: The quick brown fox jumps over the lazy dog.",
    "Summarize: Quantization reduces model size by representing weights with fewer bits.",
    "What is 17 × 23?",
    "Write a haiku about the ocean.",
    "Explain what gradient descent is in simple terms.",
    "What are the pros and cons of using Docker?",
    "Write a one-sentence definition of entropy.",
    "Convert Celsius to Fahrenheit formula?",
    "What does HTTP stand for?",
    "Name three sorting algorithms and their time complexity.",
    "Explain the CAP theorem briefly.",
    "What is the difference between RAM and ROM?",
    "Write a regular expression to match email addresses.",
    "What is the time complexity of binary search?",
    "Explain what a closure is in programming.",
    "What is the difference between supervised and unsupervised learning?",
    "Translate to English: 机器学习是人工智能的一个子领域。",
]

PPL_MAX_TOKENS = 100_000
PPL_WINDOW = 2048


def compute_ppl(llm: Any, tokenizer: Any) -> float:
    """Compute WikiText-2 perplexity over 2048-token windows via vLLM prompt_logprobs."""
    from vllm import SamplingParams

    text = WIKITEXT.read_text(encoding="utf-8")
    token_ids = tokenizer(text, add_special_tokens=False).input_ids[:PPL_MAX_TOKENS]
    windows = [token_ids[i : i + PPL_WINDOW] for i in range(0, len(token_ids), PPL_WINDOW)]

    sp = SamplingParams(prompt_logprobs=1, max_tokens=1, temperature=0, detokenize=False)
    outputs = llm.generate(
        prompts=[{"prompt_token_ids": w} for w in windows],
        sampling_params=sp,
        use_tqdm=False,
    )
    total_nll = 0.0
    total_cnt = 0
    for out, window in zip(outputs, windows, strict=False):
        for i in range(1, len(window)):
            entry = out.prompt_logprobs[i]
            if entry is None:
                continue
            lp = entry.get(window[i])
            if lp is None:
                continue
            total_nll -= float(lp.logprob)
            total_cnt += 1
    ppl = math.exp(total_nll / total_cnt)
    print(f"  PPL = {ppl:.4f} (n={total_cnt})")
    return ppl


def generate_golden(llm: Any, tokenizer: Any) -> list[str]:
    """Generate greedy responses across the 20-prompt Golden reference set."""
    from vllm import SamplingParams

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in GOLDEN_PROMPTS
    ]
    outs = llm.generate(
        prompts=prompts,
        sampling_params=SamplingParams(temperature=0, max_tokens=256),
        use_tqdm=False,
    )
    return [str(o.outputs[0].text) for o in outs]


def word_overlap_rate(ref: str, gen: str) -> float:
    ref_words = set(ref.lower().split())
    gen_words = set(gen.lower().split())
    return len(ref_words & gen_words) / len(ref_words) if ref_words else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIGS.keys()))
    args = parser.parse_args()

    from vllm import LLM

    cfg = CONFIGS[args.config]
    model_path = str(CKPT_DIR / str(cfg["path"]))
    print(f"=== Quality eval: {args.config} (quant={cfg['quant']}, dtype={cfg['dtype']}) ===")

    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": cfg["dtype"],
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "seed": 42,
        "trust_remote_code": True,
    }
    if cfg["quant"]:
        llm_kwargs["quantization"] = cfg["quant"]
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    ppl = compute_ppl(llm, tokenizer)
    outputs = generate_golden(llm, tokenizer)

    winrate: float | None = None
    if args.config == "BF16":
        GOLDEN_REF.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    elif GOLDEN_REF.exists():
        ref = json.loads(GOLDEN_REF.read_text(encoding="utf-8"))
        wins = sum(1 for r, g in zip(ref, outputs, strict=False) if word_overlap_rate(r, g) >= 0.7)
        winrate = wins / len(GOLDEN_PROMPTS)

    out_file = RESULTS_DIR / "quality_results.json"
    RESULTS_DIR.mkdir(exist_ok=True)
    quality = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    quality[args.config] = {"ppl": round(ppl, 4), "golden_winrate": winrate}
    out_file.write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
