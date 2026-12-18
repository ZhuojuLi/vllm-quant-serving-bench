"""In-process vLLM V1 machine translation engine for target-mt-7b (INT4 Marlin).

Loaded directly in-process via ``vllm.LLM`` with ``VLLM_ENABLE_V1_MULTIPROCESSING=0``
so that the GPU memory footprint stays bounded under a 20 GiB co-resident budget
alongside ONNX Runtime PP-OCRv6, with automatic single-shot recovery on
``EngineDeadError``.
"""

from __future__ import annotations

import gc
import logging
import os
import time
from typing import Any

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是一位专业的餐厅菜单翻译专家。将用户输入的菜单文本准确翻译为简体中文。"
    "菜名、食材、分类、风味描述应使用自然的中餐烹饪术语。"
    "只输出译文本身，不要添加、扩展、编造或补充任何内容，不要提供解释。"
)


class TranslatorMT:
    """In-process vLLM V1 translator for quantized ``target-mt-7b`` checkpoints."""

    _instance: TranslatorMT | None = None

    def __init__(self) -> None:
        from vllm import SamplingParams

        cfg = get_runtime_config()
        budget_cfg = cfg["vram_budget"]
        models_cfg = cfg["models"]

        model_path = os.environ.get(
            "MT_MODEL",
            str(models_cfg["translator_model_dir"]),
        )
        gpu_mem = float(
            os.environ.get(
                "MT_GPU_MEM",
                str(budget_cfg["vllm_gpu_memory_utilization"]),
            )
        )

        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"target-mt-7b checkpoint not found: {model_path}")

        logger.info("Loading target-mt-7b translator: %s (gpu_mem=%s)", model_path, gpu_mem)
        t0 = time.time()

        # Keep vLLM V1 EngineCore inside the worker process to prevent parent+child
        # CUDA context duplication and orphan-process VRAM leaks under 20 GiB caps.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ.pop("VLLM_USE_V1", None)

        self._model_path = model_path
        self._gpu_mem = gpu_mem
        self._max_model_len = int(budget_cfg["vllm_max_model_len"])
        self._max_num_seqs = int(
            os.environ.get("MT_MAX_NUM_SEQS", str(budget_cfg["vllm_max_num_seqs"]))
        )
        self._disable_thinking = os.environ.get("MT_DISABLE_THINKING", "0") == "1"

        self.llm: Any = None
        self._load_llm()

        self.tokenizer = self.llm.get_tokenizer()
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=128,
            top_p=0.6,
            top_k=20,
            repetition_penalty=1.05,
            stop=["<|eos|>", "\n\n"],
        )

        logger.info("target-mt-7b translator ready (%.1fs)", time.time() - t0)

    def _load_llm(self) -> None:
        from vllm import LLM

        self.llm = LLM(
            model=self._model_path,
            quantization="auto_gptq",
            dtype="float16",
            max_model_len=self._max_model_len,
            gpu_memory_utilization=self._gpu_mem,
            max_num_seqs=self._max_num_seqs,
            enforce_eager=False,
            trust_remote_code=True,
            tensor_parallel_size=1,
            enable_prefix_caching=True,
        )

    def _rebuild_llm(self) -> None:
        """Rebuild the in-process vLLM engine after an EngineDead/EngineCore fault."""
        logger.warning("vLLM EngineCore fault detected; rebuilding translator in-process...")
        try:
            del self.llm
        except AttributeError:
            pass
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
        self._load_llm()
        self.tokenizer = self.llm.get_tokenizer()
        logger.warning("vLLM engine rebuild completed")

    @classmethod
    def get(cls) -> TranslatorMT:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def translate(self, texts: list[str], **_: Any) -> list[str]:
        """Translate menu lines with order-preserving deduplication and batch inference."""
        if not texts:
            return []

        uniq = list(dict.fromkeys(texts))
        messages_list = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": t},
            ]
            for t in uniq
        ]
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self._disable_thinking:
            template_kwargs["enable_thinking"] = False

        formatted = self.tokenizer.apply_chat_template(messages_list, **template_kwargs)
        if not isinstance(formatted, list):
            formatted = [formatted]

        t0 = time.time()
        try:
            outputs = self.llm.generate(formatted, self.sampling_params)
        except Exception as exc:
            if "EngineDead" in type(exc).__name__ or "EngineCore" in str(exc):
                self._rebuild_llm()
                outputs = self.llm.generate(formatted, self.sampling_params)
            else:
                raise

        results: list[str] = []
        for out in outputs:
            text = out.outputs[0].text.strip().replace("\n", " ").strip()
            results.append(text)

        table = dict(zip(uniq, results, strict=False))
        logger.info(
            "Translated %d lines (%d unique) in %.2fs",
            len(texts),
            len(uniq),
            time.time() - t0,
        )
        return [table[t] for t in texts]


def get_translator() -> TranslatorMT:
    return TranslatorMT.get()
