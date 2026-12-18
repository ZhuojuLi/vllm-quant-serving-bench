"""Alternative AWQ-Marlin + RAG translation backend for target-mt-7b checkpoints."""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from menu_translate.config import get_runtime_config

logger = logging.getLogger(__name__)

_MODELS_ROOT = os.environ.get(
    "MODELS_ROOT",
    str(get_runtime_config()["models"]["models_root"]),
)
_MODEL_BASE = Path(_MODELS_ROOT) / "translation"

MT_AWQ_MODELS: dict[str, str] = {
    "target-mt-7b": str(_MODEL_BASE / "target-mt-7b-awq"),
    "target-mt-7b-int4": str(_MODEL_BASE / "target-mt-7b-int4-awq"),
    "target-mt-7b-lora": str(_MODEL_BASE / "target-mt-7b-lora-awq"),
}

translator_instance: QwenTranslator | None = None

_OK_ABBR = {
    "A",
    "B",
    "C",
    "BBQ",
    "DIY",
    "VIP",
    "OK",
    "CH",
    "CM",
    "KG",
    "ML",
    "IPA",
    "XO",
    "VS",
    "VSOP",
    "BRLO",
}


class QwenTranslator:
    """RAG-assisted vLLM AWQ-Marlin translator for ``target-mt-7b`` family models."""

    SYSTEM_PROMPT = "翻译成中文，只输出译文。"

    def __init__(
        self,
        model_id: str = "target-mt-7b",
        gpu_device: int = 1,
        fast_startup: bool = False,
    ) -> None:
        from vllm import LLM, SamplingParams

        model_path, resolved_id = self._resolve_model_path(model_id)
        self.model_path = model_path
        self.model_id = resolved_id

        if fast_startup or os.environ.get("MT_DEV_MODE", "0") == "1":
            quantization = "awq"
            enforce_eager = True
            mode = "dev (fast startup)"
        else:
            quantization = "awq_marlin"
            enforce_eager = False
            mode = "prod (awq_marlin + CUDA graphs)"

        logger.info(
            "Loading translator [%s] %s: %s (GPU %d)",
            resolved_id,
            mode,
            model_path,
            gpu_device,
        )
        t0 = time.time()
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        env_gpu_mem = os.environ.get("VLLM_GPU_MEM_UTIL")
        gpu_mem = float(env_gpu_mem) if env_gpu_mem else 0.75

        self.llm = LLM(
            model=model_path,
            quantization=quantization,
            dtype="float16",
            max_model_len=256,
            gpu_memory_utilization=gpu_mem,
            enforce_eager=enforce_eager,
            trust_remote_code=True,
            tensor_parallel_size=1,
            enable_prefix_caching=True,
        )

        self.tokenizer = self.llm.get_tokenizer()
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=64,
            stop=["\n\n", "<|im_end|>"],
        )
        logger.info("Translator ready [%s] in %.1fs", resolved_id, time.time() - t0)

    @staticmethod
    def _resolve_model_path(model_id: str) -> tuple[str, str]:
        if model_id not in MT_AWQ_MODELS:
            model_path = str(_MODEL_BASE / model_id) if "/" not in model_id else model_id
            resolved_id = model_id
        else:
            model_path = MT_AWQ_MODELS[model_id]
            resolved_id = model_id
            if not os.path.isdir(model_path):
                for alt_id, alt_path in MT_AWQ_MODELS.items():
                    if os.path.isdir(alt_path):
                        model_path = alt_path
                        resolved_id = alt_id
                        break

        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"Translation model not found: {model_path}\n"
                f"Configured candidates: {list(MT_AWQ_MODELS.values())}"
            )
        return model_path, resolved_id

    def translate(
        self,
        texts: list[str],
        context: dict[str, Any] | None = None,
    ) -> list[str]:
        """Translate a batch of menu strings into Simplified Chinese."""
        _ = context
        if not texts:
            return []
        return self._translate_batch_rag(texts)

    def _translate_batch_rag(self, texts: list[str]) -> list[str]:
        """Deduplicate lines, check exact FAISS glossary hits, and batch-run vLLM."""
        uniq_texts = list(dict.fromkeys(texts))
        rag_results: dict[str, list[dict[str, Any]]] = {}
        try:
            from menu_translate.vector_retriever import get_retriever

            retriever = get_retriever()
            for t, res in zip(uniq_texts, retriever.search_batch(uniq_texts, top_k=3), strict=False):
                rag_results[t] = res
        except Exception as exc:
            logger.debug("Vector retriever unavailable: %s", exc)

        trans_map: dict[str, str] = {}
        llm_texts: list[str] = []
        for t in uniq_texts:
            hits = rag_results.get(t)
            if hits:
                top = hits[0]
                if top["score"] <= 0.10 and _validate_rag_match(t, top["term"]):
                    trans_map[t] = top["zh"]
                    continue
            llm_texts.append(t)

        if llm_texts:
            messages_list = [
                [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": t},
                ]
                for t in llm_texts
            ]
            formatted = self.tokenizer.apply_chat_template(
                messages_list,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if not isinstance(formatted, list):
                formatted = [formatted]

            outputs = self.llm.generate(formatted, self.sampling_params)
            for j, out in enumerate(outputs):
                raw = out.outputs[0].text.strip()
                trans_map[llm_texts[j]] = self._clean_output(raw, llm_texts[j])

        return [trans_map[t] for t in texts]

    def _translate_batch(self, texts: list[str]) -> list[str]:
        """Direct batch vLLM inference without FAISS short-circuiting."""
        prompts = [self._build_prompt(t) for t in texts]
        messages_list = [[{"role": "user", "content": p}] for p in prompts]
        formatted = self.tokenizer.apply_chat_template(
            messages_list,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(formatted, list):
            formatted = [formatted]

        outputs = self.llm.generate(formatted, self.sampling_params)
        return [
            self._clean_output(out.outputs[0].text.strip(), texts[i])
            for i, out in enumerate(outputs)
        ]

    def _clean_output(self, text: str, source: str = "") -> str:
        """Strip thinking tags, prefixes, and glossary-echo artifacts."""
        if not text:
            return text
        cleaned_all = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        lines = [ln.strip() for ln in cleaned_all.split("\n") if ln.strip()]
        if not lines:
            return cleaned_all
        first = re.sub(r"\*\*(.+?)\*\*", r"\1", lines[0])

        if _is_rag_regurgitation(first):
            logger.warning("RAG regurgitation dropped for %r: %r", source, first)
            return source

        for prefix in ("翻译：", "译文：", "翻译:", "中文：", "结果：", "输出：", "术语："):
            if first.startswith(prefix):
                first = first[len(prefix) :]
        first = first.strip()

        mixed_patterns = (
            (r"^[A-Za-z][A-Za-z0-9\s,\.\(\)]+\s*=\s*", ""),
            (r"^[A-Za-z][A-Za-z0-9\s,\.\(\)]+\s*译为[：:]?\s*", ""),
            (r"^[A-Za-z][A-Za-z0-9\s,\.\(\)]+\s*翻译为[：:]?\s*", ""),
        )
        for pattern, repl in mixed_patterns:
            candidate = re.sub(pattern, repl, first)
            if candidate != first:
                first = candidate
                break

        if _is_rag_regurgitation(first):
            return source

        if re.search(r"[一-鿿]", first):
            latin_words = re.findall(r"[A-Za-z]{2,}", first)
            foreign = [w for w in latin_words if w not in _OK_ABBR]
            if foreign:
                logger.debug("Mixed script translation for %r: %r (%s)", source, first, foreign)

        return first

    def _build_prompt(
        self,
        text: str,
        rag_results: list[dict[str, Any]] | None = None,
    ) -> str:
        """Build single-turn translation prompt with optional glossary hints."""
        rag_hint = ""
        if rag_results:
            from menu_translate.vector_retriever import get_retriever

            rag_hint = get_retriever().format_rag_hint(rag_results[:3])
        else:
            try:
                from menu_translate.kb_retriever import get_rag_hint

                rag_hint = get_rag_hint(text, top_k=3)
            except Exception:
                rag_hint = ""

        lang_hint = self._detect_lang_hint(text)
        instruction = (
            "你是一位菜单翻译专家。将以下菜名翻译成中文食客能看懂的叫法，只输出译文。"
        )
        context_parts: list[str] = []
        if rag_hint and len(text.strip()) >= 3:
            context_parts.append(f"参考术语：{rag_hint}")
        if lang_hint:
            context_parts.append(f"源语言：{lang_hint}")
        if context_parts:
            instruction += "\n" + "\n".join(context_parts)
        return f"{instruction}\n\n{text}"

    @staticmethod
    def _detect_lang_hint(text: str) -> str:
        if re.search(r"[ぁ-ゟ゠-ヿ]", text):
            return "日语"
        if re.search(r"[฀-๿]", text):
            return "泰语"
        if re.search(r"[؀-ۿ]", text):
            return "阿拉伯语"
        if re.search(r"[éèêëàâîïôùûçœÉÈÊËÀÂÎÏÔÙÛÇŒñÑ]", text):
            return "法语/西班牙语"
        if re.search(r"[äöüßÄÖÜ]", text):
            return "德语"
        return "英语/拉丁语系"


def _validate_rag_match(source: str, matched_term: str) -> bool:
    """Verify lexical/script overlap between query and top-1 FAISS hit."""
    if not source or not matched_term:
        return False

    src_lower = source.lower().strip()
    term_lower = matched_term.lower().strip()
    if src_lower in term_lower or term_lower in src_lower:
        return True

    src_words = set(re.findall(r"[a-zà-ÿ]{3,}", src_lower))
    term_words = set(re.findall(r"[a-zà-ÿ]{3,}", term_lower))
    if src_words and term_words:
        overlap = src_words & term_words
        if overlap:
            return True
        if len(src_words) >= 2:
            return False

    src_cjk = set(re.findall(r"[一-鿿]", source))
    term_cjk = set(re.findall(r"[一-鿿]", matched_term))
    if src_cjk and term_cjk and not (src_cjk & term_cjk):
        return False

    if len(src_words) >= 2 and not term_words and not src_cjk:
        return False
    if len(term_words) >= 2 and not src_words and not term_cjk:
        return False
    return True


def _is_rag_regurgitation(text: str) -> bool:
    """Detect whether model output echoed ``term=translation`` glossary hints."""
    if not text or len(text) < 3:
        return False
    term_pairs = re.findall(r"[^;；]+\s*=\s*[^;；]+", text)
    if len(term_pairs) >= 2:
        return True
    if len(term_pairs) == 1:
        return len(term_pairs[0]) / max(len(text), 1) > 0.7
    return False


def get_translator(
    model_id: str | None = None,
    gpu_device: int | None = 1,
) -> QwenTranslator:
    """Return singleton AWQ-Marlin translator."""
    global translator_instance
    if translator_instance is not None:
        return translator_instance

    resolved_model = model_id or os.environ.get("MT_AWQ_MODEL", "target-mt-7b")
    resolved_gpu = int(os.environ.get("MT_AWQ_GPU", "1")) if gpu_device is None else gpu_device
    translator_instance = QwenTranslator(model_id=resolved_model, gpu_device=resolved_gpu)
    return translator_instance
