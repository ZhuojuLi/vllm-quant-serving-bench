# vllm-quant-serving-bench [![CI](https://github.com/ZhuojuLi/vllm-quant-serving-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ZhuojuLi/vllm-quant-serving-bench/actions/workflows/ci.yml)
Co-resident 20 GiB OCR + INT4 vLLM serving runtime and 5-config × 9-workload Qwen2.5-7B quantization & prefix-cache benchmark ([中文文档](README_zh.md)).

| Config (`Qwen2.5-7B`, A100-80GB) | Wt (GiB) | C=1 tok/s | C=8 tok/s | C=32 tok/s | P50 TTFT@1K | PC-ON / OFF P99 TTFT@4K,C32 | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 14.19 | 94.6 | 720.9 | 2397.9 | 78.6 ms | 8781.8 / 8659.6 ms | 7.1977 (ref) |
| GPTQ-INT8 | 8.25 | 142.3 | 1088.6 | 3325.5 | 104.1 ms | 751.2 ms / — | 7.2044 (+0.09%) |
| GPTQ-INT4 (Marlin) | 5.19 | 192.6 | 1458.8 | 3767.8 | 91.6 ms | 802.4 / 10573.5 ms (13.2×) | 7.6839 (+6.75%) |
| AWQ-INT4 (`naive`) | 5.19 | **20.6** | 161.8 | 622.4 | 117.0 ms | 709.4 ms / — | 7.5040 (+4.26%) |
| AWQ-Marlin (`awq_marlin`) | 5.19 | **192.6 (9.33×)** | **1439.3** | **3798.4** | 92.6 ms | 758.7 ms / — | 7.5040 (same ckpt) |
| AutoRound-INT4 (Marlin) | 5.19 | 194.8 | 1454.8 | 3747.1 | 90.2 ms | 781.4 ms / — | 7.6142 (+5.79%) |

```bash
pip install -e ".[dev]"
python examples/run_offline_summary.py
pytest -q
```

## What

`vllm-quant-serving-bench` pairs a **56-run vLLM quantization & prefix-cache benchmark** on `Qwen2.5-7B-Instruct` (`5` configs × `9` workloads + kernel & prefix-cache A/B runs) with a **20 GiB co-resident visual translation runtime** running ONNX Runtime PP-OCRv6 alongside an in-process INT4 `target-mt-7b` vLLM engine.

## Why

Co-locating high-resolution OCR and a 7B LLM inside 20 GiB VRAM fails from allocator fragmentation, subprocess CUDA context duplication, and kernel misconfiguration rather than model perplexity. Standard serving benchmarks also conflate quantization speed with KV-cache reuse when fixed seeds interact with prefix caching. This repo provides reproducible A/B measurements of those pitfalls alongside CPU-verifiable runtime mitigations.

## Quickstart

Run the pure-CPU analyzer (`< 0.1 s`, no GPU or weights needed) and all 17 unit tests:

```bash
pip install -e ".[dev]"
python examples/run_offline_summary.py
pytest -q
```

For GPU serving (`pip install -e ".[serving]"`) or matrix reproduction, see [config.example.yaml](config.example.yaml) and [quantization-benchmark/README.md](quantization-benchmark/README.md).

## Architecture & Benchmark Matrix

```mermaid
flowchart LR
    IMG["Image"] --> OCR["PP-OCRv6 ONNX<br/><=2048 / Pad 2560^2<br/>5G Arena + Rebuild"]
    OCR --> PRICE["price_preserve"]
    PRICE --> VLLM["vLLM (MP=0)<br/>target-mt-7b INT4"]
    PRICE --> RENDER["inpaint + render"]
    VLLM --> RENDER --> OUT["JPEG"]
```

- **20 GiB Runtime (`src/menu_translate/`)**: `ocr_arena.py` & `ocr_paddle.py` map `> 2048` inputs onto one zero-offset `2560×2560` right/bottom-padded bucket with a 5-rebuild circuit breaker; `translator_mt.py` sets `VLLM_ENABLE_V1_MULTIPROCESSING=0`; `price_preserve.py` & `render.py` protect currency pixels during mask erasure.
- **5 × 9 Matrix (`quantization-benchmark/`)**: `BF16`, `GPTQ-INT8`, `GPTQ-INT4`, `AWQ-INT4` (`awq` vs `awq_marlin`), and `AutoRound-INT4` over `prompt ∈ {128, 1024, 4096} × concurrency ∈ {1, 8, 32}` (`output=256`, `256` prompts/run, A100-80GB, `vLLM 0.23.0`).

## Verified Results

- **9.33× Kernel Trap**: Explicit `--quantization awq` forces the naive kernel (`20.6 tok/s` at `C=1, p=1024`, `3.9%` HBM efficiency); `awq_marlin` on identical weights reaches **`192.6 tok/s` (`9.33×` `C=1`, `8.90×` `C=8`, `6.10×` `C=32`)**, matching `GPTQ-INT4` (`192.6 tok/s`) within `0.04%`.
- **Prefix-Cache Contamination (`p=4096, C=32`)**: With `--seed 42` and cache ON, `BF16` P99 TTFT (`8781.8 ms`) looks `10.94×` slower than `GPTQ-INT4` (`802.4 ms`) as the `63.9 GiB` KV working set fits INT4's `~66 GiB` KV pool (`75%` hit) but thrashes BF16's `55.19 GiB` pool (`14%` hit). With `--no-enable-prefix-caching`, `GPTQ-INT4` P99 TTFT jumps **`13.18×` to `10573.5 ms` (`113.86 s`)** while `BF16` stays flat (`8659.6 ms`, `105.95 s`).
- **PPL Parity & Arena Resilience**: `vLLM prompt_logprobs` vs HuggingFace `transformers` PPL agrees within **`< 0.03%`** (`GPTQ-INT8` `+0.09%` vs `BF16`). Under a **`1 GiB` ORT arena cap**, mixed-resolution OCR stress passes **`90/90` runs** (`0` unhandled exceptions); **`17/17`** offline CPU tests pass in `< 1 s`.

| Throughput vs Concurrency | TTFT vs Prompt Length | Roofline vs Measured |
|---|---|---|
| ![fig1](quantization-benchmark/figures/fig1_throughput_vs_concurrency.png) | ![fig2](quantization-benchmark/figures/fig2_ttft_vs_prompt_len.png) | ![fig3](quantization-benchmark/figures/fig3_theory_vs_actual.png) |

## Limitations

- Weights (`.safetensors`, `.onnx`), fonts, and menu photos are excluded; live GPU serving requires local PP-OCRv6 ONNX weights and a quantized `target-mt-7b` model.
- Benchmarks target A100-80GB (W4A16 Marlin / cuBLAS); Hopper FP8 / W4A8 ratios differ.

## License

Apache-2.0 — see [LICENSE](LICENSE).
