# Qwen2.5-7B vLLM Quantization & Prefix-Cache Serving Benchmark

Systematic evaluation of **Qwen2.5-7B-Instruct** across **5 precision configurations × 9 workloads** (plus kernel-isolation and prefix-cache A/B runs = **56 runs total**) on a single **NVIDIA A100-SXM4-80GB** with **vLLM 0.23.0**, anchored against a memory-bandwidth roofline model and an independent HuggingFace `transformers` perplexity cross-check.

## Experimental Matrix & Controls

- **Model**: `Qwen2.5-7B-Instruct` (~7.6B parameters; GQA 4 KV heads × 128 dim × 28 layers = 56 KiB KV/token in BF16).
- **Precision Configurations**:
  1. `BF16` — reference checkpoint (14.19 GiB)
  2. `GPTQ-INT8` — `gptqmodel 7.3.6`, `group_size=128`, symmetric, `lm_head` unquantized (8.25 GiB)
  3. `GPTQ-INT4` — `gptqmodel 7.3.6`, `group_size=128`, symmetric, Marlin W4A16 kernel (5.19 GiB)
  4. `AWQ-INT4` — `autoawq` GEMM `group_size=128` evaluated under both explicit `--quantization awq` (`naive` kernel) and `--quantization awq_marlin` (`marlin` kernel) on identical weights (5.19 GiB)
  5. `AutoRound-INT4` — `auto-round 0.15.0` GPTQ export, `group_size=128`, Marlin W4A16 kernel (5.19 GiB)
- **Workloads**: `prompt_len ∈ {128, 1024, 4096} × concurrency ∈ {1, 8, 32}` (9 workloads), `output_len=256`, `num_prompts=256`, `--max-model-len 8192 --gpu-memory-utilization 0.90 --seed 42`, cold container restart + discarded warmup per configuration.

## Summary Table (`prompt=1024`, Cold `C=1`)

| Config | Weights | C=1 tok/s | C=8 tok/s | C=32 tok/s | P50 TTFT@1K | P99 TPOT@C32 | WikiText-2 PPL | Golden |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| BF16 | 14.19 GiB | 94.6 | 720.9 | 2397.9 | 78.6 ms | 12.64 ms | 7.1977 (ref) | ref |
| GPTQ-INT8 | 8.25 GiB | 142.3 | 1088.6 | 3325.5 | 104.1 ms | 9.02 ms | 7.2044 (+0.09%) | 70% |
| GPTQ-INT4 | 5.19 GiB | 192.6 | 1458.8 | 3767.8 | 91.6 ms | 7.73 ms | 7.6839 (+6.75%) | 40% |
| AWQ-INT4 (`naive`) | 5.19 GiB | **20.6** | 161.8 | 622.4 | 117.0 ms | 50.28 ms | 7.5040 (+4.26%) | 45% |
| AWQ-Marlin (`awq_marlin`) | 5.19 GiB | **192.6 (9.33×)** | **1439.3** | **3798.4** | 92.6 ms | 7.72 ms | 7.5040 (same ckpt) | — |
| AutoRound-INT4 | 5.19 GiB | 194.8 | 1454.8 | 3747.1 | 90.2 ms | 7.88 ms | 7.6142 (+5.79%) | 40% |

Raw artifacts: [results/all_runs.csv](results/all_runs.csv) · [results/summary_table_full.csv](results/summary_table_full.csv) · [results/quality_results.json](results/quality_results.json)

| Decode Throughput vs Concurrency | TTFT vs Prompt Length | Bandwidth Ceiling vs Measured Efficiency |
|---|---|---|
| ![fig1](figures/fig1_throughput_vs_concurrency.png) | ![fig2](figures/fig2_ttft_vs_prompt_len.png) | ![fig3](figures/fig3_theory_vs_actual.png) |

## Pre-Registered Hypotheses vs Measured Verdicts (4/4 Confirmed)

| ID | Pre-Run Prediction | Measured Outcome | Verdict |
|---|---|---|---|
| H1 | `C=1` INT4 speedup is `1.5–2.5×` (below `4×` byte-ratio ceiling due to W4A16 dequant + unquantized `lm_head` + KV traffic) | **2.10×** (`p=128`) / **1.84×** (`p=4096`); Marlin bandwidth efficiency **37.8%** vs cuBLAS BF16 **71.9%** | Confirmed |
| H2 | `C=32` narrows INT4 throughput advantage as arithmetic intensity shifts toward compute-bound execution | `2.04× (C=1) → 2.02× (C=8) → 1.57× (C=32)` at `p=1024` | Confirmed |
| H3 | Long-prompt (`p=4096`) `C=1` TTFT is slightly worse on INT4 because prefill is compute-bound | `p=1024`: `+16%` (`91.6 vs 78.6 ms`); `p=4096`: `+16%` (`308.2 vs 265.9 ms`) | Confirmed |
| H4 | Quality follows `INT8 ≈ BF16 > INT4`, with INT4 methods within `~2%` of each other | `GPTQ-INT8` `+0.09%` PPL; INT4 methods `7.504–7.684` (`≤2.4%` spread); dual-stack vLLM vs HF PPL drift **< 0.03%** | Confirmed |

## Finding 1 — The `awq` vs `awq_marlin` Kernel Trap (9.33× C=1 Gap)

Passing `--quantization awq` explicitly forces vLLM onto the fallback naive dequantization kernel (`20.64 tok/s` at `C=1, p=1024`, 3.9% HBM efficiency — **4.58× slower than BF16**). Switching only the kernel flag to `--quantization awq_marlin` on the exact same checkpoint ([scripts/awq_marlin_ab.sh](scripts/awq_marlin_ab.sh)) restores **192.55 tok/s (9.33× speedup)**, matching `GPTQ-INT4` (`192.62 tok/s`) within `0.04%`:

| `prompt=1024` | `AWQ-INT4` (naive) | `AWQ-Marlin` (`awq_marlin`) | `GPTQ-INT4` (Marlin) |
|---|---:|---:|---:|
| `C=1` | 20.6 tok/s | **192.6 tok/s (9.33×)** | 192.6 tok/s |
| `C=8` | 161.8 tok/s | **1439.3 tok/s (8.90×)** | 1458.8 tok/s |
| `C=32` | 622.4 tok/s | **3798.4 tok/s (6.10×)** | 3767.8 tok/s |

## Finding 2 — Prefix-Cache Benchmark Contamination (10.9× Apparent TTFT Gap)

At `prompt=4096, concurrency=32`, default vLLM prefix caching produced P99 TTFT of **8781.8 ms** on `BF16` versus **802.4 ms** on `GPTQ-INT4` (`10.94×` gap). Root cause: `vllm bench serve --dataset-name random --seed 42` generates identical prompt sequences across `C=1`, `C=8`, and `C=32` runs (`256 × 4352 tokens × 56 KiB = 63.9 GiB` KV working set). `GPTQ-INT4` (5.19 GiB weights → ~66 GiB KV pool) retains the prior run's KV blocks (75% hit rate), whereas `BF16` (14.19 GiB weights → 55.19 GiB KV pool) suffers LRU eviction thrashing (14% hit rate).

Re-running `p=4096, C=32` with `--no-enable-prefix-caching` ([scripts/prefixcache_ab.sh](scripts/prefixcache_ab.sh)) isolates true cold-prefill behavior:

| Configuration (`p=4096, C=32`) | Prefix Cache ON | Prefix Cache OFF (`--no-enable-prefix-caching`) | Amplification |
|---|---:|---:|---:|
| `BF16` | 106.22 s / P99 TTFT 8781.8 ms | **105.95 s / P99 TTFT 8659.6 ms** | 0.99× (flat) |
| `GPTQ-INT4` | 26.17 s / P99 TTFT 802.4 ms | **113.86 s / P99 TTFT 10573.5 ms** | **13.18× P99 TTFT / 4.35× duration** |

## Reproduction Scripts

| Script | Purpose |
|---|---|
| `scripts/run_bench.sh` | Primary 5 × 9 serving matrix via `vllm bench serve` |
| `scripts/awq_marlin_ab.sh` | Kernel-only A/B (`--quantization awq` vs `awq_marlin`) on identical AWQ weights |
| `scripts/prefixcache_ab.sh` | Prefix-cache ON vs `--no-enable-prefix-caching` A/B at `p=4096, C=32` |
| `scripts/quality_vllm.py` & `scripts/run_quality.sh` | WikiText-2 PPL (`prompt_logprobs`) + 20-prompt Golden evaluation |
| `scripts/ppl_crosscheck_hf.py` | Independent HuggingFace `transformers` PPL cross-check (`<0.03%` parity) |
| `scripts/summary.py` & `scripts/plot.py` | Summary CSV generator (stdlib-only) and Matplotlib figure generator |
