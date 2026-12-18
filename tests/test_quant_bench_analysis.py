"""Offline CPU unit tests for the 5-config x 9-workload vLLM quantization benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from menu_translate.quant_bench_analysis import (
    CONCURRENCIES,
    DISPLAY_CONFIGS,
    PRIMARY_5_CONFIGS,
    PROMPT_LENGTHS,
    analyze_key_findings,
    build_summary_rows,
    index_runs,
    load_all_runs,
    load_quality_results,
    theoretical_c1_tok_s,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_5x9_matrix_completeness_and_total_runs() -> None:
    runs = load_all_runs()
    idx = index_runs(runs)
    assert len(runs) == 56

    # All 5 primary precision configs x 9 (prompt_len, concurrency) cells = 45 runs
    for cfg in PRIMARY_5_CONFIGS:
        for plen in PROMPT_LENGTHS:
            for conc in CONCURRENCIES:
                key = (cfg, plen, conc)
                assert key in idx, f"missing primary cell {key}"
                run = idx[key]
                assert run.output_len == 256
                assert run.output_throughput > 0.0
                assert run.benchmark_duration_s > 1.0
                assert run.ttft_p99_ms >= run.ttft_median_ms > 0.0
                assert run.tpot_p99_ms >= run.tpot_mean_ms > 0.0

    # 9 AWQ-Marlin kernel-isolation A/B runs + 2 prefix-cache-OFF A/B runs
    for plen in PROMPT_LENGTHS:
        for conc in CONCURRENCIES:
            assert ("AWQ-Marlin", plen, conc) in idx
    assert ("BF16-NoPC", 4096, 32) in idx
    assert ("GPTQ-INT4-NoPC", 4096, 32) in idx


def test_awq_marlin_vs_naive_awq_9_3x_speedup_and_gptq_parity() -> None:
    runs = load_all_runs()
    quality = load_quality_results()
    findings = analyze_key_findings(runs, quality)
    idx = index_runs(runs)

    # C=1 @ prompt=1024: 192.55 vs 20.64 tok/s -> 9.33x (~9.3x) speedup on identical weights
    c1_speedup = findings["awq_marlin_vs_naive_c1_speedup"]
    assert 9.25 <= c1_speedup <= 9.40
    assert pytest.approx(idx[("AWQ-INT4", 1024, 1)].output_throughput, rel=1e-3) == 20.64
    assert pytest.approx(idx[("AWQ-Marlin", 1024, 1)].output_throughput, rel=1e-3) == 192.55

    # Speedup persists across C=8 (~8.9x) and C=32 (~6.1x)
    assert 8.80 <= findings["awq_marlin_vs_naive_c8_speedup"] <= 9.00
    assert 6.00 <= findings["awq_marlin_vs_naive_c32_speedup"] <= 6.20

    # Once both run Marlin W4A16, AWQ-Marlin matches GPTQ-INT4 within < 0.1%
    assert findings["awq_marlin_vs_gptq_int4_c1_rel_diff"] < 0.001


def test_prefix_cache_p99_ttft_contamination_and_amplification() -> None:
    runs = load_all_runs()
    quality = load_quality_results()
    findings = analyze_key_findings(runs, quality)
    idx = index_runs(runs)

    # With prefix cache ON at p=4096, C=32, BF16 appears ~10.94x slower in P99 TTFT than GPTQ-INT4
    assert 10.8 <= findings["pc_on_bf16_vs_int4_p99_ttft_ratio"] <= 11.1

    # With --no-enable-prefix-caching, GPTQ-INT4 P99 TTFT amplifies 13.18x (802.39 -> 10573.47 ms)
    # and benchmark duration jumps 4.35x (26.17 -> 113.86 s)
    assert findings["int4_nopc_vs_pc_p99_ttft_amplification"] > 13.0
    assert findings["int4_nopc_vs_pc_duration_ratio"] > 4.3

    # Meanwhile BF16 duration & P99 TTFT remain invariant (<2% change), confirming cache miss
    assert 0.98 <= findings["bf16_nopc_vs_pc_duration_ratio"] <= 1.02
    bf16_on_p99 = idx[("BF16", 4096, 32)].ttft_p99_ms
    bf16_off_p99 = idx[("BF16-NoPC", 4096, 32)].ttft_p99_ms
    assert abs(bf16_off_p99 - bf16_on_p99) / bf16_on_p99 < 0.02

    # Without prefix cache reuse, INT4 prefill is actually slightly slower than BF16 at 4K
    assert idx[("GPTQ-INT4-NoPC", 4096, 32)].ttft_p99_ms > bf16_off_p99


def test_ppl_quality_hierarchy_and_roofline_efficiency() -> None:
    runs = load_all_runs()
    quality = load_quality_results()
    rows = {r["config"]: r for r in build_summary_rows(runs, quality)}
    findings = analyze_key_findings(runs, quality)

    assert tuple(rows.keys()) == DISPLAY_CONFIGS
    # GPTQ-INT8 is virtually lossless (+0.09% PPL vs BF16)
    assert findings["int8_vs_bf16_ppl_rel_diff"] < 0.001
    # Dual-stack vLLM prompt_logprobs vs HF transformers PPL parity < 0.03%
    assert findings["dual_stack_ppl_max_rel_diff"] <= 0.0003

    # INT4 PPL stays within +4%..+7% of BF16 across AWQ / AutoRound / GPTQ
    for cfg in ("AWQ-INT4", "AutoRound-INT4", "GPTQ-INT4"):
        assert 4.0 <= rows[cfg]["ppl_delta_pct"] <= 7.0

    # Roofline bandwidth ceiling doubles per bit-width halving, while W4A16 kernel efficiency < BF16
    assert pytest.approx(theoretical_c1_tok_s("GPTQ-INT4") / theoretical_c1_tok_s("BF16")) == 4.0
    assert 71.0 <= rows["BF16"]["bw_efficiency_p128_pct"] <= 73.0
    assert 37.0 <= rows["AWQ-Marlin"]["bw_efficiency_p128_pct"] <= 39.0
    assert rows["AWQ-INT4"]["bw_efficiency_p128_pct"] < 5.0


def test_offline_summary_cli_runs_under_two_seconds() -> None:
    script = REPO_ROOT / "examples" / "run_offline_summary.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(script), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"offline summary took {elapsed:.2f}s (> 2.0s budget)"

    payload = json.loads(proc.stdout)
    assert payload["findings"]["total_runs"] == 56
    assert payload["findings"]["primary_matrix_runs"] == 45
    assert len(payload["summary"]) == 6
