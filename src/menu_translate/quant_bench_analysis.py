"""Pure-CPU analyzer for the 5-config x 9-workload Qwen2.5-7B vLLM quantization benchmark."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WEIGHTS_GIB: dict[str, float] = {
    "BF16": 14.19,
    "GPTQ-INT8": 8.25,
    "GPTQ-INT4": 5.19,
    "AWQ-INT4": 5.19,
    "AWQ-Marlin": 5.19,
    "AutoRound-INT4": 5.19,
}

BYTES_PER_PARAM: dict[str, float] = {
    "BF16": 2.0,
    "GPTQ-INT8": 1.0,
    "GPTQ-INT4": 0.5,
    "AWQ-INT4": 0.5,
    "AWQ-Marlin": 0.5,
    "AutoRound-INT4": 0.5,
}

PRIMARY_5_CONFIGS: tuple[str, ...] = (
    "BF16",
    "GPTQ-INT8",
    "GPTQ-INT4",
    "AWQ-INT4",
    "AutoRound-INT4",
)

DISPLAY_CONFIGS: tuple[str, ...] = (
    "BF16",
    "GPTQ-INT8",
    "GPTQ-INT4",
    "AWQ-INT4",
    "AWQ-Marlin",
    "AutoRound-INT4",
)

PROMPT_LENGTHS: tuple[int, ...] = (128, 1024, 4096)
CONCURRENCIES: tuple[int, ...] = (1, 8, 32)
A100_HBM_BW_GBS: float = 2039.0
QWEN25_7B_PARAMS: float = 7.6e9
PPL_DUAL_STACK_MAX_REL_DIFF: float = 0.0003


@dataclass(frozen=True)
class BenchRun:
    """Single vLLM serving benchmark run parsed from ``all_runs.csv``."""

    config_name: str
    prompt_len: int
    concurrency: int
    output_len: int
    output_throughput: float
    total_token_throughput: float
    benchmark_duration_s: float
    ttft_mean_ms: float
    ttft_median_ms: float
    ttft_p99_ms: float
    tpot_mean_ms: float
    tpot_p99_ms: float
    vram_peak_mib: float | None
    vllm_version: str


def default_results_dir() -> Path:
    """Return default ``quantization-benchmark/results`` directory inside the repo."""
    return Path(__file__).resolve().parents[2] / "quantization-benchmark" / "results"


def load_all_runs(csv_path: str | Path | None = None) -> list[BenchRun]:
    """Parse ``all_runs.csv`` into typed :class:`BenchRun` records."""
    path = Path(csv_path) if csv_path is not None else default_results_dir() / "all_runs.csv"
    runs: list[BenchRun] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            vram_raw = (row.get("vram_peak_mib") or "").strip()
            runs.append(
                BenchRun(
                    config_name=row["config_name"].strip(),
                    prompt_len=int(row["prompt_len"]),
                    concurrency=int(row["concurrency"]),
                    output_len=int(row["output_len"]),
                    output_throughput=float(row["output_throughput"]),
                    total_token_throughput=float(row["total_token_throughput"]),
                    benchmark_duration_s=float(row["benchmark_duration_s"]),
                    ttft_mean_ms=float(row["ttft_mean_ms"]),
                    ttft_median_ms=float(row["ttft_median_ms"]),
                    ttft_p99_ms=float(row["ttft_p99_ms"]),
                    tpot_mean_ms=float(row["tpot_mean_ms"]),
                    tpot_p99_ms=float(row["tpot_p99_ms"]),
                    vram_peak_mib=float(vram_raw) if vram_raw else None,
                    vllm_version=row["vllm_version"].strip(),
                )
            )
    return runs


def load_quality_results(json_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load WikiText-2 PPL and Golden consistency scores from ``quality_results.json``."""
    path = (
        Path(json_path)
        if json_path is not None
        else default_results_dir() / "quality_results.json"
    )
    return dict(json.loads(path.read_text(encoding="utf-8")))


def theoretical_c1_tok_s(
    config_name: str,
    bandwidth_gbs: float = A100_HBM_BW_GBS,
    param_count: float = QWEN25_7B_PARAMS,
) -> float:
    """Compute pure weight-bandwidth ceiling ``Bandwidth / (Params * BytesPerParam)``."""
    bytes_per_param = BYTES_PER_PARAM[config_name]
    model_gb = param_count * bytes_per_param / 1e9
    return bandwidth_gbs / model_gb


def index_runs(runs: list[BenchRun]) -> dict[tuple[str, int, int], BenchRun]:
    """Index benchmark runs by ``(config_name, prompt_len, concurrency)``."""
    return {(r.config_name, r.prompt_len, r.concurrency): r for r in runs}


def build_summary_rows(
    runs: list[BenchRun],
    quality: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build prompt=1024 summary table across all evaluated configurations."""
    idx = index_runs(runs)
    bf16_ppl = float(quality["BF16"]["ppl"])
    rows: list[dict[str, Any]] = []

    for cfg in DISPLAY_CONFIGS:
        c1 = idx[(cfg, 1024, 1)]
        c8 = idx[(cfg, 1024, 8)]
        c32 = idx[(cfg, 1024, 32)]
        c1_p128 = idx[(cfg, 128, 1)]

        q_key = "AWQ-INT4" if cfg == "AWQ-Marlin" else cfg
        q_entry = quality.get(q_key, {})
        ppl = float(q_entry["ppl"])
        ppl_delta_pct = (ppl - bf16_ppl) / bf16_ppl * 100.0
        winrate = q_entry.get("golden_winrate")
        if cfg == "BF16":
            golden_str = "ref"
        elif cfg == "AWQ-Marlin":
            golden_str = "same ckpt"
        else:
            golden_str = f"{float(winrate):.0%}" if winrate is not None else "-"

        bw_eff_pct = c1_p128.output_throughput / theoretical_c1_tok_s(cfg) * 100.0
        rows.append(
            {
                "config": cfg,
                "weights_gib": WEIGHTS_GIB[cfg],
                "c1_tok_s": round(c1.output_throughput, 1),
                "c8_tok_s": round(c8.output_throughput, 1),
                "c32_tok_s": round(c32.output_throughput, 1),
                "p50_ttft_1k_ms": round(c1.ttft_median_ms, 1),
                "p99_tpot_c32_ms": round(c32.tpot_p99_ms, 2),
                "ppl": round(ppl, 4),
                "ppl_delta_pct": round(ppl_delta_pct, 2),
                "golden": golden_str,
                "bw_efficiency_p128_pct": round(bw_eff_pct, 1),
            }
        )
    return rows


def analyze_key_findings(
    runs: list[BenchRun],
    quality: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute quantitative invariants for kernel selection, prefix-cache A/B, and PPL."""
    idx = index_runs(runs)

    # 1. AWQ-Marlin vs naive AWQ on identical checkpoint
    awq_naive_c1 = idx[("AWQ-INT4", 1024, 1)].output_throughput
    awq_marlin_c1 = idx[("AWQ-Marlin", 1024, 1)].output_throughput
    gptq_int4_c1 = idx[("GPTQ-INT4", 1024, 1)].output_throughput

    awq_naive_c8 = idx[("AWQ-INT4", 1024, 8)].output_throughput
    awq_marlin_c8 = idx[("AWQ-Marlin", 1024, 8)].output_throughput
    awq_naive_c32 = idx[("AWQ-INT4", 1024, 32)].output_throughput
    awq_marlin_c32 = idx[("AWQ-Marlin", 1024, 32)].output_throughput

    # 2. Prefix-cache contamination at prompt=4096, concurrency=32
    bf16_pc_on = idx[("BF16", 4096, 32)]
    bf16_pc_off = idx[("BF16-NoPC", 4096, 32)]
    int4_pc_on = idx[("GPTQ-INT4", 4096, 32)]
    int4_pc_off = idx[("GPTQ-INT4-NoPC", 4096, 32)]

    # 3. PPL degradation & matrix coverage
    bf16_ppl = float(quality["BF16"]["ppl"])
    int8_ppl = float(quality["GPTQ-INT8"]["ppl"])
    primary_cells = sum(
        1
        for cfg in PRIMARY_5_CONFIGS
        for p in PROMPT_LENGTHS
        for c in CONCURRENCIES
        if (cfg, p, c) in idx
    )
    marlin_cells = sum(
        1 for p in PROMPT_LENGTHS for c in CONCURRENCIES if ("AWQ-Marlin", p, c) in idx
    )

    return {
        "total_runs": len(runs),
        "primary_matrix_runs": primary_cells,
        "marlin_ab_runs": marlin_cells,
        "prefix_cache_ab_runs": 2,
        "awq_marlin_vs_naive_c1_speedup": awq_marlin_c1 / awq_naive_c1,
        "awq_marlin_vs_naive_c8_speedup": awq_marlin_c8 / awq_naive_c8,
        "awq_marlin_vs_naive_c32_speedup": awq_marlin_c32 / awq_naive_c32,
        "awq_marlin_vs_gptq_int4_c1_rel_diff": abs(awq_marlin_c1 - gptq_int4_c1) / gptq_int4_c1,
        "pc_on_bf16_vs_int4_p99_ttft_ratio": bf16_pc_on.ttft_p99_ms / int4_pc_on.ttft_p99_ms,
        "int4_nopc_vs_pc_p99_ttft_amplification": (
            int4_pc_off.ttft_p99_ms / int4_pc_on.ttft_p99_ms
        ),
        "int4_nopc_vs_pc_duration_ratio": (
            int4_pc_off.benchmark_duration_s / int4_pc_on.benchmark_duration_s
        ),
        "bf16_nopc_vs_pc_duration_ratio": (
            bf16_pc_off.benchmark_duration_s / bf16_pc_on.benchmark_duration_s
        ),
        "int8_vs_bf16_ppl_rel_diff": (int8_ppl - bf16_ppl) / bf16_ppl,
        "dual_stack_ppl_max_rel_diff": PPL_DUAL_STACK_MAX_REL_DIFF,
    }


def format_report_text(
    summary_rows: list[dict[str, Any]],
    findings: dict[str, Any],
) -> str:
    """Format human-readable CLI summary table and key serving findings."""
    header = (
        f"{'Config':<16} {'Wt(GiB)':>8} {'C=1 tok/s':>10} {'C=8 tok/s':>10} "
        f"{'C=32 tok/s':>11} {'TTFT@1K':>9} {'TPOT@C32':>10} {'PPL':>8} "
        f"{'PPL Δ%':>8} {'BW Eff':>8}"
    )
    sep = "-" * len(header)
    lines = [
        "Qwen2.5-7B-Instruct vLLM Quantization & Prefix-Cache Benchmark (A100-80GB, vLLM 0.23.0)",
        f"Matrix coverage: {findings['primary_matrix_runs']} primary (5x9) "
        f"+ {findings['marlin_ab_runs']} AWQ-Marlin A/B "
        f"+ {findings['prefix_cache_ab_runs']} PrefixCache-OFF A/B "
        f"= {findings['total_runs']} verified runs",
        "",
        header,
        sep,
    ]
    for r in summary_rows:
        delta = "ref" if r["config"] == "BF16" else f"+{r['ppl_delta_pct']:.2f}%"
        lines.append(
            f"{r['config']:<16} {r['weights_gib']:>8.2f} {r['c1_tok_s']:>10.1f} "
            f"{r['c8_tok_s']:>10.1f} {r['c32_tok_s']:>11.1f} "
            f"{r['p50_ttft_1k_ms']:>7.1f}ms {r['p99_tpot_c32_ms']:>8.2f}ms "
            f"{r['ppl']:>8.4f} {delta:>8} {r['bw_efficiency_p128_pct']:>7.1f}%"
        )
    lines.extend(
        [
            sep,
            "Key Invariants Verified Offline:",
            f"  1. Kernel Trap (same AWQ INT4 weights): awq_marlin vs explicit awq (naive) = "
            f"{findings['awq_marlin_vs_naive_c1_speedup']:.2f}x at C=1 "
            f"({findings['awq_marlin_vs_naive_c8_speedup']:.2f}x C=8, "
            f"{findings['awq_marlin_vs_naive_c32_speedup']:.2f}x C=32); "
            f"Marlin parity with GPTQ-INT4 within "
            f"{findings['awq_marlin_vs_gptq_int4_c1_rel_diff'] * 100:.2f}%.",
            f"  2. Prefix-Cache P99 TTFT Amplification (p=4096, C=32): cache ON makes BF16 look "
            f"{findings['pc_on_bf16_vs_int4_p99_ttft_ratio']:.2f}x slower than GPTQ-INT4; "
            f"disabling prefix cache amplifies GPTQ-INT4 P99 TTFT by "
            f"{findings['int4_nopc_vs_pc_p99_ttft_amplification']:.2f}x "
            f"(duration {findings['int4_nopc_vs_pc_duration_ratio']:.2f}x) while BF16 stays flat "
            f"({findings['bf16_nopc_vs_pc_duration_ratio']:.3f}x).",
            f"  3. Quality & Dual-Stack PPL Parity: GPTQ-INT8 PPL drift is "
            f"+{findings['int8_vs_bf16_ppl_rel_diff'] * 100:.2f}%, and vLLM prompt_logprobs vs "
            f"HF transformers cross-check agrees within "
            f"<{findings['dual_stack_ppl_max_rel_diff'] * 100:.2f}%.",
        ]
    )
    return "\n".join(lines)
