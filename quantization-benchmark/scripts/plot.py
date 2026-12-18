#!/usr/bin/env python3
"""Plot throughput vs concurrency, TTFT vs prompt length, and roofline kernel efficiency."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"

CONFIGS = ("BF16", "GPTQ-INT8", "GPTQ-INT4", "AWQ-INT4", "AWQ-Marlin", "AutoRound-INT4")
COLORS = ("#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#F06292", "#9C27B0")
MARKERS = ("o", "s", "^", "D", "d", "v")

A100_BW_GBS = 2039.0
PARAM_COUNT = 7.6e9
THEORY: dict[str, float] = {
    "BF16": A100_BW_GBS / (PARAM_COUNT * 2.0 / 1e9),
    "GPTQ-INT8": A100_BW_GBS / (PARAM_COUNT * 1.0 / 1e9),
    "GPTQ-INT4": A100_BW_GBS / (PARAM_COUNT * 0.5 / 1e9),
    "AWQ-INT4": A100_BW_GBS / (PARAM_COUNT * 0.5 / 1e9),
    "AWQ-Marlin": A100_BW_GBS / (PARAM_COUNT * 0.5 / 1e9),
    "AutoRound-INT4": A100_BW_GBS / (PARAM_COUNT * 0.5 / 1e9),
}


def load_results() -> list[dict[str, Any]]:
    """Load benchmark records from per-run JSONs or ``all_runs.csv``."""
    recs: list[dict[str, Any]] = []
    for path in sorted(RESULTS_DIR.glob("*_p*_c*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "config_name" in data:
                recs.append(data)
        except (OSError, ValueError):
            continue
    if recs:
        return recs

    with (RESULTS_DIR / "all_runs.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            recs.append(
                {
                    "config_name": row["config_name"],
                    "prompt_len": int(row["prompt_len"]),
                    "concurrency": int(row["concurrency"]),
                    "output_throughput": float(row["output_throughput"]),
                    "ttft_mean_ms": float(row["ttft_mean_ms"]),
                }
            )
    return recs


def main() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    FIG_DIR.mkdir(exist_ok=True)
    recs = load_results()

    # Figure 1: Decode throughput vs concurrency (prompt=1024)
    _fig, ax = plt.subplots(figsize=(9, 6))
    for i, cfg in enumerate(CONFIGS):
        pts = sorted(
            (r for r in recs if r["config_name"] == cfg and int(r["prompt_len"]) == 1024),
            key=lambda r: int(r["concurrency"]),
        )
        if pts:
            ax.plot(
                [int(r["concurrency"]) for r in pts],
                [float(r["output_throughput"]) for r in pts],
                color=COLORS[i],
                marker=MARKERS[i],
                label=cfg,
                linewidth=2,
            )
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Output Tokens/s")
    ax.set_title("Decode Throughput vs Concurrency (prompt=1024, output=256)")
    ax.set_xticks([1, 8, 32])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_throughput_vs_concurrency.png", dpi=150)
    plt.close()

    # Figure 2: TTFT vs prompt length (concurrency=1)
    _fig, ax = plt.subplots(figsize=(9, 6))
    for i, cfg in enumerate(CONFIGS):
        pts = sorted(
            (r for r in recs if r["config_name"] == cfg and int(r["concurrency"]) == 1),
            key=lambda r: int(r["prompt_len"]),
        )
        if pts:
            ax.plot(
                [int(r["prompt_len"]) for r in pts],
                [float(r["ttft_mean_ms"]) for r in pts],
                color=COLORS[i],
                marker=MARKERS[i],
                label=cfg,
                linewidth=2,
            )
    ax.set_xlabel("Prompt Length (tokens)")
    ax.set_ylabel("Mean TTFT (ms)")
    ax.set_title("TTFT vs Prompt Length (concurrency=1, output=256)")
    ax.set_xticks([128, 1024, 4096])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_ttft_vs_prompt_len.png", dpi=150)
    plt.close()

    # Figure 3: Bandwidth ceiling vs measured batch=1 throughput
    cfgs, theory, actual, eff = [], [], [], []
    for cfg in CONFIGS:
        hit = next(
            (
                r
                for r in recs
                if r["config_name"] == cfg
                and int(r["concurrency"]) == 1
                and int(r["prompt_len"]) == 128
            ),
            None,
        )
        if hit is not None:
            val = float(hit["output_throughput"])
            cfgs.append(cfg)
            theory.append(THEORY[cfg])
            actual.append(val)
            eff.append(val / THEORY[cfg] * 100.0)

    x_pos = np.arange(len(cfgs))
    bar_w = 0.35
    _fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x_pos - bar_w / 2, theory, bar_w, label="Bandwidth Ceiling", color="#90CAF9")
    ax.bar(x_pos + bar_w / 2, actual, bar_w, label="Measured", color="#1976D2")
    for xi, act, ef in zip(x_pos, actual, eff, strict=False):
        ax.text(xi + bar_w / 2, act * 1.02, f"{ef:.0f}%", ha="center", va="bottom", color="#E53935")
    ax.set_ylabel("Tokens/s")
    ax.set_title("Bandwidth Ceiling vs Measured (C=1, prompt=128) — Kernel Efficiency %")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cfgs, rotation=15)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_theory_vs_actual.png", dpi=150)
    plt.close()

    print("Saved fig1..fig3 to", FIG_DIR)


if __name__ == "__main__":
    main()
