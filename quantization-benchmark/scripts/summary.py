#!/usr/bin/env python3
"""Generate summary_table_full.csv from per-run JSONs or all_runs.csv without pandas."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
CKPT_DIR = Path(os.environ.get("CKPT_DIR", str(BASE_DIR / "checkpoints")))

CONFIGS = ("BF16", "GPTQ-INT8", "GPTQ-INT4", "AWQ-INT4", "AWQ-Marlin", "AutoRound-INT4")
CKPT_NAME = {
    "BF16": "Qwen2.5-7B-Instruct",
    "GPTQ-INT8": "Qwen2.5-7B-Instruct-GPTQ-Int8",
    "GPTQ-INT4": "Qwen2.5-7B-Instruct-GPTQ-Int4",
    "AWQ-INT4": "Qwen2.5-7B-Instruct-AWQ-Int4",
    "AWQ-Marlin": "Qwen2.5-7B-Instruct-AWQ-Int4",
    "AutoRound-INT4": "Qwen2.5-7B-Instruct-AutoRound-Int4",
}
DEFAULT_WEIGHTS_GIB = {
    "BF16": 14.2,
    "GPTQ-INT8": 8.3,
    "GPTQ-INT4": 5.2,
    "AWQ-INT4": 5.2,
    "AWQ-Marlin": 5.2,
    "AutoRound-INT4": 5.2,
}


def weights_gib(cfg: str) -> float:
    """Measure local safetensors footprint or return recorded Qwen2.5-7B checkpoint size."""
    ckpt = CKPT_DIR / CKPT_NAME[cfg]
    if not ckpt.exists():
        return DEFAULT_WEIGHTS_GIB[cfg]
    total = sum(f.stat().st_size for f in ckpt.glob("*.safetensors"))
    return round(total / 1024**3, 2) if total else DEFAULT_WEIGHTS_GIB[cfg]


def _load_records() -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for path in sorted(RESULTS_DIR.glob("*_p*_c*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "config_name" in data:
            recs.append(data)
    if recs:
        return recs

    csv_path = RESULTS_DIR / "all_runs.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            recs.append(
                {
                    "config_name": row["config_name"],
                    "prompt_len": int(row["prompt_len"]),
                    "concurrency": int(row["concurrency"]),
                    "output_throughput": float(row["output_throughput"]),
                    "ttft_median_ms": float(row["ttft_median_ms"]),
                    "tpot_p99_ms": float(row["tpot_p99_ms"]),
                    "vram_peak_mib": int(float(row["vram_peak_mib"]))
                    if row.get("vram_peak_mib")
                    else "",
                }
            )
    return recs


def main() -> None:
    recs = _load_records()
    quality_path = RESULTS_DIR / "quality_results.json"
    quality: dict[str, Any] = (
        json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    )

    fieldnames = [
        "Config",
        "Weights(GiB)",
        "PeakVRAM(MiB)",
        "C=1 tok/s",
        "C=8 tok/s",
        "C=32 tok/s",
        "C=1@p128 tok/s",
        "P50 TTFT@1K(ms)",
        "P99 TPOT@C32(ms)",
        "PPL",
        "Golden",
    ]
    rows: list[dict[str, Any]] = []
    for cfg in CONFIGS:
        cfg_recs = [r for r in recs if r["config_name"] == cfg]
        if not cfg_recs:
            continue
        p1k = {int(r["concurrency"]): r for r in cfg_recs if int(r["prompt_len"]) == 1024}
        p128_c1 = next(
            (r for r in cfg_recs if int(r["prompt_len"]) == 128 and int(r["concurrency"]) == 1),
            None,
        )
        row: dict[str, Any] = {
            "Config": cfg,
            "Weights(GiB)": weights_gib(cfg),
            "PeakVRAM(MiB)": p1k.get(1, {}).get("vram_peak_mib", ""),
        }
        for conc in (1, 8, 32):
            if conc in p1k:
                row[f"C={conc} tok/s"] = round(float(p1k[conc]["output_throughput"]), 1)
        if p128_c1 is not None:
            row["C=1@p128 tok/s"] = round(float(p128_c1["output_throughput"]), 1)
        if 1 in p1k:
            row["P50 TTFT@1K(ms)"] = round(float(p1k[1]["ttft_median_ms"]), 1)
        if 32 in p1k:
            row["P99 TPOT@C32(ms)"] = round(float(p1k[32]["tpot_p99_ms"]), 2)

        q_info = quality.get(cfg)
        if q_info:
            row["PPL"] = q_info.get("ppl", "")
            wr = q_info.get("golden_winrate")
            row["Golden"] = f"{float(wr):.0%}" if wr is not None else "ref"
        rows.append(row)

    out_csv = RESULTS_DIR / "summary_table_full.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(
            f"{r['Config']:<16} C=1:{r.get('C=1 tok/s', '-'):>6} "
            f"C=8:{r.get('C=8 tok/s', '-'):>7} C=32:{r.get('C=32 tok/s', '-'):>7} "
            f"PPL:{r.get('PPL', '-')}"
        )


if __name__ == "__main__":
    main()
