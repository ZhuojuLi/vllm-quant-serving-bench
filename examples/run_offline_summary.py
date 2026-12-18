#!/usr/bin/env python3
"""Offline pure-CPU analyzer for the 5-config x 9-workload vLLM quantization benchmark.

Parses ``quantization-benchmark/results/{all_runs.csv,quality_results.json}`` in < 0.1s
without requiring a GPU, pandas, or vLLM installation, and prints the verified serving
summary table plus kernel-selection and prefix-cache invariants.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from menu_translate.quant_bench_analysis import (  # noqa: E402
    analyze_key_findings,
    build_summary_rows,
    default_results_dir,
    format_report_text,
    load_all_runs,
    load_quality_results,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_results_dir(),
        help="Path to quantization-benchmark/results directory",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of formatted ASCII table",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    runs = load_all_runs(args.results_dir / "all_runs.csv")
    quality = load_quality_results(args.results_dir / "quality_results.json")
    summary_rows = build_summary_rows(runs, quality)
    findings = analyze_key_findings(runs, quality)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if args.json:
        print(
            json.dumps(
                {
                    "summary": summary_rows,
                    "findings": findings,
                    "elapsed_ms": round(elapsed_ms, 2),
                },
                indent=2,
            )
        )
    else:
        print(format_report_text(summary_rows, findings))
        print(f"\nParsed {len(runs)} runs on pure CPU in {elapsed_ms:.1f} ms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
