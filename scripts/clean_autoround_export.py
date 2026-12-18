#!/usr/bin/env python3
"""Remove AutoRound's duplicated source-checkpoint shard from a target-mt-7b export.

AutoRound 0.14.x may append ``model_extra_tensors.safetensors`` when the source
checkpoint uses ``model.language_model.*`` names and the converted text model
uses ``model.*`` names. The primary quantized shards already contain the
converted weights; the extra shard is an unquantized duplicate BF16 copy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def clean_autoround_dir(model_dir: Path, apply: bool = False) -> dict[str, int | float | bool]:
    """Inspect or remove duplicate ``model_extra_tensors.safetensors`` from *model_dir*."""
    index_path = model_dir / "model.safetensors.index.json"
    extra_path = model_dir / "model_extra_tensors.safetensors"
    if not index_path.exists() or not extra_path.exists():
        raise FileNotFoundError("expected AutoRound index and extra tensor shard")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    extra_keys = [k for k, v in weight_map.items() if v == extra_path.name]
    size_gb = extra_path.stat().st_size / 1e9
    print(f"extra shard: {size_gb:.3f} GB")
    print(f"indexed extra tensors: {len(extra_keys)}")

    if not apply:
        print("dry-run: pass --apply to remove the duplicate shard")
        return {"extra_tensors": len(extra_keys), "size_gb": size_gb, "removed": False}

    index["weight_map"] = {k: v for k, v in weight_map.items() if v != extra_path.name}
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    extra_path.unlink()
    print(f"removed {extra_path}")
    return {"extra_tensors": len(extra_keys), "size_gb": size_gb, "removed": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    clean_autoround_dir(args.model_dir, apply=args.apply)


if __name__ == "__main__":
    main()
