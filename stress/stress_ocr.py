"""Mixed-resolution ONNX Runtime BFCArena stress harness (1 GiB extreme OOM validation)."""

from __future__ import annotations

import glob
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("stress_ocr")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    img_dir = sys.argv[2] if len(sys.argv) > 2 else "/work/imgs"
    from menu_translate.ocr_paddle import run_ocr

    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    logger.info("Stress corpus: %d images x %d rounds = %d runs", len(imgs), rounds, len(imgs) * rounds)

    fails = 0
    t_all = time.time()
    for rnd in range(rounds):
        for i, path in enumerate(imgs):
            name = os.path.basename(path)
            t0 = time.time()
            try:
                blocks = run_ocr(path)
                logger.info(
                    "[r%d %d/%d] %s: %d blocks in %dms",
                    rnd,
                    i + 1,
                    len(imgs),
                    name,
                    len(blocks),
                    int((time.time() - t0) * 1000),
                )
            except Exception as exc:
                fails += 1
                logger.error(
                    "[r%d %d/%d] %s: OCR failure #%d: %s: %s",
                    rnd,
                    i + 1,
                    len(imgs),
                    name,
                    fails,
                    type(exc).__name__,
                    str(exc)[:300],
                )
    logger.info(
        "Stress test finished: %d runs, unhandled_failures=%d, elapsed=%.0fs",
        len(imgs) * rounds,
        fails,
        time.time() - t_all,
    )
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
