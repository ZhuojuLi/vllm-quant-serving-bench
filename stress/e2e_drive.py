"""Serial HTTP E2E stress driver uploading a folder of menu images and polling completion."""

from __future__ import annotations

import glob
import os
import sys
import time


def run_e2e_drive(base_url: str, img_dir: str, limit: int = 20) -> int:
    """Upload up to *limit* images sequentially against *base_url* and return exit code."""
    import requests

    imgs = sorted(
        glob.glob(os.path.join(img_dir, "*.jpg"))
        + glob.glob(os.path.join(img_dir, "*.png"))
    )[:limit]
    print(f"E2E stress run: {len(imgs)} images -> {base_url}")

    fails = 0
    for i, path in enumerate(imgs):
        name = os.path.basename(path)
        t0 = time.time()
        try:
            with open(path, "rb") as handle:
                resp = requests.post(
                    f"{base_url}/menu_translate/upload",
                    files={"file": handle},
                    data={"filename": name},
                    timeout=30,
                )
            if resp.status_code != 200:
                raise RuntimeError(f"upload HTTP {resp.status_code}")

            deadline = time.time() + 180
            status = "timeout"
            while time.time() < deadline:
                prog = requests.get(
                    f"{base_url}/menu_translate/progress",
                    params={"filename": name},
                    timeout=10,
                ).json()
                if prog.get("finished"):
                    status = str(prog.get("status", "?"))
                    break
                time.sleep(1)

            dt = time.time() - t0
            if status != "completed":
                fails += 1
            print(f"[{i + 1}/{len(imgs)}] {name}: {status} {dt:.1f}s", flush=True)
        except Exception as exc:
            fails += 1
            print(f"[{i + 1}/{len(imgs)}] {name}: error {exc}", flush=True)

    print(f"E2E complete: {len(imgs)} images, failed={fails}")
    return 1 if fails else 0


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python stress/e2e_drive.py <http://host:port> <img_dir> [limit]")
        sys.exit(2)
    base = sys.argv[1]
    img_dir = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    sys.exit(run_e2e_drive(base, img_dir, limit))


if __name__ == "__main__":
    main()
