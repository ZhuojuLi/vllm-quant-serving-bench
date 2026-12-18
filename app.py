"""Flask HTTP server for asynchronous co-resident 20 GiB menu image translation."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from flask import Flask, Response, request, send_file

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
app.config["JSONIFY_MIMETYPE"] = "application/json; charset=utf-8"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
TASK_DIR = DATA_DIR / "tasks"

for _directory in (UPLOAD_DIR, OUTPUT_DIR, TASK_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


def json_response(data: dict[str, Any], status_code: int = 200) -> Response:
    """Return UTF-8 JSON response without ASCII escaping."""
    return Response(
        json.dumps(data, ensure_ascii=False, indent=2),
        status=status_code,
        mimetype="application/json; charset=utf-8",
    )


def sanitize_filename(filename: str) -> str:
    """Extract safe task identifier from uploaded filename."""
    base = os.path.basename(filename)
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    return re.sub(r"[^\w\-\.]", "_", base)


@app.route("/ready", methods=["GET"])
def ready() -> Response:
    """Report 200 True only after worker warmup completes."""
    try:
        from menu_translate.warmup import get_warmup_status

        status = get_warmup_status()
    except Exception as exc:
        logging.getLogger(__name__).error("Failed to query warmup status: %s", exc)
        return Response("False", status=503, mimetype="text/plain")
    if status.get("ready"):
        return Response("True", status=200, mimetype="text/plain")
    return Response("False", status=503, mimetype="text/plain")


@app.route("/menu_translate/upload", methods=["POST"])
def upload() -> Response:
    """Accept an uploaded image and enqueue an asynchronous translation task."""
    try:
        if "file" not in request.files:
            return json_response({"success": False, "message": "missing file field"}, 400)

        file_obj = request.files["file"]
        if file_obj.filename == "":
            return json_response({"success": False, "message": "empty file"}, 400)

        filename = request.form.get("filename", "")
        if not filename:
            return json_response({"success": False, "message": "missing filename"}, 400)

        task_id = sanitize_filename(filename)
        input_path = UPLOAD_DIR / f"{task_id}.jpg"

        from PIL import Image

        Image.open(file_obj.stream).convert("RGB").save(input_path, "JPEG", quality=95)

        output_path = OUTPUT_DIR / f"{task_id}_translated.jpg"
        now = int(time.time())
        task_data: dict[str, Any] = {
            "filename": task_id,
            "status": "processing",
            "progress": 0,
            "finished": False,
            "original_text": [],
            "translated_text": [],
            "input_path": str(input_path),
            "output_path": str(output_path),
            "error": "",
            "created_at": now,
            "updated_at": now,
        }

        from menu_translate.pipeline import run_pipeline_async
        from menu_translate.task_queue import enqueue
        from menu_translate.task_store import TaskStore

        store = TaskStore(str(TASK_DIR))
        store.save(task_id, task_data)
        enqueue(
            lambda: run_pipeline_async(task_id, str(input_path), str(output_path), store),
            task_label=task_id,
        )

        return json_response(
            {
                "success": True,
                "message": "upload accepted; translation enqueued",
                "filename": task_id,
            }
        )
    except Exception as exc:
        traceback.print_exc()
        return json_response({"success": False, "message": f"upload failed: {exc}"}, 500)


@app.route("/menu_translate/progress", methods=["GET"])
def progress() -> Response:
    """Query task execution progress and translated text pairs."""
    filename = request.args.get("filename", "")
    if not filename:
        return json_response({"success": False, "message": "missing filename"}, 400)

    task_id = sanitize_filename(filename)
    from menu_translate.task_store import TaskStore

    task = TaskStore(str(TASK_DIR)).get(task_id)
    if task is None:
        return json_response({"success": False, "message": f"task not found: {task_id}"}, 404)

    results: dict[str, Any] = {}
    if task.get("finished") and task.get("status") == "completed":
        results = {
            "original_text": task.get("original_text", []),
            "translated_text": task.get("translated_text", []),
        }

    return json_response(
        {
            "success": True,
            "filename": task_id,
            "status": task.get("status", "processing"),
            "progress": task.get("progress", 0),
            "finished": task.get("finished", False),
            "results": results,
            "error": task.get("error", ""),
        }
    )


@app.route("/menu_translate/download/<filename>", methods=["GET"])
def download(filename: str) -> Response:
    """Stream the rendered JPEG output once translation has completed."""
    task_id = sanitize_filename(filename)
    from menu_translate.task_store import TaskStore

    task = TaskStore(str(TASK_DIR)).get(task_id)
    if task is None:
        return json_response({"success": False, "message": f"task not found: {task_id}"}, 404)
    if task.get("status") != "completed":
        return json_response(
            {
                "success": False,
                "message": f"task not completed (status={task.get('status', 'unknown')})",
            },
            403,
        )

    output_path = str(task.get("output_path", ""))
    if not output_path or not Path(output_path).exists():
        return json_response({"success": False, "message": "rendered file missing"}, 404)

    return send_file(
        output_path,
        mimetype="image/jpg",
        as_attachment=False,
        download_name=f"{task_id}_translated.jpg",
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
