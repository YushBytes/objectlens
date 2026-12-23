"""ObjectLens Flask backend."""
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # before importing the engine so env overrides apply

from flask import Flask, jsonify, render_template, request, send_file  # noqa: E402
from io import BytesIO  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from objectlens import engine  # noqa: E402
from objectlens.engine import DetectionError  # noqa: E402

MAX_UPLOAD_MB = 10

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
logging.basicConfig(level=logging.INFO)

_sessions = {}  # webcam session id -> (FpsMeter, last_seen)
_sessions_lock = threading.Lock()
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@app.errorhandler(DetectionError)
def _detection_error(e):
    return jsonify(error=e.message), e.status


@app.errorhandler(413)
def _too_large(_):
    return jsonify(error=f"Upload too large. Maximum size is {MAX_UPLOAD_MB} MB."), 413


@app.errorhandler(Exception)
def _unexpected(e):
    if isinstance(e, HTTPException):
        return jsonify(error=e.description), e.code
    app.logger.exception("Unhandled error")  # stack trace stays in the server log only
    return jsonify(error="Unexpected server error."), 500


def _read_request():
    """Common parsing for image + options. Returns (img, model, conf, classes, filename)."""
    f = request.files.get("image")
    if f is None:
        raise DetectionError("Missing 'image' file field.")
    model = request.form.get("model", "coco")
    engine.get_model_info(model)
    conf = engine.parse_conf(request.form.get("conf"))
    raw = request.form.get("classes")
    if raw is None or raw == "":
        classes = None  # unrestricted
    else:
        try:
            classes = json.loads(raw)
        except ValueError:
            raise DetectionError("'classes' must be a JSON list, e.g. [\"person\", \"dog\"].")
    img = engine.decode_image(f.read())
    return img, model, conf, classes, f.filename or "image"


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", loaded_models=sorted(engine._models))


@app.get("/api/models")
def models():
    out = []
    for key, info in engine.MODELS.items():
        item = {"id": key, "label": info["label"], "kind": info["kind"], "description": info["description"]}
        if info["kind"] == "roboflow":
            item["available"] = bool(os.getenv("ROBOFLOW_API_KEY") and os.getenv("ROBOFLOW_MODEL_ID"))
        else:
            item["available"] = True  # weights are downloaded on first use
        out.append(item)
    return jsonify(models=out)


@app.get("/api/models/<key>/classes")
def classes(key):
    names = engine.model_classes(key)
    return jsonify(model=key, classes=names, count=len(names) if names is not None else None)


@app.get("/api/config")
def config():
    return jsonify(
        conf_default=engine.CONF_DEFAULT, conf_min=engine.CONF_MIN, conf_max=engine.CONF_MAX,
        max_upload_mb=MAX_UPLOAD_MB, max_side=engine.MAX_SIDE,
        default_model="coco", annotated_formats=["png", "jpg"],
    )


@app.post("/api/detect")
def detect():
    img, model, conf, classes, _ = _read_request()
    return jsonify(engine.detect(img, model, conf, classes))


@app.post("/api/detect/annotated")
def detect_annotated():
    fmt = request.args.get("format", "png").lower()
    if fmt not in ("png", "jpg"):
        raise DetectionError("format must be 'png' or 'jpg'.")
    img, model, conf, classes, filename = _read_request()
    result = engine.detect(img, model, conf, classes)
    data = engine.encode_image(engine.annotate(img, result["detections"]), fmt)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem)[:40] or "image"
    resp = send_file(BytesIO(data), mimetype=f"image/{'jpeg' if fmt == 'jpg' else 'png'}",
                     as_attachment=True, download_name=f"objectlens_{stem}_{model}.{fmt}")
    resp.headers["X-Detections"] = str(result["summary"]["total"])
    resp.headers["X-Inference-Ms"] = str(result["timing"]["inference_ms"])
    return resp


@app.post("/api/frame")
def frame():
    """Webcam frame: same as /api/detect plus server-side processed FPS for the session."""
    session = request.form.get("session", "")
    if not SESSION_RE.match(session):
        raise DetectionError("Missing or invalid 'session' id (1-64 letters, digits, - or _).")
    img, model, conf, classes, _ = _read_request()
    result = engine.detect(img, model, conf, classes)
    now = time.perf_counter()
    with _sessions_lock:
        for sid in [s for s, (_, seen) in _sessions.items() if now - seen > 60]:
            del _sessions[sid]  # forget idle sessions
        meter = _sessions[session][0] if session in _sessions else engine.FpsMeter()
        _sessions[session] = (meter, now)
        result["timing"]["processed_fps"] = meter.tick(now)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 8765)), debug=False, threaded=True)
