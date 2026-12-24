"""ObjectLens detection engine: model registry, inference, filtering, summaries, annotation."""
import base64
import hashlib
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import requests

from objectlens.training import GESTURE_IOU, TRAIN_CONFIG

log = logging.getLogger("objectlens")

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"

MODELS = {
    "coco": {
        "label": "Common objects",
        "kind": "yolo",
        "weights": os.getenv("OBJECTLENS_COCO_WEIGHTS", "yolo26n.pt"),
        "description": "YOLO26 nano pretrained on COCO (80 classes). Runs locally.",
        "name": "YOLO26n",
        "task": "Object detection (COCO)",
        "execution": "local",
        "tradeoff": "Fastest model. Recommended for live camera on a CPU.",
        "limitations": "Only the 80 COCO categories.",
        "attribution": "Ultralytics YOLO26, pretrained weights (AGPL-3.0).",
    },
    "open": {
        "label": "Open vocabulary",
        "kind": "yolo",
        "weights": os.getenv("OBJECTLENS_OPEN_WEIGHTS", "yoloe-11s-seg-pf.pt"),
        "description": "YOLOE-11 small, prompt-free (built-in large vocabulary). Runs locally.",
        "name": "YOLOE-11s prompt-free",
        "task": "Open-vocabulary object detection",
        "execution": "local",
        "tradeoff": "Much larger vocabulary but roughly 4x slower than YOLO26n. Best for still images.",
        "limitations": "Fine-grained labels can be inconsistent or overlap (e.g. 'footwear' and 'leather shoe').",
        "attribution": "Ultralytics YOLOE, pretrained prompt-free weights (AGPL-3.0).",
    },
    "gestures": {
        "label": "Hand gestures",
        "kind": "roboflow",
        "description": "Custom-trained YOLO26s gesture detector hosted on Roboflow "
                       "(public Universe project, CC BY 4.0). Needs ROBOFLOW_API_KEY in .env.",
        "name": "Rock-paper-scissors YOLO26s (Roboflow)",
        "task": "Hand gesture detection",
        "execution": "hosted",
        "tradeoff": "Images are sent to Roboflow. About 1-2 s per request including network; uses API credits.",
        "limitations": "Trained by a third party, not by ObjectLens. In a small ObjectLens check "
                       "(4 photos) it found rock but missed peace-sign and labelled paper as rock.",
        "attribution": "Model and dataset: 'rockpaperscissors' by madhurrs-workspace on Roboflow Universe "
                       "(CC BY 4.0).",
    },
}

CUSTOM_GESTURE_CLASSES = ("face", "paper", "peace-sign", "rock")
CUSTOM_GESTURE_WEIGHTS = os.getenv("OBJECTLENS_GESTURE_WEIGHTS", "objectlens-gestures.pt")

# Keep the existing hosted model ID and only add the local model when installed.
if (WEIGHTS_DIR / CUSTOM_GESTURE_WEIGHTS).is_file() or os.getenv("OBJECTLENS_GESTURE_WEIGHTS"):
    MODELS["gestures-local"] = {
        "label": "Hand gestures (local)",
        "kind": "yolo",
        "weights": CUSTOM_GESTURE_WEIGHTS,
        "description": "ObjectLens YOLO26n fine-tuned for hand gestures and faces.",
        "name": "ObjectLens gesture detector",
        "task": "Hand gesture and face detection",
        "execution": "local",
        "tradeoff": "Processes images and camera frames on this computer.",
        "limitations": "Four classes: face, paper, peace-sign, and rock.",
        "attribution": "Fine-tuned from Ultralytics YOLO26n on the CC BY 4.0 rockpaperscissors dataset.",
    }

CONF_MIN, CONF_MAX, CONF_DEFAULT = 0.01, 0.99, 0.40
MAX_SIDE = 8000  # reject absurd dimensions (decompression bombs)
ROBOFLOW_URL = "https://serverless.roboflow.com/{model_id}"
# Verified 2026-12-23 via the Roboflow API: object-detection project, CC BY 4.0, 1,203 images.
ROBOFLOW_DEFAULT_MODEL = "madhurrs-workspace/rockpaperscissors-szdkh-ipbu8-1-yolo26s-t1"
ROBOFLOW_DEFAULT_CLASSES = "face,paper,peace-sign,rock"
ROBOFLOW_TIMEOUT = 15


class DetectionError(Exception):
    """Error safe to show to the client. `status` maps to the HTTP status code."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


# ---------- input validation ----------

def parse_conf(value):
    if value is None or value == "":
        return CONF_DEFAULT
    try:
        conf = float(value)
    except (TypeError, ValueError):
        raise DetectionError("Confidence threshold must be a number.") from None
    if not (CONF_MIN <= conf <= CONF_MAX):  # also rejects NaN
        raise DetectionError(f"Confidence threshold must be between {CONF_MIN} and {CONF_MAX}.")
    return conf


def decode_image(data):
    if not data:
        raise DetectionError("No image data received.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise DetectionError("Unsupported or corrupted image. Use JPEG, PNG, WebP or BMP.", 415)
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        raise DetectionError(f"Image is too large ({w}x{h}). Maximum side is {MAX_SIDE}px.", 413)
    return img


def get_model_info(key):
    if key not in MODELS:
        raise DetectionError(f"Unknown model '{key}'. Available: {', '.join(MODELS)}.")
    return MODELS[key]


# ---------- local YOLO models ----------

_models = {}
_model_lock = threading.Lock()  # guards loading and predict (ultralytics models are not thread-safe)
# Flask serves each request on a new thread; running every predict on one long-lived thread lets
# PyTorch reuse its OpenMP worker pool instead of rebuilding it per request (measured ~68 -> ~50 ms).
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="objectlens-inference")


def _load_yolo(key):
    if key in _models:
        return _models[key]
    weights = MODELS[key]["weights"]
    local = WEIGHTS_DIR / weights
    try:
        from ultralytics import YOLO
        WEIGHTS_DIR.mkdir(exist_ok=True)
        # Official weight names are auto-downloaded by ultralytics into weights/ on first use.
        if key == "gestures-local" and not local.is_file():
            raise FileNotFoundError(local)
        model = YOLO(str(local))
        if key == "gestures-local" and tuple(model.names[i] for i in sorted(model.names)) != CUSTOM_GESTURE_CLASSES:
            raise DetectionError("Local gesture weights have an unexpected class mapping.", 503)
    except DetectionError:
        raise
    except FileNotFoundError:
        raise DetectionError(f"Model weights '{weights}' not found and could not be downloaded.", 503) from None
    except Exception:
        log.exception("Failed to load model %s", key)
        raise DetectionError(f"Model '{key}' could not be loaded. Check weights and network access.", 503) from None
    _models[key] = model
    return model


def _detect_yolo(key, img, conf):
    with _model_lock:
        model = _load_yolo(key)
        t0 = time.perf_counter()
        try:
            options = {}
            if key == "gestures-local":
                options = {"imgsz": TRAIN_CONFIG["imgsz"], "end2end": False, "iou": GESTURE_IOU}
            result = _worker.submit(model.predict, img, conf=conf, verbose=False, **options).result()[0]
        except Exception:
            log.exception("Inference failed for %s", key)
            raise DetectionError("Inference failed unexpectedly.", 500) from None
        inference_ms = (time.perf_counter() - t0) * 1000
    names = result.names
    dets = []
    if result.boxes is not None:
        for (x1, y1, x2, y2), c, cls in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            dets.append({"class": names[int(cls)], "confidence": round(c, 4),
                         "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]})
    return dets, inference_ms


# ---------- Roboflow hosted model ----------

def _roboflow_config():
    key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    model_id = os.getenv("ROBOFLOW_MODEL_ID", "").strip().strip("/") or ROBOFLOW_DEFAULT_MODEL
    if not key:
        raise DetectionError("Hand gesture model is not configured: ROBOFLOW_API_KEY is missing in .env.", 503)
    return key, model_id


def _detect_roboflow(img, conf):
    api_key, model_id = _roboflow_config()
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise DetectionError("Could not encode image for the hosted model.", 500)
    t0 = time.perf_counter()
    try:
        # Documented legacy serverless API: raw base64 body, confidence on a 0-100 scale.
        # Key goes in the Authorization header so it never appears in URLs or logs.
        resp = requests.post(
            ROBOFLOW_URL.format(model_id=model_id),
            params={"confidence": round(conf * 100), "format": "json"},
            data=base64.b64encode(buf.tobytes()),
            headers={"Content-Type": "application/x-www-form-urlencoded",
                     "Authorization": f"Bearer {api_key}"},
            timeout=ROBOFLOW_TIMEOUT,
        )
    except requests.Timeout:
        raise DetectionError("The hosted gesture model timed out. Try again.", 504) from None
    except requests.RequestException:
        raise DetectionError("Could not reach the hosted gesture model. Check your internet connection.", 503) from None
    roundtrip_ms = (time.perf_counter() - t0) * 1000

    if resp.status_code in (401, 403):
        raise DetectionError("Roboflow rejected the API key or the key has no access to this model.", 502)
    if resp.status_code == 404:
        raise DetectionError("Roboflow model not found. Check ROBOFLOW_MODEL_ID.", 502)
    if resp.status_code == 429:
        raise DetectionError("Roboflow rate limit reached. Wait a moment and try again.", 429)
    if resp.status_code != 200:
        log.warning("Roboflow returned HTTP %s", resp.status_code)
        raise DetectionError(f"The hosted gesture model returned an error (HTTP {resp.status_code}).", 502)
    try:
        body = resp.json()
        dets = []
        for p in body["predictions"]:  # x, y are box centres per Roboflow docs
            x, y, w, h = float(p["x"]), float(p["y"]), float(p["width"]), float(p["height"])
            c = float(p["confidence"])
            if c < conf:
                continue
            dets.append({"class": str(p["class"]).strip(), "confidence": round(c, 4),
                         "box": [round(x - w / 2, 1), round(y - h / 2, 1), round(x + w / 2, 1), round(y + h / 2, 1)]})
        # "time" is Roboflow's server-side inference time in seconds (observed in real responses).
        server_s = body.get("time")
        server_ms = float(server_s) * 1000 if isinstance(server_s, (int, float)) else None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise DetectionError("The hosted gesture model returned an unexpected response.", 502) from None
    return dets, server_ms, roundtrip_ms


# ---------- classes and filtering ----------

def model_classes(key):
    """Actual class names of a model, or None when the model does not expose them."""
    info = get_model_info(key)
    if info["kind"] == "yolo":
        with _model_lock:
            names = _load_yolo(key).names
        return [names[i] for i in sorted(names)]
    # The inference API does not list classes; default matches the verified project.
    env = os.getenv("ROBOFLOW_CLASSES", "").strip()
    if not env and os.getenv("ROBOFLOW_MODEL_ID", "").strip().strip("/") in ("", ROBOFLOW_DEFAULT_MODEL):
        env = ROBOFLOW_DEFAULT_CLASSES
    return [c.strip() for c in env.split(",") if c.strip()] or None


def validate_classes(key, classes):
    """None = unrestricted. [] = explicit empty selection (no detections). Otherwise must be known."""
    if classes is None:
        return None
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise DetectionError("'classes' must be a list of class names.")
    known = model_classes(key)
    if known is not None:
        unknown = sorted(set(classes) - set(known))
        if unknown:
            shown = ", ".join(unknown[:5]) + ("…" if len(unknown) > 5 else "")
            raise DetectionError(f"Class(es) not supported by model '{key}': {shown}.")
    return list(dict.fromkeys(classes))


def filter_detections(dets, classes):
    if classes is None:
        return dets
    allowed = set(classes)
    return [d for d in dets if d["class"] in allowed]


def summarize(dets, model, conf, classes):
    per_class = {}
    for d in dets:
        per_class[d["class"]] = per_class.get(d["class"], 0) + 1
    confs = [d["confidence"] for d in dets]
    return {
        "total": len(dets),
        "unique_classes": len(per_class),
        "per_class": dict(sorted(per_class.items(), key=lambda kv: (-kv[1], kv[0]))),
        "confidences": confs,
        "average_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "model": model,
        "conf_threshold": conf,
        "class_filter": classes,  # None = all classes
    }


# ---------- main entry point ----------

def detect(img, model="coco", conf=CONF_DEFAULT, classes=None):
    """Run detection on a BGR image. Returns the shared result format for every backend."""
    t0 = time.perf_counter()
    info = get_model_info(model)
    classes = validate_classes(model, classes)
    timing = {}
    if info["kind"] == "yolo":
        dets, model_ms = _detect_yolo(model, img, conf)
        timing.update(inference_ms=round(model_ms, 1), inference_includes_network=False)
    else:
        dets, server_ms, roundtrip_ms = _detect_roboflow(img, conf)
        # Prefer Roboflow's reported model time; fall back to the round trip (flagged) if absent.
        timing.update(inference_ms=round(server_ms if server_ms is not None else roundtrip_ms, 1),
                      inference_includes_network=server_ms is None,
                      hosted_roundtrip_ms=round(roundtrip_ms, 1))
    dets = filter_detections(dets, classes)
    h, w = img.shape[:2]
    timing["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "model": model,
        "width": w,
        "height": h,
        "detections": dets,
        "summary": summarize(dets, model, conf, classes),
        "timing": timing,
    }


# ---------- annotation ----------

def _color(name):
    h = hashlib.md5(name.encode()).digest()
    return (60 + h[0] % 180, 60 + h[1] % 180, 60 + h[2] % 180)


def annotate(img, dets):
    """Draw boxes, labels and confidences on a copy of the image at its original size."""
    out = img.copy()
    scale = max(out.shape[:2]) / 1000
    thick = max(1, round(2 * scale))
    font_scale = max(0.4, 0.6 * scale)
    for d in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        color = _color(d["class"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = f"{d['class']} {d['confidence']:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = y1 - th - base - 4 if y1 - th - base - 4 >= 0 else y1
        cv2.rectangle(out, (x1, ty), (x1 + tw + 6, ty + th + base + 4), color, -1)
        cv2.putText(out, label, (x1 + 3, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


MAX_ANNOTATE_DETECTIONS = 1000


def validate_detections(dets):
    """Validate client-supplied detections (from an earlier /api/detect result) before drawing them."""
    if not isinstance(dets, list) or len(dets) > MAX_ANNOTATE_DETECTIONS:
        raise DetectionError(f"'detections' must be a list of at most {MAX_ANNOTATE_DETECTIONS} items.")
    out = []
    for d in dets:
        try:
            cls, c, box = d["class"], float(d["confidence"]), [float(v) for v in d["box"]]
        except (TypeError, KeyError, ValueError):
            raise DetectionError("Each detection needs 'class', 'confidence' and a 4-number 'box'.") from None
        if not isinstance(cls, str) or not cls or len(cls) > 100 or len(box) != 4 \
                or not 0 <= c <= 1 or not all(np.isfinite(box)):
            raise DetectionError("Invalid detection values.")
        out.append({"class": cls, "confidence": c, "box": box})
    return out


def encode_image(img, fmt="png"):
    ok, buf = cv2.imencode("." + fmt, img)
    if not ok:
        raise DetectionError("Could not encode the annotated image.", 500)
    return buf.tobytes()


# ---------- FPS for continuous inference ----------

class FpsMeter:
    """Frames actually processed per second over a sliding window (not 1/inference time)."""

    def __init__(self, window=3.0):
        self.window = window
        self.times = deque()

    def tick(self, now=None):
        now = time.perf_counter() if now is None else now
        self.times.append(now)
        while now - self.times[0] > self.window:
            self.times.popleft()
        if len(self.times) < 2:
            return None
        return round((len(self.times) - 1) / (self.times[-1] - self.times[0]), 2)
