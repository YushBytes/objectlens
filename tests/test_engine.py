"""Engine tests. `real` tests run actual YOLO inference locally; the rest are pure logic or mocked."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import requests
import ultralytics

from objectlens import engine
from objectlens.engine import DetectionError

BUS = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"  # sample image shipped with ultralytics

DETS = [
    {"class": "person", "confidence": 0.9, "box": [0, 0, 10, 10]},
    {"class": "person", "confidence": 0.7, "box": [5, 5, 20, 20]},
    {"class": "dog", "confidence": 0.5, "box": [30, 30, 60, 60]},
]


# ---------- real local inference ----------

@pytest.fixture(scope="module")
def bus():
    return cv2.imread(str(BUS))


@pytest.mark.inference
def test_real_coco_inference(bus):
    r = engine.detect(bus, "coco", 0.4)
    assert r["width"] == 810 and r["height"] == 1080
    assert r["summary"]["per_class"].get("person", 0) >= 1
    for d in r["detections"]:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= 810 and 0 <= y1 < y2 <= 1080
        assert d["confidence"] >= 0.4
    assert r["timing"]["inference_ms"] > 0
    assert r["timing"]["total_ms"] >= r["timing"]["inference_ms"]
    assert r["timing"]["inference_includes_network"] is False


@pytest.mark.inference
def test_real_confidence_filtering(bus):
    low = engine.detect(bus, "coco", 0.1)["summary"]["total"]
    high = engine.detect(bus, "coco", 0.8)["summary"]["total"]
    assert low >= high


@pytest.mark.inference
def test_real_class_filter(bus):
    r = engine.detect(bus, "coco", 0.25, ["bus"])
    assert r["summary"]["per_class"] == {"bus": r["summary"]["total"]}
    assert all(d["class"] == "bus" for d in r["detections"])
    empty = engine.detect(bus, "coco", 0.25, [])
    assert empty["detections"] == [] and empty["summary"]["class_filter"] == []


@pytest.mark.inference
def test_real_coco_classes():
    names = engine.model_classes("coco")
    assert len(names) == 80 and "person" in names


@pytest.mark.inference
def test_unknown_class_rejected():
    with pytest.raises(DetectionError, match="not supported"):
        engine.validate_classes("coco", ["rock"])  # a gesture class is invalid for COCO


@pytest.mark.inference
def test_real_annotation_preserves_size(bus):
    r = engine.detect(bus, "coco", 0.4)
    out = engine.annotate(bus, r["detections"])
    assert out.shape == bus.shape
    assert not np.array_equal(out, bus)  # boxes were drawn
    png = engine.encode_image(out, "png")
    assert cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).shape == bus.shape


# ---------- pure logic ----------

def test_filter_none_vs_empty():
    assert engine.filter_detections(DETS, None) == DETS
    assert engine.filter_detections(DETS, []) == []
    assert [d["class"] for d in engine.filter_detections(DETS, ["dog"])] == ["dog"]


def test_summary():
    s = engine.summarize(DETS, "coco", 0.4, None)
    assert s["total"] == 3 and s["unique_classes"] == 2
    assert s["per_class"] == {"person": 2, "dog": 1}
    assert s["average_confidence"] == pytest.approx(0.7)
    assert s["model"] == "coco" and s["conf_threshold"] == 0.4 and s["class_filter"] is None
    assert engine.summarize([], "coco", 0.4, [])["average_confidence"] is None


@pytest.mark.parametrize("bad", ["abc", "0", "1", "1.5", "-0.2", "nan"])
def test_conf_validation(bad):
    with pytest.raises(DetectionError):
        engine.parse_conf(bad)


def test_conf_default_and_valid():
    assert engine.parse_conf(None) == engine.CONF_DEFAULT
    assert engine.parse_conf("0.25") == 0.25


def test_decode_rejects_garbage():
    with pytest.raises(DetectionError) as e:
        engine.decode_image(b"not an image")
    assert e.value.status == 415
    with pytest.raises(DetectionError):
        engine.decode_image(b"")


def test_decode_rejects_truncated_jpeg():
    data = BUS.read_bytes()[:200]
    with pytest.raises(DetectionError):
        engine.decode_image(data)


def test_unknown_model():
    with pytest.raises(DetectionError, match="Unknown model"):
        engine.get_model_info("nope")


@pytest.mark.inference
def test_missing_weights(monkeypatch):
    monkeypatch.setitem(engine.MODELS, "broken", {"label": "x", "kind": "yolo", "weights": "does-not-exist.pt", "description": ""})
    with pytest.raises(DetectionError) as e:
        engine.detect(np.zeros((32, 32, 3), np.uint8), "broken")
    assert e.value.status == 503


def test_fps_meter_counts_processed_frames():
    m = engine.FpsMeter(window=10)
    assert m.tick(0.0) is None
    for t in (0.5, 1.0, 1.5, 2.0):  # one frame every 0.5 s => 2 fps, regardless of inference time
        fps = m.tick(t)
    assert fps == pytest.approx(2.0)
    m2 = engine.FpsMeter(window=1.0)
    for t in (0, 0.1, 0.2, 5.0, 5.5):  # old frames fall out of the window
        fps = m2.tick(t)
    assert fps == pytest.approx(2.0)


# ---------- Roboflow (mocked: no network, no API usage) ----------

class FakeResp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


@pytest.fixture
def rf_env(monkeypatch):
    monkeypatch.setenv("ROBOFLOW_API_KEY", "test-key")
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "some-project/1")
    monkeypatch.delenv("ROBOFLOW_CLASSES", raising=False)


IMG = np.zeros((100, 200, 3), np.uint8)


def test_roboflow_missing_key(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "x/1")
    with pytest.raises(DetectionError, match="ROBOFLOW_API_KEY") as e:
        engine.detect(IMG, "gestures")
    assert e.value.status == 503


def test_roboflow_success_converts_centre_boxes(rf_env, monkeypatch):
    calls = {}

    def fake_post(url, params, data, headers, timeout):
        calls.update(url=url, params=params, headers=headers)
        return FakeResp(200, {"predictions": [
            {"x": 100, "y": 50, "width": 40, "height": 20, "confidence": 0.9, "class": "rock"},
            {"x": 10, "y": 10, "width": 4, "height": 4, "confidence": 0.2, "class": "paper"},
        ]})

    monkeypatch.setattr(engine.requests, "post", fake_post)
    r = engine.detect(IMG, "gestures", 0.5)
    assert calls["url"] == "https://serverless.roboflow.com/some-project/1"
    assert calls["params"]["confidence"] == 50
    assert "test-key" not in calls["url"] and "api_key" not in calls["params"]
    assert r["detections"] == [{"class": "rock", "confidence": 0.9, "box": [80.0, 40.0, 120.0, 60.0]}]
    assert r["timing"]["inference_includes_network"] is True


@pytest.mark.parametrize("status,code,msg", [
    (401, 502, "rejected the API key"), (403, 502, "rejected the API key"),
    (404, 502, "not found"), (429, 429, "rate limit"), (500, 502, "HTTP 500"),
])
def test_roboflow_http_errors(rf_env, monkeypatch, status, code, msg):
    monkeypatch.setattr(engine.requests, "post", lambda *a, **k: FakeResp(status))
    with pytest.raises(DetectionError, match=msg) as e:
        engine.detect(IMG, "gestures")
    assert e.value.status == code
    assert "test-key" not in e.value.message


@pytest.mark.parametrize("exc,code", [(requests.Timeout, 504), (requests.ConnectionError, 503)])
def test_roboflow_network_errors(rf_env, monkeypatch, exc, code):
    def boom(*a, **k):
        raise exc("boom test-key")
    monkeypatch.setattr(engine.requests, "post", boom)
    with pytest.raises(DetectionError) as e:
        engine.detect(IMG, "gestures")
    assert e.value.status == code and "test-key" not in e.value.message


def test_roboflow_bad_payload(rf_env, monkeypatch):
    monkeypatch.setattr(engine.requests, "post", lambda *a, **k: FakeResp(200, {"oops": []}))
    with pytest.raises(DetectionError, match="unexpected response"):
        engine.detect(IMG, "gestures")


def test_roboflow_class_validation_when_classes_configured(rf_env, monkeypatch):
    monkeypatch.setenv("ROBOFLOW_CLASSES", "rock,paper")
    assert engine.model_classes("gestures") == ["rock", "paper"]
    with pytest.raises(DetectionError):
        engine.validate_classes("gestures", ["person"])


# ---------- verified Roboflow response format (mocked; shape copied from a real 2026-12-23 response) ----------

REAL_SHAPE = {
    "inference_id": "x", "time": 0.066,
    "resolved_model": {"model_id": engine.ROBOFLOW_DEFAULT_MODEL},
    "image": {"width": 500, "height": 500},
    "predictions": [{"x": 253.0, "y": 221.5, "width": 340.0, "height": 295.0, "confidence": 0.876,
                     "class": " rock", "class_id": 3, "detection_id": "d"}],
}


def test_roboflow_default_model_and_server_time(monkeypatch):
    monkeypatch.setenv("ROBOFLOW_API_KEY", "test-key")
    monkeypatch.delenv("ROBOFLOW_MODEL_ID", raising=False)
    monkeypatch.delenv("ROBOFLOW_CLASSES", raising=False)
    seen = {}

    def fake_post(url, **kw):
        seen["url"] = url
        return FakeResp(200, REAL_SHAPE)

    monkeypatch.setattr(engine.requests, "post", fake_post)
    r = engine.detect(np.zeros((500, 500, 3), np.uint8), "gestures", 0.4, ["rock"])
    assert seen["url"].endswith(engine.ROBOFLOW_DEFAULT_MODEL)
    assert r["detections"] == [{"class": "rock", "confidence": 0.876, "box": [83.0, 74.0, 423.0, 369.0]}]
    assert r["summary"]["per_class"] == {"rock": 1}
    t = r["timing"]
    assert t["inference_ms"] == pytest.approx(66.0) and t["inference_includes_network"] is False
    assert t["hosted_roundtrip_ms"] >= 0 and t["total_ms"] >= t["hosted_roundtrip_ms"]
    out = engine.annotate(np.zeros((500, 500, 3), np.uint8), r["detections"])
    assert out.any()


def test_roboflow_default_classes_validated(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_MODEL_ID", raising=False)
    monkeypatch.delenv("ROBOFLOW_CLASSES", raising=False)
    assert engine.model_classes("gestures") == ["face", "paper", "peace-sign", "rock"]
    with pytest.raises(DetectionError):
        engine.validate_classes("gestures", ["person"])


def test_custom_roboflow_model_does_not_inherit_default_classes(monkeypatch):
    monkeypatch.setenv("ROBOFLOW_MODEL_ID", "other-project/2")
    monkeypatch.delenv("ROBOFLOW_CLASSES", raising=False)
    assert engine.model_classes("gestures") is None


# ---------- EXIF orientation (regression) ----------

import io  # noqa: E402

from PIL import Image  # noqa: E402  (installed with ultralytics)

STREET = Path(__file__).resolve().parent.parent / "samples" / "street_cc0.jpg"
# How to store pixels so that applying EXIF orientation `o` shows the upright image.
_STORE = {1: lambda im: im, 3: lambda im: im.transpose(Image.ROTATE_180),
          6: lambda im: im.transpose(Image.ROTATE_90), 8: lambda im: im.transpose(Image.ROTATE_270),
          2: lambda im: im.transpose(Image.FLIP_LEFT_RIGHT)}


def exif_jpeg(upright, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    _STORE[orientation](upright).save(buf, "JPEG", exif=exif.tobytes(), quality=95)
    return buf.getvalue()


@pytest.mark.parametrize("o", [1, 2, 3, 6, 8])
def test_decode_applies_exif_orientation(o):
    upright = Image.new("RGB", (300, 200), "white")
    upright.paste((255, 0, 0), (0, 0, 60, 40))  # red marker top-left of the upright image
    img = engine.decode_image(exif_jpeg(upright, o))
    assert img.shape[:2] == (200, 300)
    b, g, r = img[10, 10]
    assert r > 200 and g < 80 and b < 80, f"marker not top-left for orientation {o}"


@pytest.mark.inference
@pytest.mark.parametrize("o", [6, 8])
def test_real_exif_image_detects_like_upright(o):
    upright = Image.open(STREET).convert("RGB")
    ref = engine.detect(engine.decode_image(STREET.read_bytes()), "coco", 0.4)
    rot = engine.detect(engine.decode_image(exif_jpeg(upright, o)), "coco", 0.4)
    assert (rot["width"], rot["height"]) == (ref["width"], ref["height"]) == upright.size
    assert rot["summary"]["per_class"] == ref["summary"]["per_class"]
    for a, b in zip(sorted(ref["detections"], key=lambda d: d["box"]), sorted(rot["detections"], key=lambda d: d["box"])):
        assert a["class"] == b["class"] and max(abs(x - y) for x, y in zip(a["box"], b["box"])) < 12
