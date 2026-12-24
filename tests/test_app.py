"""Flask endpoint tests. Detection endpoints use real local COCO inference; Roboflow is never called."""
import io
import json
from pathlib import Path

import pytest
import ultralytics

import app as app_module

BUS = (Path(ultralytics.__file__).parent / "assets" / "bus.jpg").read_bytes()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    return app_module.app.test_client()


def post(client, url, data=BUS, **form):
    form["image"] = (io.BytesIO(data), "bus photo.jpg")
    return client.post(url, data=form, content_type="multipart/form-data")


def test_health(client):
    assert client.get("/api/health").get_json()["status"] == "ok"


def test_models_and_config(client):
    models = {m["id"]: m for m in client.get("/api/models").get_json()["models"]}
    assert {"coco", "open", "gestures"} <= models.keys()
    assert models["gestures"]["available"] is False
    cfg = client.get("/api/config").get_json()
    assert cfg["conf_min"] < cfg["conf_default"] < cfg["conf_max"]


@pytest.mark.inference
def test_classes_endpoint(client):
    d = client.get("/api/models/coco/classes").get_json()
    assert d["count"] == 80 and "person" in d["classes"]
    assert client.get("/api/models/nope/classes").status_code == 400


@pytest.mark.inference
def test_detect(client):
    r = post(client, "/api/detect", model="coco", conf="0.4")
    assert r.status_code == 200
    d = r.get_json()
    assert d["summary"]["total"] == len(d["detections"]) > 0
    assert d["summary"]["conf_threshold"] == 0.4


@pytest.mark.inference
def test_detect_class_filter(client):
    d = post(client, "/api/detect", classes=json.dumps(["person"])).get_json()
    assert set(d["summary"]["per_class"]) <= {"person"}
    assert post(client, "/api/detect", classes="[]").get_json()["summary"]["total"] == 0
    assert post(client, "/api/detect", classes='["rock"]').status_code == 400
    assert post(client, "/api/detect", classes="not json").status_code == 400


@pytest.mark.inference
def test_annotated_download(client):
    r = post(client, "/api/detect/annotated?format=png", model="coco")
    assert r.status_code == 200 and r.mimetype == "image/png"
    assert "objectlens_bus_photo_coco.png" in r.headers["Content-Disposition"]
    assert r.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert post(client, "/api/detect/annotated?format=gif").status_code == 400


@pytest.mark.inference
def test_frame_fps(client):
    first = post(client, "/api/frame", session="cam1").get_json()
    second = post(client, "/api/frame", session="cam1").get_json()
    assert first["timing"]["processed_fps"] is None
    assert second["timing"]["processed_fps"] > 0
    assert post(client, "/api/frame", session="bad id!").status_code == 400


@pytest.mark.parametrize("form,status", [
    ({"conf": "2"}, 400), ({"conf": "x"}, 400), ({"model": "nope"}, 400),
])
def test_bad_params(client, form, status):
    assert post(client, "/api/detect", **form).status_code == status


def test_bad_images(client):
    assert post(client, "/api/detect", data=b"hello").status_code == 415
    assert client.post("/api/detect", data={}).status_code == 400  # missing file


def test_oversized_upload(client):
    big = b"0" * (app_module.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    r = post(client, "/api/detect", data=big)
    assert r.status_code == 413 and "too large" in r.get_json()["error"]


def test_gestures_without_key_is_clean_error(client):
    r = post(client, "/api/detect", model="gestures")
    assert r.status_code == 503
    assert "ROBOFLOW_API_KEY" in r.get_json()["error"]
    assert "Traceback" not in r.get_data(as_text=True)


# ---------- Phase 2 backend additions ----------

DETS = [{"class": "person", "confidence": 0.9, "box": [10, 20, 200, 400]}]


def annotate(client, dets, fmt="png", data=BUS, **form):
    form.update(image=(io.BytesIO(data), "bus.jpg"), detections=json.dumps(dets) if not isinstance(dets, str) else dets)
    return client.post(f"/api/annotate?format={fmt}", data=form, content_type="multipart/form-data")


def test_annotate_draws_given_result_without_inference(client, monkeypatch):
    def no_inference(*a, **k):
        raise AssertionError("annotate must not run inference")
    monkeypatch.setattr(app_module.engine, "detect", no_inference)
    r = annotate(client, DETS, model="gestures", filename="My photo.jpg")
    assert r.status_code == 200 and r.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert "objectlens_My_photo_gestures.png" in r.headers["Content-Disposition"]
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(r.data, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (1080, 810)  # original size kept
    j = annotate(client, DETS, fmt="jpg")
    assert j.status_code == 200 and j.mimetype == "image/jpeg"


@pytest.mark.parametrize("dets", [
    "not json", {"class": "x"}, [{"class": "x"}], [{"class": "", "confidence": 0.5, "box": [0, 0, 1, 1]}],
    [{"class": "x", "confidence": 2, "box": [0, 0, 1, 1]}], [{"class": "x", "confidence": 0.5, "box": [0, 0, 1]}],
    [{"class": "x", "confidence": 0.5, "box": [0, 0, "nan", 1]}], [{"class": "x", "confidence": 0.5, "box": [0, 0, 1, 1]}] * 1001,
])
def test_annotate_rejects_bad_detections(client, dets):
    r = annotate(client, dets)
    assert r.status_code == 400 and "error" in r.get_json()


def test_annotate_empty_detections_and_bad_image(client):
    assert annotate(client, []).status_code == 200
    assert annotate(client, DETS, data=b"junk").status_code == 415
    assert annotate(client, DETS, fmt="gif").status_code == 400


@pytest.mark.inference
def test_hosted_frames_are_throttled(client, monkeypatch):
    calls = []
    fake = {"model": "gestures", "width": 1, "height": 1, "detections": [], "summary": {}, "timing": {}}
    monkeypatch.setattr(app_module.engine, "detect", lambda *a, **k: calls.append(1) or dict(fake, timing={}))
    monkeypatch.setattr(app_module, "_hosted_last", [0.0])
    first = post(client, "/api/frame", model="gestures", session="s1")
    second = post(client, "/api/frame", model="gestures", session="s2")  # new session does not bypass it
    assert first.status_code == 200 and second.status_code == 429
    assert second.headers["Retry-After"] == "1" and len(calls) == 1
    assert post(client, "/api/frame", model="coco", session="s3").status_code == 200  # local models unaffected


def test_models_metadata(client):
    models = {m["id"]: m for m in client.get("/api/models").get_json()["models"]}
    g = models["gestures"]
    assert g["execution"] == "hosted" and g["available"] is False and "ROBOFLOW_API_KEY" in g["unavailable_reason"]
    assert models["coco"]["execution"] == "local" and models["coco"]["unavailable_reason"] is None
    assert all("weights" not in m for m in models.values())
    assert client.get("/api/health").get_json()["hosted_configured"] is False


def test_api_key_never_exposed(monkeypatch):
    monkeypatch.setenv("ROBOFLOW_API_KEY", "SECRET-KEY-123")
    c = app_module.app.test_client()
    pages = [c.get(p).get_data(as_text=True) for p in
             ("/", "/api/health", "/api/models", "/api/config", "/api/models/gestures/classes",
              "/static/app.js", "/static/app.css")]
    assert all("SECRET-KEY-123" not in p for p in pages)
    assert c.get("/api/models").get_json()["models"][2]["available"] is True


def test_annotate_exif_image_is_upright(client):
    from PIL import Image
    import cv2
    import numpy as np
    upright = Image.new("RGB", (300, 200), "white")
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    upright.transpose(Image.ROTATE_90).save(buf, "JPEG", exif=exif.tobytes())
    r = annotate(client, [{"class": "x", "confidence": 0.5, "box": [0, 0, 290, 190]}], data=buf.getvalue())
    out = cv2.imdecode(np.frombuffer(r.data, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == (200, 300)  # drawn in the same orientation the boxes were computed in
