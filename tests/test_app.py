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
    assert set(models) == {"coco", "open", "gestures"}
    assert models["gestures"]["available"] is False
    cfg = client.get("/api/config").get_json()
    assert cfg["conf_min"] < cfg["conf_default"] < cfg["conf_max"]


def test_classes_endpoint(client):
    d = client.get("/api/models/coco/classes").get_json()
    assert d["count"] == 80 and "person" in d["classes"]
    assert client.get("/api/models/nope/classes").status_code == 400


def test_detect(client):
    r = post(client, "/api/detect", model="coco", conf="0.4")
    assert r.status_code == 200
    d = r.get_json()
    assert d["summary"]["total"] == len(d["detections"]) > 0
    assert d["summary"]["conf_threshold"] == 0.4


def test_detect_class_filter(client):
    d = post(client, "/api/detect", classes=json.dumps(["person"])).get_json()
    assert set(d["summary"]["per_class"]) <= {"person"}
    assert post(client, "/api/detect", classes="[]").get_json()["summary"]["total"] == 0
    assert post(client, "/api/detect", classes='["rock"]').status_code == 400
    assert post(client, "/api/detect", classes="not json").status_code == 400


def test_annotated_download(client):
    r = post(client, "/api/detect/annotated?format=png", model="coco")
    assert r.status_code == 200 and r.mimetype == "image/png"
    assert "objectlens_bus_photo_coco.png" in r.headers["Content-Disposition"]
    assert r.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert post(client, "/api/detect/annotated?format=gif").status_code == 400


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
