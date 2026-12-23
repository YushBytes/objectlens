# ObjectLens

YOLO-based object detection with a Flask backend. Author: **AYUSH RAHUL BIDWAI**.

Status: **Phase 1 (detection engine + backend) complete.** Phase 2 adds the full web UI, and Phase 3 covers testing, deployment and submission.

## Detection modes

| Mode | id | Model | Runs | Classes |
|---|---|---|---|---|
| Common objects | `coco` | Ultralytics YOLO26n (`yolo26n.pt`) | Local CPU/GPU | 80 (COCO) |
| Open vocabulary | `open` | Ultralytics YOLOE-11s prompt-free (`yoloe-11s-seg-pf.pt`) | Local CPU/GPU | 4,585 (read from the model) |
| Hand gestures | `gestures` | Custom-trained YOLO26s on Roboflow ([project](https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8), CC BY 4.0) | Roboflow cloud | 4: face, paper, peace-sign, rock |

Weights download automatically into `weights/` the first time a model is used (5.3 MB and 26.7 MB). Weights are not committed to Git.

## Setup (Windows)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env      # optional: add Roboflow credentials
python app.py               # http://127.0.0.1:8765
pytest -q
```

If you have an NVIDIA GPU, install the CUDA build of torch instead. Ultralytics then uses the GPU automatically.

### Hand gesture mode (Roboflow)

1. Put your Roboflow API key in `.env` as `ROBOFLOW_API_KEY=...`. The model ID has a working default.
2. The key is only read on the server and sent in an `Authorization: Bearer` header. It is never sent to the browser.

Model details, checked on 2026-12-23 with a real API call:
- **Model ID:** `madhurrs-workspace/rockpaperscissors-szdkh-ipbu8-1-yolo26s-t1` (custom-trained YOLO26s).
- **Project:** public object-detection project, CC BY 4.0, 1,203 images.
- **Classes and annotation counts:** rock 590, paper 421, peace-sign 307, face 177.

Request format: `POST https://serverless.roboflow.com/{model_id}` with a base64 body. Confidence is sent on a 0–100 scale. Response boxes are centre-based. The response field `time` holds the model's server-side time, which is reported as `inference_ms`. The full HTTP round trip is reported separately as `hosted_roundtrip_ms`.

**Reliability.** Tested on four Wikimedia Commons photos:
- Rock: detected at 0.88.
- Paper: misclassified as rock.
- Peace sign: missed in both photos.

The model probably works best on webcam-style close-ups like its training data. That still needs testing with a real webcam.

**Alternative I tested and rejected.** Roboflow's general zero-shot segmentation workflow (`general-segmentation-api`) is not a gesture-trained model. On the same images it found peace-sign (0.81) but missed rock and paper, and it took about 2–3 s per call.

## API

All errors return `{"error": "<message>"}` with an HTTP status code. Stack traces stay in the server log.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status and loaded models |
| GET | `/api/models` | Models and whether each is available |
| GET | `/api/models/<id>/classes` | Actual class names of a model (`null` if the hosted model doesn't expose them) |
| GET | `/api/config` | Confidence range and default, upload limits, formats |
| POST | `/api/detect` | Detect on an uploaded image, returns JSON |
| POST | `/api/detect/annotated?format=png\|jpg` | Same detection, returns the annotated image as a download |
| POST | `/api/frame` | Webcam frame. Same as detect, plus `processed_fps` for a `session` id |

Form fields (multipart):
- `image` (required): the image file.
- `model`: `coco` (default), `open` or `gestures`.
- `conf`: 0.01–0.99, default 0.40.
- `classes`: a JSON list. Omit it for all classes. `[]` is an explicit empty selection that returns no detections.
- `session`: required for `/api/frame`.

Response:

```json
{
  "model": "coco", "width": 1280, "height": 720,
  "detections": [{"class": "person", "confidence": 0.8949, "box": [x1, y1, x2, y2]}],
  "summary": {"total": 2, "unique_classes": 1, "per_class": {"person": 2},
              "confidences": [0.8949, 0.8533], "average_confidence": 0.8741,
              "model": "coco", "conf_threshold": 0.4, "class_filter": ["person"]},
  "timing": {"inference_ms": 52.4, "inference_includes_network": false, "total_ms": 53.0,
             "processed_fps": 12.1}
}
```

How to read the numbers:
- `average_confidence` is the mean of the model's own scores. It is **not** accuracy.
- `inference_ms` is model time only. For Roboflow it comes from the server-reported `time`. If that field is missing, it falls back to the round trip and sets `inference_includes_network: true`. `hosted_roundtrip_ms` is the full Roboflow HTTP call.
- `total_ms` is server-side processing: validation, inference, filtering and summary.
- Network latency is measured in the browser: round-trip time minus `total_ms`.
- `processed_fps` counts the frames the server actually finished over a 3-second window. It is not `1 / inference_ms`.

Limits: 10 MB per upload, 8000 px maximum side. JPEG, PNG, WebP and BMP are accepted, and files are checked by decoding them rather than by extension. Uploaded images are processed in memory and never saved.

## Webcam strategy (Phase 2)

The browser captures webcam frames with `getUserMedia`, draws each one to a canvas and POSTs it as a JPEG to `/api/frame`. It sends the next frame only after the previous response arrives, so no queue builds up. Boxes are drawn client-side from the JSON.

## Measured performance (Ryzen 5 5600H, CPU only, 640 px input)

| Model | Median inference | Webcam processed FPS (engine loop) | Webcam FPS via HTTP `/api/frame` |
|---|---|---|---|
| YOLO26n (`coco`) | ~52 ms (640×480 frame) | 9.7 | ~12–13 (static test image) |
| YOLOE-11s-pf (`open`) | ~200 ms | 4.2 | not measured |

These are single runs on this machine, so expect different numbers elsewhere.

## Deployment notes (Phase 3)

- GitHub Pages serves static files only, so it can't run Flask.
- For a free demo, there are two options:
  - Host Flask on a free CPU host such as Hugging Face Spaces or Render. Expect slow inference and cold starts.
  - Export YOLO26n to ONNX and run it in the browser with ONNX Runtime Web. This needs no backend, but only for local models.
- The Roboflow mode needs the server, because the API key must stay on the server.

## Project layout

```
app.py                Flask app and endpoints
objectlens/engine.py  models, inference, filtering, summary, annotation, FPS
templates/index.html  Phase 1 developer test page (not the final UI)
static/               Phase 2 assets
tests/                pytest suite
weights/              downloaded weights (git-ignored)
samples/              your own test images (git-ignored)
```

## Roadmap

1. **Phase 1, done:**
   - Detection engine for 3 modes
   - Class filtering
   - Detection summaries
   - Annotated image generation
   - Latency and FPS measurement
   - Backend error handling
   - Tests
2. **Phase 2:**
   - Original responsive workspace: live detection, image analysis, model picker, confidence control, searchable class selector, results panel, metrics, annotated download
   - Camera and network error states
   - Accessible controls
3. **Phase 3:**
   - End-to-end tests and optimisation
   - Deployment
   - Academic documentation

## Credits

- [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 / YOLOE (AGPL-3.0).
- Gesture model and dataset: [rockpaperscissors on Roboflow Universe](https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8), CC BY 4.0.
- Functional inspiration: [madhurgrover-cs/yolo-object-detection](https://github.com/madhurgrover-cs/yolo-object-detection). No code was copied from it.
