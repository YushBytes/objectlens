# ObjectLens

**Real-time object detection and visual intelligence.**

ObjectLens is a local web app for object detection on a live camera or uploaded images. It uses Ultralytics YOLO models running on your computer, plus a hosted Roboflow model for hand gestures.

- Academic title: *Real-Time Object Detection Using YOLO and Roboflow*
- Author: **AYUSH RAHUL BIDWAI**
- Status: Phase 2 (web application) complete. Deployment is Phase 3 and has **not** been done yet.

![Image analysis with YOLO26n](docs/screenshots/image-analysis.jpg)

| Live camera | Model information | Mobile |
|---|---|---|
| ![Live camera](docs/screenshots/live-camera.jpg) | ![Models](docs/screenshots/model-info.jpg) | ![Mobile](docs/screenshots/mobile.jpg) |

## Features

**Live camera**
- The camera starts only when you press **Start camera**. You can pick between cameras if you have more than one.
- Detection runs continuously, with at most one frame in flight at a time. There is no frame queue.
- Boxes are scaled to the displayed video and keep the correct aspect ratio.
- **Detect one frame** runs detection on a single snapshot.
- **Download** saves the latest processed frame with its boxes.
- The camera is released when you press Stop, switch to image mode or leave the page.

**Image analysis**
- Upload by file picker or drag and drop: JPEG, PNG, WebP or BMP, up to 10 MB.
- The file type and size are checked in the browser and again on the server.
- Detection runs only when you press **Detect objects**.
- Downloads are full-resolution PNG or JPEG files. They are drawn from the exact result on screen, with no second inference.

**Models**
- Choose between three models (below). The **Models** dialog shows each model's classes, trade-offs, limitations and attribution.
- Switching models clears the current result and class filter. An in-flight result from the previous model is discarded.

**Class filtering**
- **All classes** (no filter) and **Only selected** are separate modes.
- In **Only selected** mode, an empty selection returns no detections and says so.
- Classes are searchable. The list shows at most 100 rows at a time, so YOLOE's 4,585 classes stay fast.
- Selected classes appear as removable chips.

**Confidence threshold**
- The slider updates its label while you drag but sends a request only when you release it.
- **Reset to default** restores the server's default value.

**Results**
- Total objects, number of classes, count per class, each detection's confidence, and the mean confidence.
- The mean confidence is the average of the model's own scores. It is **not** accuracy.
- Each result shows the model, threshold and time it came from.
- If settings change after a hosted result, it is marked stale. ObjectLens won't automatically spend credits to refresh it.

**Performance**
- **Processed FPS** (live camera only) counts frames the server actually finished.
- **Model inference** is the model's own time.
- **Server processing** is the total time the server spent on the request.
- **Request round trip** is measured in the browser. **Network & overhead** is round trip minus server time.
- For the hosted model, the **Roboflow round trip** is shown on its own line.

**Errors**
- Clear messages for:
  - camera permission denied, not found, in use or disconnected
  - unsupported browser
  - server offline, with a retry button
  - invalid or corrupted images and oversized files
  - a missing API key
  - Roboflow rejecting the key, rate-limiting (429) or timing out
  - unexpected server errors
- No stack traces or credentials ever reach the browser.

**Accessibility**
- Keyboard-operable controls with visible focus outlines and labelled inputs.
- Status announcements through a polite live region.
- Responsive layouts at 1440, 1024 and 390 px wide.

## Models

| Mode | Model | Runs | Classes | Notes |
|---|---|---|---|---|
| Common objects (default) | Ultralytics **YOLO26n** | Local | 80 (COCO) | Fastest. Recommended for live camera on a CPU. |
| Open vocabulary | Ultralytics **YOLOE-11s prompt-free** | Local | 4,585 (read from the model) | About 4× slower. Best for still images. |
| Hand gestures | **YOLO26s** trained on Roboflow by a third party | Hosted (Roboflow) | face, paper, peace-sign, rock | Needs internet and `ROBOFLOW_API_KEY`. Uses API credits. |

ObjectLens uses pretrained and externally trained models. It does not train its own.

**Gesture model limits.** The model ID is `madhurrs-workspace/rockpaperscissors-szdkh-ipbu8-1-yolo26s-t1`. In a small check on 4 Wikimedia photos:
- Rock: detected at 0.88.
- Paper: labelled as rock.
- Peace sign: missed in both photos.

It may do better on webcam close-ups like its training data, but that has not been verified. Accuracy figures published for its dataset are not ObjectLens measurements.

**Hosted safeguards**
- Live gesture detection never starts automatically, including after a model switch. You press **Start hosted detection**.
- While it runs, a "Sending frames to Roboflow" notice is shown.
- The browser waits at least 1.5 s between frames. The server also enforces a 1 s minimum across all sessions and returns 429 if it's exceeded.
- Pausing aborts the request in flight.

## Measured performance

Measured on a Ryzen 5 5600H laptop, CPU only, 640 px model input. These are single runs; expect different numbers on other machines.

| Model | Still image inference | Live camera (browser, 640×480 frames) |
|---|---|---|
| YOLO26n | about 50–120 ms per frame, 230 ms on a 1280 px photo | 10–11 processed FPS |
| YOLOE-11s-pf | about 200–600 ms | about 4 FPS (measured in the engine loop) |
| Gesture model (hosted) | 59–66 ms reported by Roboflow, 1.4–1.8 s round trip | limited to ≤ 0.67 FPS by design |

## Setup (Windows)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env      # then add ROBOFLOW_API_KEY for the gesture model
python app.py
```

Then open **http://127.0.0.1:8765**. Use this address or `localhost`, because browsers only allow camera access on secure or local pages.

- Weights (5.3 MB and 26.7 MB) download into `weights/` the first time each model is used.
- With an NVIDIA GPU, install the CUDA build of torch instead and Ultralytics will use it.
- The server only listens on 127.0.0.1. Don't expose it publicly: it is Flask's development server.

### Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `ROBOFLOW_API_KEY` | Required for the gesture model. Stays on the server and is never sent to the browser. |
| `ROBOFLOW_MODEL_ID`, `ROBOFLOW_CLASSES` | Optional: a different hosted model and its class names. |
| `OBJECTLENS_COCO_WEIGHTS`, `OBJECTLENS_OPEN_WEIGHTS` | Optional: different local weights. |
| `PORT` | Server port (default 8765). |

### Trying the gesture model on your webcam

1. Choose **Hand gestures**, then press **Start camera**.
2. Press **Start hosted detection**. Frames now go to Roboflow, about one every 1.5 s, and each one uses API credits.
3. Hold up **rock** (fist), **paper** (flat open hand) and **peace-sign** (two fingers) in turn. Keep each one about 30–60 cm from the camera, with your palm facing it, for a few seconds.
4. Press **Pause detection** when you're done, then **Stop**.

## Privacy

- With the local models, images and frames go only to the ObjectLens server on your computer. Nothing is stored: uploads are processed in memory.
- With the gesture model, the images and frames you send are uploaded to Roboflow, an external service. The UI shows a notice whenever this happens.
- The Roboflow key is read from `.env` on the server and sent to Roboflow in an `Authorization` header. It is never in HTML, JavaScript, browser storage, API responses or error messages. `.env` is git-ignored.

## API

All errors return `{"error": "..."}` with a meaningful HTTP status.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Server status, loaded models, whether a hosted key is configured |
| GET | `/api/models` | Models, availability (with the reason if unavailable), task, trade-offs, attribution |
| GET | `/api/models/<id>/classes` | Each model's actual class names |
| GET | `/api/config` | Confidence range and default, upload limits |
| POST | `/api/detect` | Detect objects in an image (multipart: `image`, `model`, `conf`, optional `classes` as a JSON list) |
| POST | `/api/frame` | Same as detect for camera frames, plus `session` and `processed_fps`. Hosted frames are limited to one per second. |
| POST | `/api/annotate?format=png\|jpg` | Draw an existing result (`image`, `model`, `detections`) without re-running the model |
| POST | `/api/detect/annotated?format=png\|jpg` | Detect and return an annotated image in one call |

For `classes`: leave it out for all classes. `[]` selects no classes and returns no detections.

## Testing

```powershell
pytest -q                    # 60 tests: engine, endpoints, error paths. Roboflow is mocked.

# Browser end-to-end check. Needs `pip install playwright` and Edge or Chrome.
# With the server running:
python tests/e2e_browser.py --fake-video cam.y4m --out shots/  [--hosted-image rock.jpg]
```

- The browser check (39 checks) runs real local inference.
- It uses a fake camera device fed from a `.y4m` video file.
- Hosted throttling, 429 handling and server-offline handling are tested with network mocks, labelled MOCK in its output.
- `--hosted-image` adds exactly one real Roboflow request.

## Project layout

```
app.py                  Flask app and API
objectlens/engine.py    models, inference, filtering, summaries, annotation, FPS
templates/index.html    application shell
static/app.js, app.css  frontend (vanilla JS, no build step, no CDN)
static/logo.svg         ObjectLens mark
tests/                  pytest suite + browser e2e script
samples/                CC0 sample images (see samples/README.md)
docs/screenshots/       README screenshots
weights/                downloaded model weights (git-ignored)
```

## Roadmap

1. **Phase 1, done:** detection engine, Flask API, class filtering, summaries, annotation, metrics, error handling.
2. **Phase 2, done:** original responsive web application, live camera, image analysis, hosted safeguards, end-to-end checks.
3. **Phase 3:** end-to-end testing on more hardware, optimisation, deployment, academic documentation.

Deployment notes for Phase 3:
- GitHub Pages cannot run Flask.
- A free demo would need either a free CPU host (slow, with cold starts) or the local models exported to ONNX and run in the browser.
- The hosted gesture model always needs a server, to keep the API key private.

## License and attribution

- ObjectLens's original source code is licensed under **AGPL-3.0** (see `LICENSE`), matching its Ultralytics dependency.
- That license covers only this repository's code. It grants no rights to separately licensed model weights, datasets or third-party services. They keep their own terms:
  - [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 and YOLOE code and pretrained weights: AGPL-3.0, or an Ultralytics Enterprise license.
  - Gesture model and dataset: [rockpaperscissors on Roboflow Universe](https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8) by madhurrs-workspace, **CC BY 4.0**. ObjectLens did not train it.
  - Sample images: CC0 photos from Wikimedia Commons / Unsplash (see `samples/README.md`).
- Functional inspiration: [madhurgrover-cs/yolo-object-detection](https://github.com/madhurgrover-cs/yolo-object-detection). No code, UI or assets were copied.
