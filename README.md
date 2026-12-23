# ObjectLens

Real-time object detection in the browser: live camera or uploaded images, three detection models, with each box, label, count and timing taken from actual inference.

By **AYUSH RAHUL BIDWAI**, academic project *Real-Time Object Detection Using YOLO and Roboflow*.

**Browser demo:** https://yushbytes.github.io/objectlens/ (YOLO26n only, runs entirely in your browser; the first visit downloads about 25 MB)

![ObjectLens image analysis with YOLO26n](docs/screenshots/image-analysis.jpg)

## What it does

- **Live camera.** Detection runs on your webcam. Camera access is requested only when you press Start. One frame is processed at a time, and the camera is released when you stop or leave the page.
- **Image analysis.** Drop in or choose a JPEG, PNG, WebP or BMP file (up to 10 MB) and run detection on it. EXIF-rotated phone photos are handled correctly.
- **Three models.** Common objects (YOLO26n), open vocabulary (YOLOE-11s, 4,585 classes) and hand gestures (a Roboflow-hosted YOLO26s).
- **Class filtering.** Detect all classes, or only the ones you pick from a searchable list.
- **Confidence threshold.** A slider sets the cut-off. It sends one request when you release it, not one per pixel of movement.
- **Detection summary.** Total objects, unique classes, count per class, every confidence score and the mean confidence. The mean confidence is not accuracy.
- **Performance.** Processed FPS on live camera, model inference time, server time, request round trip, and the hosted round trip for the gesture model.
- **Annotated downloads.** PNG or JPEG at the original resolution, drawn from the result shown on screen.

| Live camera | Model information | Browser demo | Mobile |
|---|---|---|---|
| ![](docs/screenshots/live-camera.jpg) | ![](docs/screenshots/model-info.jpg) | ![](docs/screenshots/browser-demo.jpg) | ![](docs/screenshots/mobile.jpg) |

## Local app vs browser demo

| | Local app (Flask) | Browser demo (GitHub Pages) |
|---|---|---|
| YOLO26n common objects | yes, PyTorch on CPU/GPU | yes, ONNX Runtime Web (WebAssembly) |
| YOLOE-11s open vocabulary | yes | no, too large and slow for the browser |
| Roboflow hand gestures | yes, with your API key | no, a private key cannot be published in a static site |
| Where images go | your own computer (and Roboflow for gestures) | nowhere: processed in the browser tab |
| Speed (this laptop) | about 20 FPS server-side and 14 FPS in the browser UI | about 4 FPS |

The demo runs the same `index.html`, `app.js` and `app.css` as the local app. A small shim, `demo/browser-api.js`, answers the app's `/api` calls in the browser instead of on a server. On the CC0 test photo its detections match the server's to within 0.01 confidence.

## Models

| Model | Runs | Classes | Notes |
|---|---|---|---|
| Ultralytics **YOLO26n** (pretrained) | local | 80 COCO classes | default; best for live camera |
| Ultralytics **YOLOE-11s prompt-free** (pretrained) | local | 4,585 | about 4× slower; better for still images |
| **Rock-paper-scissors YOLO26s** on Roboflow, trained by a third party | hosted | face, paper, peace-sign, rock | needs internet and `ROBOFLOW_API_KEY`; uses API credits |

ObjectLens trains no models. It integrates pretrained and externally trained ones.

The gesture model (`madhurrs-workspace/rockpaperscissors-szdkh-ipbu8-1-yolo26s-t1`) was only checked on four still photos. It found the rock, labelled paper as rock and missed both peace signs. It has not been tested on a live webcam (see [Limitations](#limitations)). Accuracy figures published for its dataset are not ObjectLens measurements.

## Custom gesture model (in progress)

ObjectLens is adding its **own** gesture and face detector: YOLO26n fine-tuned on the CC BY 4.0 *rockpaperscissors* dataset. Work so far:
- The dataset has been audited and re-split without leakage. The original splits put only paper in validation and only rock in test. See [docs/DATASET_REPORT.md](docs/DATASET_REPORT.md).
- Training runs in a free Colab GPU notebook, [`notebooks/ObjectLens_Custom_YOLO_Training.ipynb`](notebooks/ObjectLens_Custom_YOLO_Training.ipynb). See [docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md) for how to run it.
- **No trained model or results are published yet.** The app still uses the third-party hosted gesture model described above.

## Local installation

Requirements: Windows, macOS or Linux, Python 3.12. A GPU is optional.

```powershell
git clone https://github.com/YushBytes/objectlens.git
cd objectlens
py -3.12 -m venv .venv
.venv\Scripts\activate                     # macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env                     # macOS/Linux: cp .env.example .env
python app.py
```

Open **http://127.0.0.1:8765**. Use that address or `localhost`, because browsers only allow the camera on secure or local pages.

- The model weights (5.3 MB and 26.7 MB) download into `weights/` the first time each model is used.
- With an NVIDIA GPU, install the CUDA build of torch instead and Ultralytics will use it.
- The server only listens on 127.0.0.1. It is Flask's development server, so don't expose it to the internet.

### Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `ROBOFLOW_API_KEY` | Needed for the gesture model. Read only by the server and never sent to the browser. |
| `ROBOFLOW_MODEL_ID`, `ROBOFLOW_CLASSES` | Optional: use a different hosted model, with its class names. |
| `OBJECTLENS_COCO_WEIGHTS`, `OBJECTLENS_OPEN_WEIGHTS` | Optional: use different local weights. |
| `PORT` | Server port (default 8765). |

### Roboflow setup

1. Create a free Roboflow account and copy your API key from the workspace settings.
2. Put it in `.env` as `ROBOFLOW_API_KEY=...`, then restart `python app.py`.
3. The **Hand gestures** model card becomes selectable. The model ID already defaults to the public rock-paper-scissors model.

Every hosted request uses Roboflow credits, so ObjectLens is deliberately conservative:
- Live hosted detection never starts on its own. It waits for **Start hosted detection**.
- The browser waits at least 1.5 s between frames, and the server refuses more than one hosted frame per second.
- Pausing cancels the request in flight.

## Usage

1. Pick a model, set the confidence threshold and, if you want, choose specific classes.
2. **Live camera:** press **Start camera**. Local models start detecting immediately. For gestures, press **Start hosted detection** and show rock, paper or peace-sign about 30–60 cm from the camera, palm facing it.
3. **Image analysis:** drop an image or press **Choose**, then **Detect objects**.
4. **Download** saves the annotated image. For live camera, it saves the latest processed frame.

The **Models** button explains each model's task, classes, trade-offs, limitations and attribution.

## Architecture

```
Browser (templates/index.html, static/app.js, static/app.css)
  ├─ camera: getUserMedia → canvas → JPEG → POST /api/frame   (one request in flight)
  ├─ image:  file → POST /api/detect, then POST /api/annotate for the download
  └─ draws boxes on a <canvas> overlay, scaled from image to display coordinates
Flask (app.py)
  └─ objectlens/engine.py
       ├─ YOLO26n / YOLOE via Ultralytics, loaded once, run on one inference thread
       ├─ Roboflow serverless API via requests (key stays server-side)
       └─ class filtering, summaries, annotation (OpenCV), processed-FPS meter
Static demo (build/demo, generated by scripts/build_demo.py)
  └─ same frontend + demo/browser-api.js + YOLO26n ONNX + onnxruntime-web
```

API endpoints:
- `GET /api/health`, `/api/config`, `/api/models`, `/api/models/<id>/classes`
- `POST /api/detect`, `/api/frame`, `/api/annotate`, `/api/detect/annotated`

All errors return `{"error": "..."}` with a meaningful HTTP status. Stack traces and credentials never reach the client.

## Testing

```powershell
pip install -r requirements-dev.txt
pytest -q                      # 68 tests
pytest -q -m "not inference"   # 53 pure and mocked tests: no weights, Roboflow always mocked
pytest -q -m inference         # 15 tests with real local YOLO inference
```

Browser checks run in Microsoft Edge or Chrome and need `pip install playwright pillow requests`:
- `tests/e2e_browser.py`: 43 checks on the local app, with a fake camera fed from a video file.
- `tests/e2e_demo.py`: 15 checks on the static demo, including detection parity with the server.

Hosted throttling, 429 handling and offline states are tested with network mocks (labelled MOCK in the output), so no Roboflow credits are used.

CI runs the following on every push, with no secrets and no hosted inference:
- ruff
- JavaScript syntax checks
- the mocked tests
- real YOLO26n CPU inference

A second workflow builds the browser demo and deploys it to GitHub Pages.

To build the demo yourself:

```powershell
python scripts/build_demo.py
python -m http.server 8766 --directory build/demo --bind 127.0.0.1
```

## Measured performance

Measured on an HP laptop (AMD Ryzen 5 5600H, CPU only, Windows 11), at 640 px model input. These are single-machine measurements, not benchmarks.

| What | Result |
|---|---|
| YOLO26n through `/api/frame`, 640×467 JPEG | 42 ms median inference, 48 ms round trip, ~20 processed FPS (30 requests) |
| YOLO26n live in the browser UI (fake camera, same laptop) | 14.4 processed FPS |
| YOLOE-11s-pf, webcam-sized frames | ~200 ms inference, ~4 FPS |
| Gesture model (Roboflow) | 59–66 ms reported by Roboflow, 1.4–1.8 s round trip; capped at ≤ 0.67 FPS by design |
| Browser demo, YOLO26n WebAssembly (single thread) | 200–330 ms per frame, ~4 FPS |

One measured optimisation: running every PyTorch prediction on a single long-lived thread, instead of Flask's new thread per request, cut median inference from 56–72 ms to 42 ms in the same benchmark.

## Limitations

- The gesture model's quality is unknown beyond a four-photo check (1 of 4 correct). A live-webcam test was attempted, but another application held the camera, so it is still unverified.
- In the browser, the physical webcam has not been verified end to end. Live-camera checks used Chromium's fake camera, and the real camera was blocked by another app during testing. The physical camera was used successfully outside the browser in Phase 1, through OpenCV.
- YOLOE fine-grained labels can overlap (for example "footwear" and "leather shoe").
- The browser demo is single-threaded, because GitHub Pages cannot enable cross-origin isolation. It offers only YOLO26n.
- The local server is a development server meant for a single local user.

## Privacy and security

- Local models process images on your own machine. Uploads are handled in memory and never saved.
- The gesture model sends the images or frames you choose to Roboflow. The UI says so whenever it happens.
- The Roboflow key exists only in `.env`, which is git-ignored, and on the server. It is not in the HTML, JavaScript, browser storage, API responses, error messages, the static demo or Git history.
- The server checks uploads by decoding them and limits them to 10 MB and 8000 px. It validates every parameter, renders server text with `textContent`, binds to localhost and runs with debug mode off.
- `pip-audit` found no known vulnerabilities in the runtime dependencies, apart from Pillow 13.0.0 (CVE-2026-137940, no fixed release yet). ObjectLens decodes uploads with OpenCV, not Pillow.

## Attribution and license

- **ObjectLens source code:** AGPL-3.0 (`LICENSE`), matching its Ultralytics dependency. The license covers this repository's code only. Models, datasets and services keep their own terms:
  - **Ultralytics YOLO26 and YOLOE** code and pretrained weights: AGPL-3.0 (or an Ultralytics Enterprise license). The browser demo publishes an ONNX export of YOLO26n under the same terms.
  - **Gesture model and dataset:** [rockpaperscissors](https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8) by madhurrs-workspace on Roboflow Universe, CC BY 4.0.
  - **ONNX Runtime Web** 1.31.1: MIT. It is downloaded at build time and its license is included in the demo.
  - **Sample images:** CC0 photos from Wikimedia Commons / Unsplash (`samples/README.md`).
  - **Icons and logo:** drawn for this project.
- **Inspiration:** [madhurgrover-cs/yolo-object-detection](https://github.com/madhurgrover-cs/yolo-object-detection) suggested the product idea. No code, UI or assets were copied.

Academic documents: [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) and [docs/VIVA_GUIDE.md](docs/VIVA_GUIDE.md).
