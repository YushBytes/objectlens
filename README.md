# ObjectLens

Real-time object detection in the browser: live camera or uploaded images, three detection models, and every box, label, count and timing taken from real inference.

**Author:** AYUSH RAHUL BIDWAI · academic project *Real-Time Object Detection Using YOLO and Roboflow*

**Live demo:** https://yushbytes.github.io/objectlens/ (YOLO26n running entirely in your browser; the first visit downloads about 25 MB)

![ObjectLens image analysis with YOLO26n](docs/screenshots/image-analysis.jpg)

## Project status at a glance

| Part | Status |
|---|---|
| Web application with three integrated detection models | **complete** and tested |
| Browser-only demo on GitHub Pages | **complete**, deployed and verified |
| Dataset audit and leakage-aware re-split for a custom gesture model | **complete** |
| Reproducible custom training notebook (YOLO26n fine-tuning) | **prepared** and verified end to end in a 1-epoch smoke test |
| Full GPU training run and its evaluation | **not yet done**: no trained weights or metrics exist |

## Overview

Object detection models usually live in scripts and notebooks, which makes them hard to demonstrate or compare without programming. ObjectLens puts them behind a simple web interface. You point a webcam or upload a photo, choose a model, and see what it found, how confident it was and how fast it ran.

### Objectives

1. Detect objects in real time from a webcam and in still images.
2. Offer three modes: common objects, open vocabulary and hand gestures.
3. Draw correct boxes with class labels and confidence scores.
4. Support class filtering and an adjustable confidence threshold.
5. Produce detection summaries and downloadable annotated images.
6. Measure and show real latency and processed FPS.
7. Handle errors safely, without ever exposing the API key.
8. Provide a free public demo that needs no server.
9. Prepare a properly evaluated custom gesture model (pipeline done, training pending).

## Features

- **Live camera.** Detection runs on your webcam. The camera starts only when you press Start, one frame is processed at a time, and it is released when you stop or leave the page.
- **Image analysis.** JPEG, PNG, WebP or BMP files up to 10 MB. EXIF-rotated phone photos are handled correctly.
- **Three models:** YOLO26n (80 COCO classes), YOLOE-11s (4,585 classes), and a Roboflow-hosted gesture model.
- **Class filtering:** all classes, or a searchable list of the ones you pick.
- **Confidence threshold:** a slider that sends one request when released.
- **Detection summary:** total objects, unique classes, count per class, every confidence score and the mean confidence. The mean confidence is not accuracy.
- **Performance:** processed FPS, model inference time, server time, request round trip and the hosted round trip.
- **Annotated downloads:** PNG or JPEG at the original resolution, drawn from exactly the result on screen.

| Live camera | Model information | Browser demo | Mobile |
|---|---|---|---|
| ![](docs/screenshots/live-camera.jpg) | ![](docs/screenshots/model-info.jpg) | ![](docs/screenshots/browser-demo.jpg) | ![](docs/screenshots/mobile.jpg) |

## Models

| Model | Runs | Classes | Notes |
|---|---|---|---|
| Ultralytics **YOLO26n** (pretrained) | local | 80 COCO classes | default; best for live camera |
| Ultralytics **YOLOE-11s prompt-free** (pretrained) | local | 4,585 | about 4× slower; better for still images |
| **Rock-paper-scissors YOLO26s** on Roboflow, trained by a third party | hosted | face, paper, peace-sign, rock | needs internet and `ROBOFLOW_API_KEY`; uses API credits |

The app currently uses pretrained and externally trained models. The custom gesture model is prepared but not trained (see [Custom gesture model](#custom-gesture-model-prepared-not-yet-trained)).

## Roboflow integration

The gesture model (`madhurrs-workspace/rockpaperscissors-szdkh-ipbu8-1-yolo26s-t1`) is called through Roboflow's serverless API, `POST https://serverless.roboflow.com/{model_id}`. The server sends the API key in an `Authorization` header, so the key never reaches the browser.

Every hosted request uses credits and uploads the image, so ObjectLens is deliberately conservative:
- Live hosted detection never starts on its own; it waits for **Start hosted detection**.
- The browser waits at least 1.5 s between frames, and the server refuses more than one hosted frame per second.
- A notice is shown while frames are being sent, and pausing cancels the request in flight.
- Missing or rejected keys, unknown models, rate limits, timeouts and malformed responses each get a clear, credential-free message.

## Technology stack

| Layer | Technology |
|---|---|
| Models | Ultralytics 8.4.254 (YOLO26n, YOLOE-11s-pf), Roboflow serverless API |
| Backend | Python 3.12, Flask 3.1, PyTorch (CPU), OpenCV, NumPy, requests, python-dotenv |
| Frontend | HTML, CSS, vanilla JavaScript, Canvas 2D, MediaDevices API |
| Browser demo | ONNX (opset 17), ONNX Runtime Web 1.31.1 (WebAssembly) |
| Training | Google Colab notebook, Ultralytics, pandas, matplotlib |
| Testing and CI | pytest, Playwright, ruff, GitHub Actions, GitHub Pages |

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

The demo runs the same `index.html`, `app.js` and `app.css` as the local app. A small shim, `demo/browser-api.js`, answers the app's `/api` calls inside the browser.

API endpoints:
- `GET /api/health`, `/api/config`, `/api/models`, `/api/models/<id>/classes`
- `POST /api/detect`, `/api/frame`, `/api/annotate`, `/api/detect/annotated`

All errors return `{"error": "..."}` with a meaningful HTTP status. Stack traces and credentials never reach the client.

## Repository structure

```
objectlens/
├── app.py                      Flask server and API
├── objectlens/
│   ├── engine.py               model loading, inference, Roboflow client, summaries, annotation
│   ├── dataset.py              dataset download, audit, leakage-aware split
│   └── training.py             training, evaluation, ONNX export, artifact packaging
├── templates/, static/         web interface (HTML, CSS, JavaScript, logo)
├── demo/browser-api.js         in-browser API for the static demo
├── scripts/build_demo.py       builds the GitHub Pages demo
├── notebooks/                  ObjectLens_Custom_YOLO_Training.ipynb (Colab)
├── reports/dataset/            dataset audit, split report, manifest and figures
├── tests/                      pytest suites and Playwright browser checks
├── docs/                       project report, dataset report, training report, viva guide, screenshots
├── samples/                    CC0 test photos
├── weights/                    model weights, downloaded on first use (not committed)
└── .github/workflows/          CI and Pages deployment
```

## Custom gesture model (prepared, not yet trained)

The hosted gesture model performed poorly in testing, so ObjectLens is preparing its **own** detector: YOLO26n fine-tuned on the CC BY 4.0 *rockpaperscissors* dataset.

### Dataset acquisition and analysis

- **Source:** *rockpaperscissors* by madhurrs-workspace on Roboflow Universe, CC BY 4.0. It has 1,203 images (all 416×416) and 1,495 boxes: rock 590, paper 421, peace-sign 307, face 177.
- **Download:** via Roboflow with your key, or without a key from ObjectLens' unmodified mirror on GitHub Releases (SHA-256 checked). Either way, every image is checked against the committed manifest.
- **Audit:** 0 missing labels, 0 corrupted images, 0 invalid annotations and 0 exact duplicates. It also found 124 near-duplicate pairs and inconsistent face labelling.
- The images themselves are not committed. Only the audit results and sample figures are, under CC BY 4.0 with attribution.

### Split methodology

The original splits are unusable: validation contains only *paper*, test only *rock*, and near-duplicates cross splits. ObjectLens therefore groups images by source photo, near-duplicate hash and phone photo session (448 groups), then assigns whole groups to splits with a deterministic algorithm (seed 42).

| Split | Images | face | paper | peace-sign | rock |
|---|---|---|---|---|---|
| train | 836 | 134 | 298 | 213 | 412 |
| val | 184 | 24 | 61 | 47 | 88 |
| test | 183 | 19 | 62 | 47 | 90 |

No group crosses splits, and every class appears in validation and test. Full details: [docs/DATASET_REPORT.md](docs/DATASET_REPORT.md).

### Training notebook

[`notebooks/ObjectLens_Custom_YOLO_Training.ipynb`](notebooks/ObjectLens_Custom_YOLO_Training.ipynb) fine-tunes COCO-pretrained YOLO26n with gesture-safe augmentation and early stopping. It then evaluates on the held-out test set (precision, recall, F1, mAP, confusion matrix) and exports ONNX. Finally it packages a checksummed artifact ZIP.

To run it: open it [in Colab](https://colab.research.google.com/github/YushBytes/objectlens/blob/main/notebooks/ObjectLens_Custom_YOLO_Training.ipynb), choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. Step-by-step instructions: [docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md).

**Current state:** the full pipeline ran end to end in a local 1-epoch CPU smoke test, which only proves the code works; its numbers are not results. The real GPU run has not been done yet. On 23 December 2026, Colab's free tier refused a GPU because of usage limits. **No trained model, metrics or evaluation graphs are published.**

## Experimental results

All measurements come from one HP laptop (AMD Ryzen 5 5600H, CPU only, Windows 11) at 640 px model input. They are measurements, not benchmarks.

| What | Result |
|---|---|
| YOLO26n through `/api/frame`, 640×467 JPEG | 42 ms median inference, 48 ms round trip, ~20 processed FPS |
| YOLO26n live in the browser UI (fake camera) | 14.4 processed FPS |
| YOLOE-11s-pf, webcam-sized frames | ~200 ms inference, ~4 FPS |
| Gesture model (Roboflow) | 59–66 ms reported by Roboflow, 1.4–1.8 s round trip |
| Browser demo, YOLO26n WebAssembly | 200–330 ms per frame, ~4 FPS |
| YOLO26n on the CC0 street photo (threshold 0.40) | person 0.87, person 0.55, bicycle 0.53, car 0.43 |
| Browser demo vs server on the same photo | same 4 objects, confidences within 0.01 |
| Hosted gesture model, 4 still photos | 1 of 4 correct |

Running every PyTorch prediction on one long-lived thread, instead of a new Flask thread per request, cut median inference from 56–72 ms to 42 ms.

## Local installation

Requirements: Windows, macOS or Linux and Python 3.12. A GPU is optional.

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

Open **http://127.0.0.1:8765**. Browsers only allow the camera on secure or local pages, so use that address or `localhost`. The model weights (5.3 MB and 26.7 MB) download into `weights/` the first time each model is used.

### Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `ROBOFLOW_API_KEY` | Needed for the gesture model. Read only by the server and never sent to the browser. |
| `ROBOFLOW_MODEL_ID`, `ROBOFLOW_CLASSES` | Optional: use a different hosted model, with its class names. |
| `OBJECTLENS_COCO_WEIGHTS`, `OBJECTLENS_OPEN_WEIGHTS` | Optional: use different local weights. |
| `PORT` | Server port (default 8765). |

For the gesture model, create a free Roboflow account and copy your API key into `.env`. Restart the app, and the **Hand gestures** card becomes selectable.

## Usage

1. Pick a model, set the confidence threshold and, if you want, choose specific classes.
2. **Live camera:** press **Start camera**. For gestures, press **Start hosted detection** and show rock, paper or peace-sign about 30–60 cm from the camera.
3. **Image analysis:** drop an image or press **Choose**, then **Detect objects**.
4. **Download** saves the annotated image.

The **Models** button explains each model's task, classes, trade-offs and attribution.

## Testing

```powershell
pip install -r requirements-dev.txt
pytest -q                      # 90 tests
pytest -q -m "not inference"   # 75 pure and mocked tests: no weights, Roboflow always mocked
pytest -q -m inference         # 15 tests with real local YOLO inference
```

The suite covers the API, the engine, the Roboflow failure modes (mocked) and the dataset and training pipeline.

Browser checks run in Edge or Chrome and need `pip install playwright pillow requests`:
- `tests/e2e_browser.py`: 43 checks on the local app, with a fake camera fed from a video file.
- `tests/e2e_demo.py`: 15 checks on the static demo, including detection parity with the server.

**Latest results (23 December 2026):** 90/90 pytest, 43/43 local browser checks, and 15/15 demo checks against the live GitHub Pages site. CI on GitHub Actions runs ruff, JavaScript syntax checks, the mocked tests and real YOLO26n CPU inference, with no secrets. A second workflow builds and deploys the demo.

To build the demo yourself:

```powershell
python scripts/build_demo.py
python -m http.server 8766 --directory build/demo --bind 127.0.0.1
```

## Known limitations

- **The custom model has not been trained yet.** The app still uses the third-party hosted gesture model.
- The hosted gesture model was right on only 1 of 4 still photos. Its live-webcam behaviour is unverified.
- Browser live-camera tests used Chromium's fake camera, because the physical camera was held by another app during testing. The physical camera did work through OpenCV.
- The integrated models have no mAP evaluation. Confidence values are model scores, not accuracy.
- YOLOE is slow for live video on a CPU, and its fine-grained labels can overlap (for example "footwear" and "leather shoe").
- The browser demo offers only YOLO26n and is single-threaded, because GitHub Pages cannot enable cross-origin isolation.
- The Flask development server is meant for one local user.

## Future improvements

- Run the prepared notebook on a GPU and publish the trained model with its held-out test metrics.
- Integrate the custom model into the app and the browser demo (the ONNX export already matches the demo's decoder).
- Measure mAP of the integrated models on a labelled COCO validation subset.
- Use WebGPU in the browser demo, and add object tracking across video frames.

## Privacy and security

- Local models process images on your own machine. Uploads are handled in memory and never saved.
- The gesture model sends the images you choose to Roboflow, and the UI says so whenever this happens.
- The Roboflow key exists only in `.env` (git-ignored) and on the server. It is absent from the HTML, JavaScript, API responses, the static demo and Git history.
- Uploads are decoded to validate them and limited to 10 MB and 8000 px. The server validates every parameter, binds to localhost and runs with debug mode off.
- `pip-audit` found no known vulnerabilities in the runtime dependencies, apart from Pillow 13.0.0 (CVE-2026-137940, no fixed release yet). ObjectLens decodes uploads with OpenCV, not Pillow.

## Attribution and license

- **ObjectLens source code:** AGPL-3.0 (`LICENSE`), matching its Ultralytics dependency. The license covers this repository's code only. Models, datasets and services keep their own terms:
  - **Ultralytics YOLO26 and YOLOE** code and pretrained weights: AGPL-3.0 (or an Ultralytics Enterprise license). The browser demo publishes an ONNX export of YOLO26n under the same terms.
  - **Gesture model and dataset:** [rockpaperscissors](https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8) by madhurrs-workspace on Roboflow Universe, CC BY 4.0. Dataset figures in `reports/dataset/` are shared under the same license.
  - **YuNet face detector** (used only for the dataset face-label check): MIT, OpenCV Zoo.
  - **ONNX Runtime Web** 1.31.1: MIT. It is downloaded at build time, and its license is included in the demo.
  - **Sample images:** CC0 photos from Wikimedia Commons / Unsplash (`samples/README.md`).
  - **Icons and logo:** drawn for this project.
- **Inspiration:** [madhurgrover-cs/yolo-object-detection](https://github.com/madhurgrover-cs/yolo-object-detection) suggested the product idea. No code, UI or assets were copied.

## Academic documents

- [Project report](docs/PROJECT_REPORT.md)
- [Dataset report](docs/DATASET_REPORT.md)
- [Training report and instructions](docs/TRAINING_REPORT.md)
- [Viva and demonstration guide](docs/VIVA_GUIDE.md)
