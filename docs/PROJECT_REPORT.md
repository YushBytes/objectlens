# Real-Time Object Detection Using YOLO and Roboflow

**Project:** ObjectLens. Real-time object detection and visual intelligence
**Author:** AYUSH RAHUL BIDWAI
**Repository:** https://github.com/YushBytes/objectlens
**Browser demo:** https://yushbytes.github.io/objectlens/

---

## Abstract

ObjectLens is a web application that detects objects in live webcam video and in uploaded images. It integrates three detection models:
- Ultralytics **YOLO26n**, pretrained on the 80 COCO categories.
- Ultralytics **YOLOE-11s prompt-free**, an open-vocabulary detector with 4,585 built-in classes.
- A third-party **YOLO26s** rock-paper-scissors gesture model, hosted on Roboflow and called through its serverless API.

A Flask backend runs local inference and calls Roboflow. A framework-free browser frontend draws bounding boxes, labels and confidence scores and reports detection summaries and measured latency and FPS. It also supports class filtering, a confidence threshold and annotated image downloads.

A static version of the frontend runs YOLO26n entirely in the browser with ONNX Runtime Web and is published on GitHub Pages.

On a CPU-only laptop (AMD Ryzen 5 5600H), YOLO26n processed about 20 frames per second through the server API and 14.4 FPS in the live browser interface. The browser-only demo reached about 4 FPS.

The application uses pretrained and externally trained detectors and makes no claim about their accuracy. A custom gesture detector has been **prepared but not yet trained**. The dataset has been audited and re-split without leakage, and a reproducible, tested Colab training notebook is included (section 7.8). The full GPU training run has not been done, so no trained weights or training metrics are reported.

## 1. Problem statement

Object detection models are usually used from scripts or notebooks, which makes them hard to demonstrate, compare or use without programming. The goal was an application in which a user can:
1. point a webcam or upload a photo;
2. choose between detection models with different trade-offs;
3. see exactly what each model detected and how confident it was;
4. see how fast it ran.

All of this had to work on an ordinary laptop without a GPU, with no fabricated results.

## 2. Objectives

1. Detect objects in real time from a webcam and in still images.
2. Support three detection modes: common objects, open vocabulary and hand gestures.
3. Draw correct bounding boxes with class labels and confidence scores.
4. Allow class filtering and an adjustable confidence threshold.
5. Produce structured detection summaries and downloadable annotated images.
6. Measure and display real inference latency, server time, round-trip time and processed FPS.
7. Handle errors robustly (invalid files, camera problems, network and API failures) without exposing credentials.
8. Provide a free hosted demonstration without exposing private API keys.

## 3. Background

### 3.1 Object detection

*Image classification* assigns one label to a whole image ("this is a dog"). *Object detection* finds **every** object of interest in an image and returns, for each one:
- a **bounding box**, a rectangle given here as `(x1, y1, x2, y2)` in image pixels;
- a **class label**, such as `person`;
- a **confidence score** between 0 and 1.

An image can contain zero, one or many objects of different classes.

### 3.2 The YOLO approach

YOLO ("You Only Look Once", Redmon et al., 2016) treats detection as a single regression problem. One convolutional network looks at the whole image once and predicts boxes and class probabilities for a dense grid of locations at the same time. Because there is no separate region-proposal stage, YOLO models are fast enough for real-time video.

Modern Ultralytics versions (such as YOLO26) keep this one-stage design and work at several scales. For a 640×480 input, the YOLO26n head used here produces 6,300 candidate boxes. Each candidate has 4 box values (centre x, centre y, width, height) and 80 class scores.

### 3.3 Confidence score

Each candidate's confidence is the model's score for its most likely class. ObjectLens discards candidates below a user-set **confidence threshold** (default 0.40). A higher threshold shows fewer, more certain detections; a lower one shows more detections, including more false positives.

The *mean confidence* shown in the results panel is just the average of these scores. It is **not** accuracy: accuracy can only be measured against labelled ground truth, which this project does not have.

### 3.4 Intersection over Union (IoU)

IoU measures how much two boxes overlap:

```
IoU(A, B) = area(A ∩ B) / area(A ∪ B)      (0 = no overlap, 1 = identical)
```

IoU is used to evaluate detectors against ground truth, and, in this project, inside Non-Maximum Suppression.

### 3.5 Non-Maximum Suppression (NMS)

A dense detector usually predicts several overlapping boxes for the same object. NMS keeps the best one:
1. Sort the candidates by confidence.
2. Keep the highest-scoring box.
3. Remove every remaining box of the **same class** whose IoU with it exceeds a threshold.
4. Repeat with the next remaining box.

With Ultralytics 8.4.254, the YOLO26n checkpoint's predictions go through class-aware NMS with an IoU threshold of **0.5**; this was read from the predictor's own configuration. The browser demo implements the same NMS itself in JavaScript (`demo/browser-api.js`).

YOLO26 also provides an NMS-free "end-to-end" head. Exporting it gave noticeably different scores from the local app, so the demo uses the same head and NMS as the local app (section 7.6).

### 3.6 Open-vocabulary detection

Standard detectors only know the classes they were trained on (80 for COCO). **YOLOE** (Wang et al., 2025) is trained to align visual features with text embeddings, so it can detect far more categories. Its *prompt-free* variant has a built-in vocabulary. ObjectLens reads the vocabulary directly from the model and finds **4,585** class names.

## 4. Model selection

| Mode | Model | Reason |
|---|---|---|
| Common objects | YOLO26n (Ultralytics, pretrained on COCO) | Smallest current official model (2.4 M parameters, 5.3 MB weights); fast on a CPU; well suited to live camera |
| Open vocabulary | YOLOE-11s prompt-free (Ultralytics) | Officially supported open-vocabulary model that runs offline; light enough for a laptop CPU |
| Hand gestures | Third-party YOLO26s on Roboflow, `madhurrs-workspace/rockpaperscissors-szdkh-ipbu8-1-yolo26s-t1` | The only hosted rock-paper-scissors detector confirmed accessible with the project's Roboflow account; public project, CC BY 4.0 |

The gesture project's metadata was checked through Roboflow's API:
- object detection, CC BY 4.0, 1,203 images;
- classes and annotation counts: rock 590, paper 421, peace-sign 307, face 177.

A general zero-shot segmentation workflow offered in the Roboflow interface was also tested and rejected:
- it is not a gesture-trained model;
- on the test photos it missed rock and paper;
- it took about 2–3 s per call.

No GPU is available: the laptop's AMD Radeon GPUs are not supported by the CUDA build of PyTorch. All local inference therefore runs on the CPU.

## 5. Roboflow integration

The backend calls Roboflow's documented serverless endpoint, `POST https://serverless.roboflow.com/{model_id}`:
- The image is sent as base64 in the request body.
- The confidence threshold is sent on Roboflow's 0–100 scale.
- The API key is sent in an `Authorization: Bearer` header, from the server only.

Roboflow returns centre-based boxes (`x`, `y`, `width`, `height`), which are converted to corners. Its reported server-side `time` becomes *model inference*, and the full HTTP call is shown separately as the *Roboflow round trip*.

The following failures each produce a specific, credential-free message:
- missing key;
- rejected key (401/403);
- unknown model (404);
- rate limit (429);
- timeouts and connection failures;
- malformed responses.

Because each hosted call uses credits and uploads the image:
- hosted webcam detection never starts automatically;
- the browser waits at least 1.5 s between frames;
- the server rejects more than one hosted frame per second;
- the UI shows a "Sending frames to Roboflow" notice while it runs.

## 6. System architecture

```
┌──────────────────────── Browser ────────────────────────┐
│ index.html + app.js + app.css (no framework, no CDN)    │
│  • camera: getUserMedia → canvas (≤640 px) → JPEG       │
│  • image: File → preview (EXIF orientation applied)     │
│  • overlay <canvas>: boxes drawn in image coordinates   │
│  • results, performance, class filter, downloads        │
└───────────────┬─────────────────────────────────────────┘
                │ multipart HTTP (localhost)
┌───────────────▼──────────── Flask (app.py) ─────────────┐
│ /api/health /config /models /models/<id>/classes        │
│ /api/detect  /api/frame  /api/annotate  /api/detect/... │
│ validation, size limits, JSON errors, hosted throttle   │
└───────────────┬─────────────────────────────────────────┘
┌───────────────▼──────── objectlens/engine.py ───────────┐
│ Ultralytics YOLO26n / YOLOE (loaded once, cached)       │
│   └ predictions run on one dedicated inference thread   │
│ Roboflow client (requests) ── HTTPS ──► Roboflow cloud  │
│ class filter · summary · OpenCV annotation · FPS meter  │
└─────────────────────────────────────────────────────────┘
```

**Static demo.** `scripts/build_demo.py` exports YOLO26n to ONNX and fetches ONNX Runtime Web 1.31.1. It then renders the same template in "demo" mode. There, `demo/browser-api.js` answers the frontend's `/api` requests in the browser, so the same frontend code runs with no server.

Every detection result has the same shape, whichever model produced it:

```json
{ "model": "coco", "width": 1280, "height": 934,
  "detections": [{"class": "person", "confidence": 0.8708, "box": [362.2, 110.6, 823.1, 929.8]}],
  "summary": {"total": 4, "unique_classes": 3, "per_class": {"person": 2, "bicycle": 1, "car": 1},
              "confidences": [...], "average_confidence": 0.59, "model": "coco",
              "conf_threshold": 0.4, "class_filter": null},
  "timing": {"inference_ms": 42.3, "inference_includes_network": false, "total_ms": 43.0, "processed_fps": 19.9} }
```

## 7. Methodology and implementation

### 7.1 Image detection workflow

1. The user selects or drops a file. The browser checks the type (JPEG, PNG, WebP or BMP) and the size (10 MB or less).
2. **Detect** uploads it to `/api/detect` along with the model, threshold and class selection.
3. The server decodes the image with OpenCV, which rejects corrupted files and anything over 8000 px. OpenCV also applies the **EXIF orientation**, so rotated phone photos are processed upright.
4. Ultralytics letterboxes the image to 640 px on its long side, runs inference, applies NMS and scales the boxes back to original-image pixels.
5. The engine filters by class, builds the summary and records the timings.
6. The browser draws the boxes on a canvas over the image. It scales them by `displayed width ÷ server width`, so they stay aligned at any window size.

### 7.2 Real-time webcam workflow

1. The camera starts only when the user presses **Start camera**. Permission errors are mapped to clear messages: denied, not found, in use, disconnected, unsupported browser.
2. Each iteration draws the current video frame to a canvas (at most 640 px wide), encodes it as JPEG and posts it to `/api/frame`.
3. **Backpressure.** The next frame is captured only after the previous response arrives. At most one request is in flight and frames never queue.
4. **Stale results.** A generation counter increases on every model change, camera stop or mode change. Responses from an older generation are discarded and in-flight requests are cancelled.
5. Leaving camera mode, stopping or closing the page stops every camera track.

### 7.3 Class filtering

The selectable classes come from the model itself: 80 for YOLO26n, 4,585 for YOLOE, and 4 for the gesture model.
- **All classes** sends no filter.
- **Only selected** sends the chosen list. An empty list is an explicit "no classes" choice: it returns no detections and the UI warns about it.
- The server rejects class names the model does not have.
- The filter is applied before the summary is built, so boxes, counts and downloads always agree.
- Switching models resets the filter, so an incompatible selection can't carry over.
- The YOLOE list is searchable and renders at most 100 rows at a time.

### 7.4 Performance measurement

| Metric | How it is measured |
|---|---|
| Model inference | `time.perf_counter()` around the model call, on the server (Roboflow: its reported `time`) |
| Server processing | From request parsing to response, on the server |
| Request round trip | `performance.now()` around `fetch` in the browser |
| Network & overhead | Round trip − server processing |
| Processed FPS | Frames the server actually finished in a sliding 3-second window. It is **not** `1 / inference time` |

### 7.5 Annotated downloads

`/api/annotate` receives the original image together with the detections already on screen, and draws them with OpenCV at full resolution. Because there is **no second inference**:
- the download always matches the display;
- a hosted model is never called twice.

### 7.6 Browser inference (static demo)

YOLO26n was exported to ONNX (opset 17, dynamic input size, 10 MB). The demo reproduces Ultralytics' predict pipeline:
1. **Letterbox:** resize to 640 px on the long side and pad to a multiple of 32 with grey (114). A 1280×934 photo therefore becomes a 640×480 tensor, not 640×640.
2. **Normalise:** RGB channels divided by 255, in NCHW layout.
3. **Decode:** read the `[1, 84, N]` output, take each candidate's best class, apply the threshold and convert centre/size to corners.
4. **Class-aware NMS** at IoU 0.5, then map back to original-image coordinates.

The export and decoding were first checked in Python:
- Ultralytics' own ONNX predictor and the manual pipeline gave **identical** results.
- The one-to-many head with NMS **exactly matched** the PyTorch model on four test images at two thresholds.
- The end-to-end NMS-free head did *not* match (for example, person 0.917 vs 0.871). That is why it was not used.

In the browser, on the CC0 street photo, the demo found the same 4 objects as the server. Confidences agreed within 0.01 (0.42/0.53/0.54/0.87 against 0.43/0.53/0.55/0.87). The small difference comes from the browser's image resizing.

### 7.8 Custom gesture model pipeline (prepared, not yet trained)

Because the hosted gesture model was weak (section 8.2), a custom detector was prepared: COCO-pretrained YOLO26n fine-tuned on the same CC BY 4.0 *rockpaperscissors* dataset.

1. **Acquisition.** The data comes either from Roboflow's export API with the owner's key, or from an unmodified mirror on GitHub Releases whose SHA-256 is checked. Every image is then checked against the committed manifest (`reports/dataset/manifest.csv`).
2. **Audit.** The audit covered all 1,203 images: 0 missing labels, 0 corrupted images, 0 invalid annotations. It found 124 near-duplicate pairs and inconsistent face labels. The original splits are unusable: validation contains only *paper* and test only *rock*.
3. **Leakage-aware split.** Images are grouped by source photo, near-duplicate hash and phone photo session (448 groups). Whole groups are then assigned deterministically (seed 42) to train/val/test (836/184/183 images). No group crosses splits, and every class is present in val and test.
4. **Training and evaluation.** `notebooks/ObjectLens_Custom_YOLO_Training.ipynb` trains at 416 px for up to 50 epochs (patience 12) with gesture-safe augmentation, resuming from Drive checkpoints. It picks the confidence operating point on validation and evaluates once on the held-out test set. Finally it exports ONNX and packages a checksummed artifact ZIP.

The pipeline code is in `objectlens/dataset.py` and `objectlens/training.py` and is covered by unit tests. The notebook ran end to end in a 1-epoch CPU smoke test. That run only checks the pipeline, so its numbers are not results. The real GPU run is still pending: on 23 December 2026, Colab's free tier refused a GPU because of usage limits. Details are in `docs/DATASET_REPORT.md` and `docs/TRAINING_REPORT.md`.

### 7.9 Technology stack

| Layer | Technology |
|---|---|
| Models | Ultralytics 8.4.254 (YOLO26n, YOLOE-11s-pf), Roboflow serverless API |
| Backend | Python 3.12, Flask 3.1, PyTorch 2.16 (CPU), OpenCV 5.1, NumPy, requests, python-dotenv |
| Frontend | HTML, CSS, vanilla JavaScript, Canvas 2D, MediaDevices API |
| Browser demo | ONNX (opset 17), ONNX Runtime Web 1.31.1 (WebAssembly) |
| Testing | pytest; Playwright browser checks |
| CI/CD | GitHub Actions (ruff, tests, demo build), GitHub Pages |

## 8. Experimental results

All results below come from real runs on one laptop: HP, AMD Ryzen 5 5600H, 15 GB RAM, CPU inference, Windows 11. They are measurements, not benchmarks.

### 8.1 Detection examples (YOLO26n, threshold 0.40)

| Image | Detections |
|---|---|
| CC0 street photo (1280×934) | person 0.87, person 0.55, bicycle 0.53, car 0.43 |
| The same photo stored rotated with EXIF orientation 6 | the same four detections (regression test tolerance: boxes within 12 px of the upright result) |
| CC0 "peace sign" photo (blurred person) | none at 0.40; at 0.25: person 0.37, person 0.34, baseball bat 0.25 (a false positive) |

YOLOE on the street photo found 6 classes, including handbag, necklace and SUV.

### 8.2 Gesture model (hosted)

| Test image | Result |
|---|---|
| Rock (photo) | rock 0.88, correct |
| Paper (photo) | labelled *rock* 0.39, wrong |
| Peace sign (two photos) | nothing detected, even at threshold 0.10 |

That is **1 of 4 still images correct**. A small sample like this cannot measure accuracy, but it shows the model is unreliable outside its training conditions. A live-webcam gesture test was attempted but could not run, because another application was holding the camera. Live gesture performance therefore remains **unverified**.

### 8.3 Performance

| Measurement | Result |
|---|---|
| YOLO26n via `/api/frame` (30 requests, 640×467 JPEG) | median inference **42 ms**, round trip 48 ms, **~20 processed FPS** |
| YOLO26n live in the browser UI (Chromium fake camera, same laptop) | **14.4 processed FPS** (10.2–10.6 before the optimisation in 8.4) |
| YOLOE-11s-pf on 640×480 webcam frames (engine loop, Phase 1) | ~200 ms median, 4.2 FPS |
| Gesture model | 59–66 ms inference reported by Roboflow, 1.4–1.8 s round trip |
| Browser demo YOLO26n (WebAssembly, single thread) | 200–330 ms per frame, ~4 FPS; first visit downloads ~25 MB |

### 8.4 Optimisation

Flask serves each request on a new thread, and PyTorch rebuilds its OpenMP worker pool for every new thread. Moving all predictions to one long-lived inference thread improved the same benchmark:

| | Median inference | Processed FPS |
|---|---|---|
| Before | 56–72 ms | 12.4–15.0 |
| After | 42 ms | 19.9–20.3 |

No accuracy-affecting settings were changed: input size and thresholds are the same.

### 8.5 Verification

| Check | Result |
|---|---|
| Automated tests (pytest) | 90 passed: 75 pure/mocked (including dataset and training pipeline) + 15 real local inference |
| GitHub Actions CI | passed on Ubuntu, CPU only |
| Local app browser checks | 43/43 passed in Edge |
| Static demo browser checks | 15/15 passed, both locally and on the live GitHub Pages site |

The browser checks covered:
- detection with all local models;
- class filter, confidence, PNG and JPEG downloads, EXIF images, model switching and stale results;
- camera start, stop, disconnect and permission denied;
- hosted throttling (mocked);
- offline server;
- responsive layouts at 1440, 1024 and 390 px;
- credential exposure.

The physical webcam was verified outside the browser through OpenCV, at 640×480. During the final browser test, Windows reported the camera as busy because another application held it. ObjectLens showed the correct "camera in use" message, but a live browser session on the physical camera was not completed.

## 9. Screenshots

| Screen | File |
|---|---|
| Image analysis (YOLO26n) | `docs/screenshots/image-analysis.jpg` |
| Open vocabulary (YOLOE) | `docs/screenshots/open-vocabulary.jpg` |
| Live camera (test camera feed) | `docs/screenshots/live-camera.jpg` |
| Model information | `docs/screenshots/model-info.jpg` |
| Camera permission denied | `docs/screenshots/camera-denied.jpg` |
| Mobile layout | `docs/screenshots/mobile.jpg` |
| Browser demo | `docs/screenshots/browser-demo.jpg` |

## 10. Limitations

1. **The custom model is not trained yet.** The models in the app are pretrained or trained by third parties. The custom training pipeline is complete and tested, but the GPU training run and its evaluation have not been done.
2. The gesture model was correct on only 1 of 4 still photos, and its live-webcam behaviour has not been verified.
3. The live browser session was tested with a simulated camera. The physical camera was busy during the final test.
4. The integrated models have no accuracy (mAP) evaluation, because they were not evaluated on a labelled test set. Confidence values are model scores, not accuracy.
5. YOLOE is too slow for smooth live video on this CPU, and its fine-grained labels can overlap.
6. The browser demo offers only YOLO26n and is single-threaded, because GitHub Pages cannot enable cross-origin isolation.
7. The Flask development server is intended for one local user.

## 11. Future scope

- Run the prepared notebook on a GPU, publish the trained gesture detector with its held-out test metrics (mAP, confusion matrix), and integrate it into the app and the browser demo.
- Measure mAP of the integrated models on a labelled COCO validation subset.
- Use WebGPU in the browser demo for faster inference.
- Add object tracking for stable IDs and counts across video frames.
- Package the local app with a production WSGI server for multi-user use.

## 12. Conclusion

ObjectLens shows a complete, honest object-detection application:
- three integrated models with clearly different trade-offs;
- correct boxes, labels and confidence scores;
- class filtering, summaries and annotated downloads;
- measured, clearly labelled performance figures;
- careful handling of errors, privacy and credentials.

The browser demo reproduces the local YOLO26n results almost exactly with independently implemented preprocessing and NMS, and it is deployed for free on GitHub Pages. A leakage-aware dataset split and a reproducible training notebook for a custom gesture model are ready. The main open issues are disclosed: the custom model still has to be trained on a GPU, the hosted gesture model is weak, and the live gesture and physical-camera browser tests remain to be done.

## 13. References and attribution

1. J. Redmon, S. Divvala, R. Girshick, A. Farhadi. *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016.
2. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
3. A. Wang et al. *YOLOE: Real-Time Seeing Anything.* arXiv:2503.07465, 2025.
4. Ultralytics documentation: YOLO26, YOLOE, export to ONNX. https://docs.ultralytics.com (code and weights AGPL-3.0).
5. Roboflow documentation: Serverless Hosted API. https://docs.roboflow.com
6. *rockpaperscissors* dataset and model by madhurrs-workspace, Roboflow Universe, CC BY 4.0. https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8
7. ONNX Runtime Web (MIT). https://onnxruntime.ai
8. Flask, OpenCV, NumPy, PyTorch: project documentation.
9. Sample photos: CC0, Wikimedia Commons / Unsplash (see `samples/README.md`).
10. Product idea inspired by https://github.com/madhurgrover-cs/yolo-object-detection. No code, UI or assets were copied.

The ObjectLens source code is licensed under AGPL-3.0. Third-party models, datasets and libraries remain under their own licenses.
