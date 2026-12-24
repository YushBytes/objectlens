# ObjectLens

> See what a webcam or uploaded photo contains, with real-time bounding boxes, confidence scores, and object counts in your browser.

![ObjectLens browser demo analyzing a street photo, showing detections, and filtering to people](docs/demo.gif)

**[Try the live demo](https://yushbytes.github.io/objectlens/)** · Detect common objects, search a wider vocabulary, or select **Hand gestures (local)**. All three modes process photos and camera frames in your browser. The default model and browser runtime download about 25 MB on the first visit.

## Features

- Detect objects from a live webcam or a JPEG, PNG, WebP, or BMP image up to 10 MB.
- Keep local webcam results steadier by confirming each detection across two consecutive frames.
- Adjust the confidence threshold and filter results by class.
- Inspect bounding boxes, per-class counts, confidence scores, inference time, and processed FPS.
- Download an annotated PNG or JPEG at the image’s original resolution.

| Detection mode | Model | Where it runs |
| --- | --- | --- |
| Common objects | YOLO26n, 80 COCO classes | Local app and browser demo |
| Open vocabulary | YOLOE-11s prompt-free, 4,585 built-in classes | Local app and live browser demo |
| Hand gestures | Roboflow-hosted YOLO26s, four classes covering face, rock, paper, and peace sign | Through the local app with a Roboflow API key |
| Hand gestures (local) | ObjectLens fine-tuned YOLO26n for face, paper, peace sign, and rock | Live browser demo and local app with the downloaded checkpoint |

The custom gesture detector completed 50 training epochs and reached **92.66% mAP@0.50** and **57.48% mAP@0.50–0.95** on 183 held-out images. The training report covers per-class results and limitations. [Training report](docs/TRAINING_REPORT.md) · [Dataset report](docs/DATASET_REPORT.md) · [Colab notebook](notebooks/ObjectLens_Custom_YOLO_Training.ipynb)

## Tech Stack

| Layer | Tools |
| --- | --- |
| Frontend | HTML, CSS, vanilla JavaScript, Canvas 2D, MediaDevices |
| Backend | Python 3.12, Flask, OpenCV, NumPy |
| Inference | PyTorch, Ultralytics YOLO, Roboflow Serverless |
| Browser demo | ONNX Runtime Web, WebAssembly, GitHub Pages |
| Testing and CI | pytest, Playwright, Ruff, GitHub Actions |

## Getting Started

### Prerequisites

- Git and Python 3.12
- A modern browser and a webcam if you want to use live detection
- Internet access for setup and the first download of each local model

### Installation

**Windows (PowerShell)**

```powershell
git clone https://github.com/YushBytes/objectlens.git
cd objectlens
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe app.py
```

**macOS and Linux**

```bash
git clone https://github.com/YushBytes/objectlens.git
cd objectlens
python3.12 -m venv .venv
source .venv/bin/activate
if [ "$(uname)" = "Linux" ]; then
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
  python -m pip install torch torchvision
fi
python -m pip install -r requirements.txt
cp .env.example .env
python app.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The local models can run on a CPU and download their weights into `weights/` on first use.

To enable **Hand gestures (local)** in Flask, download `objectlens-gestures.pt` from the release, place it in `weights/`, and restart the app. The release also includes the ONNX checkpoint for browser builds. [Gesture model release](https://github.com/YushBytes/objectlens/releases/tag/gesture-model-v1)

## Environment Variables

Configure overrides in your local `.env` using the tracked [.env.example](.env.example) as a reference. The two local models work with the default settings.

| Variable | When to set it |
| --- | --- |
| `ROBOFLOW_API_KEY` | Required for Hand gestures. Flask uses the key server-side. |
| `ROBOFLOW_MODEL_ID` | Optional replacement for the default hosted gesture model. |
| `ROBOFLOW_CLASSES` | Optional comma-separated class names for a replacement hosted model. |
| `OBJECTLENS_COCO_WEIGHTS` | Optional override for the default `yolo26n.pt` weights. |
| `OBJECTLENS_OPEN_WEIGHTS` | Optional override for the default `yoloe-11s-seg-pf.pt` weights. |
| `OBJECTLENS_GESTURE_WEIGHTS` | Optional path to a trained ObjectLens PyTorch checkpoint. Defaults to `weights/objectlens-gestures.pt`. |
| `PORT` | Optional override for the local server port, which defaults to `8765`. |

Restart the local server after editing `.env`. Keep credentials in your git-ignored `.env`. Hand gestures sends selected images or frames to Roboflow and uses API credits.

## Usage

1. Select a detection model and set a confidence threshold. Use **Only selected** to filter by class.
2. For **Live camera**, click **Start camera** and allow camera access. With Hand gestures, also click **Start hosted detection**. For **Image analysis**, choose or drop in a photo and click **Detect objects**.
3. Review the results and, for a still image, click **Download** to save the annotated output.

In the [live browser demo](https://yushbytes.github.io/objectlens/), choose **Hand gestures (local)** to try the trained model. The gesture checkpoint and the larger Open vocabulary model each download when you first run detection with that mode.

## Screenshots

| Image analysis | Live camera |
| --- | --- |
| ![Image analysis with detection boxes and per-class counts](docs/screenshots/image-analysis.jpg) | ![Live camera view with detected objects and processed FPS](docs/screenshots/live-camera.jpg) |

| Model information | Mobile |
| --- | --- |
| ![Model information panel explaining available detectors](docs/screenshots/model-info.jpg) | ![ObjectLens on a narrow mobile screen](docs/screenshots/mobile.jpg) |

## Folder Structure

```text
objectlens/
├── app.py           Flask app and API
├── objectlens/      Inference, dataset preparation, and training
├── templates/       HTML interface
├── static/          JavaScript, CSS, and logo
├── demo/            In-browser inference adapter
├── scripts/         Static demo build
├── notebooks/       Colab training notebook
├── reports/        Dataset audit and split artifacts
├── samples/         Sample photos
├── tests/           pytest and Playwright checks
├── docs/            Demo GIF, screenshots, and project reports
├── .env.example     Example configuration
└── README.md
```

[Project report and performance measurements](docs/PROJECT_REPORT.md) · [Viva and demonstration guide](docs/VIVA_GUIDE.md)

## Contributing

Use an issue to propose a substantial change. For a pull request, describe the change and how you verified it. Run the test suite from the repo root with the project’s virtual environment active.

```bash
python -m pytest -q
```

The suite covers API validation, mocked Roboflow responses, real local YOLO26n inference, and dataset and training helpers. The separate [local browser checks](tests/e2e_browser.py) and [static demo checks](tests/e2e_demo.py) document their respective Playwright setup.

## License

The ObjectLens source code is licensed under [AGPL-3.0](LICENSE). Ultralytics code and pretrained weights follow Ultralytics’ AGPL-3.0 or Enterprise terms. The gesture dataset is CC BY 4.0. Brian Test published the [original rockpaperscissors dataset](https://universe.roboflow.com/brian-test/rockpaperscissors-szdkh), and ObjectLens uses the [copy in madhurrs-workspace](https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8).

ONNX Runtime Web and the YuNet detector used for the dataset audit are MIT-licensed. The sample photos are CC0. The [sample photo credits](samples/README.md) include the image used in the demo GIF.

The project idea was inspired by [madhurgrover-cs/yolo-object-detection](https://github.com/madhurgrover-cs/yolo-object-detection).

## Author

**Ayush Rahul Bidwai** · [GitHub](https://github.com/YushBytes)

Academic project *Real-Time Object Detection Using YOLO and Roboflow*.
