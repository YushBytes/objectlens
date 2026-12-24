# Training Report: ObjectLens Custom YOLO (gesture and face)

> **Status:** The full 50-epoch CPU run and held-out evaluation finished on 24 December 2026. The selected checkpoint is from epoch 42. Public checkpoints and aggregate metrics are available in the [GitHub release](https://github.com/YushBytes/objectlens/releases/tag/gesture-model-v1). The local artifact ZIP also contains training logs and evaluation plots.

## 1. Method

- **Task:** detect `face`, `paper`, `peace-sign` and `rock` with bounding boxes.
- **Approach: transfer learning.** Training starts from the official Ultralytics **YOLO26n** checkpoint pretrained on COCO (2.4 M parameters, 5.3 MB) and fine-tunes all of its layers on the gesture data. It is not trained from scratch: the pretrained backbone already encodes general visual features, which matters with only 836 training images.
- **Data:** the leakage-aware split described in [DATASET_REPORT.md](DATASET_REPORT.md): 836 train, 184 val and 183 test images, with groups never crossing splits.
- **Model selection:** Ultralytics keeps `best.pt` by its validation fitness score, which is weighted mainly towards mAP50-95. Early stopping triggers after 12 epochs without improvement.
- **Test policy:** the test split is never used for training decisions. The confidence operating point used for image-level analysis is the best mean F1 **on validation**, then applied unchanged to test.

## 2. Configuration (`objectlens/training.py → TRAIN_CONFIG`)

| Setting | Value | Reason |
|---|---|---|
| base model | `yolo26n.pt` (COCO) | lightweight; runs in real time on CPU and in the browser demo |
| imgsz | 416 | every dataset image is natively 416×416, so 640 would only upscale |
| epochs / patience | 50 / 12 | small dataset; early stopping prevents overfitting |
| batch | 32 on GPU (8 on CPU) | fits a 15 GB T4 comfortably |
| optimizer | `auto` (Ultralytics chooses by run length) | official default |
| seed / deterministic | 42 / true | reproducibility |
| amp | true on CUDA | mixed precision, faster on T4 |
| save_period | 5 | extra checkpoints for recovery |
| hsv_h / hsv_s / hsv_v | 0.015 / 0.5 / 0.4 | lighting and skin-tone variation |
| degrees / translate / scale | 10 / 0.1 / 0.4 | moderate pose, position and distance changes |
| fliplr / flipud | 0.5 / 0.0 | left and right hands make the same gesture; upside-down hands are unrealistic |
| mosaic / close_mosaic | 1.0 / 10 | standard YOLO augmentation, switched off for the last 10 epochs |
| mixup / copy_paste / shear / perspective | 0 | would distort the shapes that define a gesture |

The dataset contains no pre-applied augmentation, so augmentation is applied only once, on the fly, to training images.

## 3. Review or reproduce the run

Open the [training notebook](../notebooks/ObjectLens_Custom_YOLO_Training.ipynb) and leave the mode at `review` to present the completed experiment. Running it locally reads the original archive at `runs/objectlens/objectlens_custom_model_artifacts.zip` and shows the saved history, test metrics, and plots. Set `OBJECTLENS_ARCHIVE` if the ZIP lives elsewhere. The notebook also records the published results in Markdown for readers who open it on GitHub.

To reproduce the experiment, select `train` in the first code cell. In a local checkout, use the project virtual environment with the development requirements installed. In [Colab](https://colab.research.google.com/github/YushBytes/objectlens/blob/main/notebooks/ObjectLens_Custom_YOLO_Training.ipynb), select a T4 GPU runtime and allow Drive access. Colab resumes from checkpoints in `MyDrive/objectlens_training/`. The local notebook writes a separate run to `runs/notebook_train/`.

The notebook can use a local dataset or download the checksum-verified CC BY 4.0 mirror. Set `OBJECTLENS_DATASET_DIR` for a local YOLO export, or use `ROBOFLOW_API_KEY` in Colab Secrets for Roboflow acquisition. It verifies the images against the committed manifest before preparing the split.

Choose `smoke` to test the workflow with one epoch and 10% of the training images. The finished release used all 836 training images and took about 3 hours and 50 minutes on the local CPU.

## 4. What the artifact ZIP contains

| Path | Content |
|---|---|
| `weights/best.pt`, `weights/last.pt` | trained checkpoints |
| `weights/best.onnx` | ONNX export: dynamic shape, opset 17, output `[1, 8, N]` (4 box + 4 class scores), NMS done by the app |
| `train/args.yaml`, `train/results.csv`, `train/plots/*` | exact configuration, per-epoch log, Ultralytics curves |
| `eval/metrics.json` | val and test precision, recall, F1, mAP50, mAP50-95, per-class P/R/AP, confusion matrices, latency, size |
| `eval/val/*`, `eval/test/*` | PR, F1, P and R curves, confusion matrices (raw and normalised), batch predictions |
| `eval/test_examples_correct.jpg`, `..._incorrect.jpg` | ground truth (green) against predictions (red) |
| `eval/test_per_image.json` | per-image TP, FP, misses and wrong classes at the validation-chosen confidence |
| `dataset/*` | audit, split report, manifest, `data.yaml`, EDA figures |
| `class_mapping.json`, `training_meta.json`, `versions.json`, `MODEL_CARD.md` | classes, wall time, hardware, library versions, model card |
| `SHA256SUMS.txt` | a checksum for every file, checked with `python -m objectlens.training verify <zip>` |

It contains no credentials. The notebook reads the key from Colab Secrets and never prints or saves it.

### Install the finished checkpoints

1. Run `python -m objectlens.training verify objectlens_custom_model_artifacts.zip` from the project root.
2. Extract the package and copy its `weights/best.pt` to `weights/objectlens-gestures.pt`. Restart Flask and select **Hand gestures (local)**.
3. For a static build, run `python scripts/build_demo.py --gesture-onnx <extracted-directory>/weights/best.onnx`. This enables the same mode in `build/demo` and keeps frames and images in the browser.

The hosted Roboflow model remains a separate selection. The full run's local ZIP is at `runs/objectlens/objectlens_custom_model_artifacts.zip`.

## 5. Notebook checks

| Check | Result |
|---|---|
| Review mode loaded the original full-run archive | Matched the 50 epoch records, the best validation epoch, and the held-out results |
| Fresh local smoke run with one epoch and 10% of the training images | Rebuilt the split, trained, evaluated, exported ONNX, and verified the package |
| Resume after an interrupted run (killed after epoch 1 of 3, then resumed) | continued and finished epochs 2–3 |
| Re-running a finished run | detected and skipped (without this guard, Ultralytics would silently start an unrelated default training) |
| Packaging and checksum verification | 65 files, checksums OK, 0 credential occurrences |
| ONNX export of the fine-tuned model | `[batch, 3, h, w] → [batch, 8, anchors]`, the same layout the browser demo decodes |

## 6. Results

The run used all 836 training images at 416 px, with seed 42. It took about 3 hours and 50 minutes on an AMD Ryzen 5 5600H CPU. Checkpoint selection used the 184-image validation split. The table below uses the separate 183-image test split.

| Class | Test instances | Precision | Recall | AP@0.50 | AP@0.50–0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| face | 19 | 88.81% | 94.74% | 98.50% | 59.66% |
| paper | 62 | 97.77% | 100.00% | 100.00% | 81.74% |
| peace-sign | 47 | 95.93% | 68.09% | 88.32% | 48.41% |
| rock | 90 | 87.10% | 82.55% | 83.80% | 40.12% |
| **Macro average** | **218** | **92.40%** | **86.34%** | **92.66%** | **57.48%** |

The harmonic mean of the reported precision and recall is 89.27%. At the separate, validation-selected confidence threshold of 0.367 and a box IoU threshold of 0.50, 156 of 183 images had every detection correct. The image-level audit counted 190 true positives, 21 unmatched predictions, 26 missed objects, and 2 wrong-class matches.

Peace-sign had the lowest recall. Rock had the lowest AP across the full range of IoU thresholds. Face has only 19 test instances, and the dataset has inconsistently labelled faces. The test results describe this dataset and camera conditions.

## 7. App and browser verification

The installed Flask checkpoint and the ONNX checkpoint in the local browser build matched the checksums in the artifact ZIP. On three held-out photos, one matching detection for each of the four classes had identical displayed box coordinates and confidence scores in both runtimes. Both interfaces also passed image upload, annotated PNG download, and simulated webcam detection with **Hand gestures (local)** selected. The Python suite passed all 90 tests with the model installed.
