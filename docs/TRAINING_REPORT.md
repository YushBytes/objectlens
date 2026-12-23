# Training Report: ObjectLens Custom YOLO (gesture and face)

> **Status: Stage A, prepared and not yet trained.** The dataset is audited and re-split, and the training, evaluation and packaging code is tested. The notebook has been executed end to end in a local 1-epoch CPU *smoke test*. That run only checks the pipeline: its metrics are meaningless and are not reported here. The real results will be added after the notebook has been run on a GPU (Stage B).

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

## 3. How to run it (owner steps)

1. Open the notebook in Colab: https://colab.research.google.com/github/YushBytes/objectlens/blob/main/notebooks/ObjectLens_Custom_YOLO_Training.ipynb
2. **Runtime → Change runtime type → T4 GPU → Save.** Free GPUs are not guaranteed. If none is available, try again later; the notebook stops rather than training for hours on CPU.
3. *Optional* **Secrets:** click the 🔑 icon in the left sidebar → **Add new secret** → name `ROBOFLOW_API_KEY`, value = your key → switch on **Notebook access**. Without a key, the notebook downloads ObjectLens' unmodified CC BY 4.0 mirror from GitHub Releases. It checks the mirror's SHA-256, then checks every image against the manifest, so the data is identical.
4. **Runtime → Run all.** Allow Google Drive access when asked. Checkpoints go to `MyDrive/objectlens_training/`.
5. When it finishes, the browser downloads **`objectlens_custom_model_artifacts.zip`**. Copy it into the ObjectLens project folder and tell Claude Code it is there.

**If Colab disconnects:** reconnect, choose the GPU runtime again and **Run all**. The notebook finds `last.pt` in Drive and resumes from that epoch. Running it again after training has finished does not retrain; it moves on to evaluation.

**Estimated time on a free T4:** about **20–35 minutes** in total:
- about 2 min for setup and download;
- about 1 min for the audit and split;
- about 10–25 min for training (50 epochs or fewer with early stopping, 836 images at 416 px);
- a few minutes for evaluation, export and packaging.

This is an estimate, assuming a T4 and Colab's 2 vCPUs (mosaic augmentation is CPU-bound). For comparison, local CPU training here took about 40 s for one epoch on 10% of the data, so a full run on the laptop's CPU would take hours. That's why it is not done locally.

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

## 5. Verification done in Stage A

| Check | Result |
|---|---|
| Notebook executed top to bottom in a fresh kernel (local, smoke mode: 1 epoch, 10% of train, CPU) | 19/19 code cells ran, 0 errors |
| Resume after an interrupted run (killed after epoch 1 of 3, then resumed) | continued and finished epochs 2–3 |
| Re-running a finished run | detected and skipped (without this guard, Ultralytics would silently start an unrelated default training) |
| Packaging and checksum verification | 65 files, checksums OK, 0 credential occurrences |
| ONNX export of the fine-tuned model | `[batch, 3, h, w] → [batch, 8, anchors]`, the same layout the browser demo decodes |

## 6. Results

*Pending Stage B: genuine GPU training artifacts.*

On 23 December 2026 the notebook was opened in Colab with a T4 runtime selected. Colab's free tier refused a GPU because of usage limits, and no paid compute was used. Training on a CPU runtime was not attempted, because the notebook deliberately stops there. **No trained weights, metrics or evaluation graphs exist yet**, and nothing from the smoke test is reported as a result.
