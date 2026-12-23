# Dataset Report: ObjectLens gesture and face detector

The numbers in this report come from `python -m objectlens.dataset prepare --face-check` run on the actual downloaded export. The machine-readable results are in [`reports/dataset/`](../reports/dataset):

| File | Contents |
|---|---|
| `audit.json` | Full audit results |
| `split_report.json` | Split configuration and per-split statistics |
| `manifest.csv` | Every image, with its group, split, original split, source name, SHA-256 and per-class counts |
| `*.png`, `*.jpg` | The figures shown below |

## 1. Source and license

| | |
|---|---|
| Dataset | **rockpaperscissors** by *madhurrs-workspace*, Roboflow Universe |
| URL | https://universe.roboflow.com/madhurrs-workspace/rockpaperscissors-szdkh-ipbu8 |
| Version | 1 ("2026-12-22 6:41pm"), export format `yolov5pytorch` (YOLO txt labels) |
| License | **CC BY 4.0**, per project metadata from the Roboflow API and the export's `data.yaml` |
| Attribution | Required. Credit "rockpaperscissors by madhurrs-workspace (Roboflow Universe), CC BY 4.0" |
| Preprocessing | Auto-orientation only. The export README says "No image augmentation techniques were applied." |
| Download | Official Roboflow REST export API, using the owner's key. Export ZIP SHA-256: `dab1a7e2feb8979f…` (full hash in `SOURCE.json`) |

- The images and labels are **not committed** to this repository. `datasets/` is git-ignored. Anyone can re-download them with the notebook, either from Roboflow or from the unmodified CC BY 4.0 mirror attached to the GitHub release [`dataset-rps-v1`](https://github.com/YushBytes/objectlens/releases/tag/dataset-rps-v1). The mirror's release notes carry the attribution, and the notebook checks its SHA-256 (`92bb59fc…`).
- The annotated sample figures in `reports/dataset/` contain dataset images, redistributed under CC BY 4.0 with the attribution above.
- The dataset was neither created nor annotated by ObjectLens.

## 2. Integrity checks (all 1,203 images)

| Check | Result |
|---|---|
| Images / label files | 1,203 / 1,203 (every image has a label file) |
| Missing labels | 0 |
| Empty labels (negative images) | 0 (the dataset has no background-only images) |
| Corrupted images | 0 |
| Invalid annotations: format, class ID, non-positive size, not normalised, outside the image | 0 |
| Exact duplicate files (SHA-256) | 0 |
| Classes (ID order) | 0 `face`, 1 `paper`, 2 `peace-sign`, 3 `rock` |
| Image size | **every image is 416×416**. They were resized before upload, so original resolution and aspect ratio are lost |

## 3. Content statistics

| Class | Objects | Share |
|---|---|---|
| rock | 590 | 39.5% |
| paper | 421 | 28.2% |
| peace-sign | 307 | 20.5% |
| face | 177 | 11.8% |
| **total** | **1,495** | |

- **Objects per image:**
  - 1 object: 1,054 images
  - 2 objects: 87
  - 3 objects: 34
  - 4 objects: 15
  - 5 objects: 6
  - 6 objects: 1
  - 11–12 objects: 6
- **Box area as a fraction of the image:**
  - median 0.21, with the middle half between 0.13 and 0.31;
  - smallest 0.004, largest 0.91.

  Most boxes are large, close-up hands.
- **Class imbalance:** about 3.3 rock boxes for every face box. Face is the rarest class, with 177 boxes in 130 images.

![Image and box statistics](../reports/dataset/image_and_box_statistics.png)
![Annotated samples, 4 per class](../reports/dataset/annotated_samples.jpg)

## 4. Problems found

1. **The original splits are unusable for evaluation.**

   | Split | Images | Classes present |
   |---|---|---|
   | valid | 198 | paper only |
   | test | 142 | rock only |
   | train | 863 | all four classes |

   Every face and peace-sign annotation is in train. Metrics computed on the original validation or test split say nothing about three of the four classes.

   ![Original split](../reports/dataset/original_split_class_distribution.png)

2. **Leakage between the original splits:**
   - There are 124 near-duplicate image pairs (dHash Hamming distance ≤ 6 of 64 bits), and 36 of them cross the original splits.
   - In total, 42 source groups (defined in section 5) span more than one original split.
   - Separately, 121 files are extra copies of an already-present original upload. Roboflow re-encoded them, so they are not byte-identical.

   ![Near-duplicate examples](../reports/dataset/near_duplicate_examples.jpg)

3. **Inconsistent face annotation.**
   - OpenCV's YuNet face detector (MIT, opencv_zoo) found a face in **82 images that have no `face` box**.
   - YuNet is only a rough checker here: it found faces in just 66 of the 130 images that do have `face` labels, and it also fires on some hands.
   - Manual review of 12 random candidates: 7 were YuNet false positives on hands, but **5 contained real unlabelled faces**. Those were small, often masked people in the background, and faces on a laptop screen.
   - So the dataset seems to label prominent faces only. Roughly a third of the 82 candidates may contain unlabelled faces. That is an estimate from a 12-image sample, not a measurement.
   - **Effect:** a model that correctly detects a background face is scored as a false positive, and face recall and precision on this data may understate real-world behaviour. Labels were **not** edited without approval.

   ![Face review sample: magenta boxes are YuNet, others are dataset labels](../reports/dataset/face_review_sample.jpg)

4. **Limited diversity:**
   - All images are 416 px squares.
   - Many images come from a few long phone photo sessions; the largest session-group has 219 images.
   - There are no background-only negatives.

## 5. Leakage-aware re-split

Images are merged into **groups** (union-find) when any of these is true:

| Reason | Merges |
|---|---|
| same original upload name (the part before `_jpg.rf.<hash>`) | 121 |
| near-duplicate image (dHash distance ≤ 6) | 103 |
| same phone photo session (`IMGyyyymmddhhmmss` taken ≤ 120 s apart, chained) | 531 |

The result is **448 groups**; the largest have 219, 32, 30 and 28 images.

**A group never crosses splits.** Groups are assigned with a deterministic greedy algorithm (seed 42): rarest classes first, and each group goes to the split furthest below its 70/15/15 target share for that group's classes.

| Split | Images | Share | Groups | face | paper | peace-sign | rock |
|---|---|---|---|---|---|---|---|
| train | 836 | 69.5% | 226 | 134 | 298 | 213 | 412 |
| val | 184 | 15.3% | 114 | 24 | 61 | 47 | 88 |
| test | 183 | 15.2% | 108 | **19** (16 images) | 62 | 47 | 90 |

- Groups crossing splits: **0**. No images were excluded, because nothing was invalid.
- Validation is used for early stopping and for choosing the confidence operating point. The test set is used only once, for the final evaluation.
- Validation and test images are **not augmented**. Augmentation happens on the fly during training, on train images only.
- **Weakness:** test has only 19 face boxes, so face metrics have wide uncertainty.

![ObjectLens split](../reports/dataset/objectlens_split_class_distribution.png)

## 6. Reproducing

```powershell
python -m objectlens.dataset prepare --data datasets/rps_v1_raw --out datasets/objectlens_gestures `
       --report reports/dataset --seed 42 --face-check
```

`tests/test_dataset.py` checks the label parser, the grouping and split logic on synthetic data, and the committed manifest. The manifest must have no group in two splits, no duplicate hashes, and every class in both val and test.
