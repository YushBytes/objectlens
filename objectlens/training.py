"""Fine-tuning, evaluation, export and packaging for the ObjectLens custom gesture model.

    python -m objectlens.training train    --data datasets/objectlens_gestures/data.yaml --project runs/objectlens
    python -m objectlens.training evaluate --weights runs/objectlens/gestures/weights/best.pt \
                                           --data datasets/objectlens_gestures/data.yaml --out runs/objectlens/eval
    python -m objectlens.training package  --run runs/objectlens/gestures --eval runs/objectlens/eval \
                                           --reports reports/dataset --out objectlens_custom_model_artifacts.zip

Used by notebooks/ObjectLens_Custom_YOLO_Training.ipynb. Imports nothing from the Flask app.
"""
import argparse
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

BASE_MODEL = "yolo26n.pt"   # pretrained COCO checkpoint (transfer learning, not training from scratch)
RUN_NAME = "gestures"
# Images in the dataset are natively 416x416; training at 640 would only upscale them.
TRAIN_CONFIG = {
    "imgsz": 416,
    "epochs": 50,
    "patience": 12,         # early stopping on validation fitness
    "batch": 32,            # reduced automatically on CPU
    "seed": 42,
    "deterministic": True,
    "optimizer": "auto",
    "cos_lr": False,
    "amp": True,            # mixed precision on CUDA
    "workers": 2,
    "save_period": 5,       # extra checkpoints for recovery
    "plots": True,
    # gesture-safe augmentation: colour, scale, shift, small rotation; left/right hands are the same gesture
    "hsv_h": 0.015, "hsv_s": 0.5, "hsv_v": 0.4,
    "degrees": 10.0, "translate": 0.1, "scale": 0.4, "shear": 0.0, "perspective": 0.0,
    "fliplr": 0.5, "flipud": 0.0,
    "mosaic": 1.0, "close_mosaic": 10, "mixup": 0.0, "copy_paste": 0.0,
}
GESTURE_IOU = 0.5


def device_info():
    import torch
    info = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 1e9, 1), cuda=torch.version.cuda)
    else:
        info["cpu"] = platform.processor() or "unknown"
    import ultralytics
    info["ultralytics"] = ultralytics.__version__
    return info


def _finished(ckpt):
    """Ultralytics stores epoch=-1 in the final checkpoint of a completed (or early-stopped) run."""
    import torch
    return torch.load(str(ckpt), map_location="cpu", weights_only=False).get("epoch", -1) == -1


def train(data, project, name=RUN_NAME, resume=True, **overrides):
    """Fine-tune YOLO26n. If a previous run left weights/last.pt, training resumes from it."""
    from ultralytics import YOLO
    import torch
    project = Path(project).resolve()  # relative paths would be nested under Ultralytics' global runs_dir
    last = project / name / "weights" / "last.pt"
    t0 = time.time()
    resuming = resume and last.exists()
    if resuming and _finished(last):
        # Ultralytics would otherwise start an unrelated default training when "resuming" a finished run.
        print(f"Training in {last.parent.parent} already finished; nothing to resume.")
        return None, last.parent.parent
    if resuming:
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        results = model.train(resume=True)
    else:
        cfg = {**TRAIN_CONFIG, **overrides}
        if not torch.cuda.is_available():
            cfg.update(amp=False, batch=min(cfg["batch"], 8), workers=0)
        local = Path(__file__).resolve().parent.parent / "weights" / BASE_MODEL
        model = YOLO(str(local) if local.exists() else BASE_MODEL)  # official checkpoint, downloaded if needed
        results = model.train(data=str(Path(data).resolve()), project=str(project), name=name, exist_ok=True, **cfg)
    run = Path(model.trainer.save_dir)
    meta = {"wall_time_s": round(time.time() - t0, 1), "device": device_info(), "base_model": BASE_MODEL,
            "resumed": resuming}
    prev = run / "training_meta.json"
    if prev.exists() and meta["resumed"]:
        old = json.loads(prev.read_text())
        meta["wall_time_s"] += old.get("wall_time_s", 0)
    (run / "training_meta.json").write_text(json.dumps(meta, indent=1))
    return results, run


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, pred, iou_thr=0.5):
    """Greedy one-to-one matching of (cls, x1, y1, x2, y2) ground truth to (cls, conf, x1, y1, x2, y2)
    predictions. Returns (true positives, false positives, misses, wrong-class) counts."""
    used, tp, wrong = set(), 0, 0
    for p in sorted(pred, key=lambda p: -p[1]):
        best, bi = 0.0, None
        for i, g in enumerate(gt):
            if i in used:
                continue
            v = _iou(p[2:], g[1:])
            if v > best:
                best, bi = v, i
        if bi is not None and best >= iou_thr:
            used.add(bi)
            if gt[bi][0] == p[0]:
                tp += 1
            else:
                wrong += 1
    return {"tp": tp, "fp": len(pred) - tp - wrong, "missed": len(gt) - len(used), "wrong_class": wrong}


def _yolo_boxes(label_path, w, h):
    out = []
    if Path(label_path).exists():
        for line in Path(label_path).read_text().splitlines():
            if line.strip():
                c, xc, yc, bw, bh = line.split()
                xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
                out.append((int(c), xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2))
    return out


def evaluate(weights, data, out, conf_op=None):
    """Held-out test evaluation with Ultralytics' validator plus our own image-level error analysis."""
    import cv2
    from ultralytics import YOLO
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    imgsz = int(model.overrides.get("imgsz", TRAIN_CONFIG["imgsz"]))
    names = [model.names[i] for i in sorted(model.names)]
    res = {}
    for split in ("val", "test"):
        r = model.val(data=str(Path(data).resolve()), split=split, imgsz=imgsz, batch=16, conf=0.001,
                      end2end=False, iou=GESTURE_IOU,
                      plots=True, project=str(out.resolve()), name=split, exist_ok=True, verbose=False)
        b = r.box
        f1 = np.asarray(b.f1_curve).mean(0) if len(np.asarray(b.f1_curve)) else np.array([0])
        px = np.linspace(0, 1, len(f1))
        best_i = int(f1.argmax())
        res[split] = {
            "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
            "f1": round(float(2 * b.mp * b.mr / (b.mp + b.mr)) if b.mp + b.mr else 0.0, 4),
            "f1_confidence_operating_point": round(float(px[best_i]), 3),
            "map50": round(float(b.map50), 4), "map50_95": round(float(b.map), 4),
            "per_class": {names[c]: {"precision": round(float(b.p[i]), 4), "recall": round(float(b.r[i]), 4),
                                      "ap50": round(float(b.ap50[i]), 4), "ap50_95": round(float(b.ap[i]), 4)}
                          for i, c in enumerate(b.ap_class_index)},
            "speed_ms_per_image": {k: round(v, 2) for k, v in r.speed.items()},
            "confusion_matrix": r.confusion_matrix.matrix.astype(int).tolist(),
            "confusion_matrix_labels": names + ["background"],
        }
    op = conf_op if conf_op is not None else res["val"]["f1_confidence_operating_point"]  # chosen on val, not test

    # image-level analysis on the test split at the validation-chosen operating point
    declared = yaml.safe_load(Path(data).read_text()).get("path")
    root = Path(declared) if declared and Path(declared).is_absolute() else Path(data).resolve().parent
    test_dir = root / "test" / "images"
    per_image, totals, latencies = [], {"tp": 0, "fp": 0, "missed": 0, "wrong_class": 0}, []
    correct, incorrect = [], []
    for ip in sorted(test_dir.iterdir()):
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        gt = _yolo_boxes(root / "test" / "labels" / (ip.stem + ".txt"), w, h)
        t = time.perf_counter()
        p = model.predict(img, imgsz=imgsz, conf=op, end2end=False, iou=GESTURE_IOU, verbose=False)[0]
        latencies.append((time.perf_counter() - t) * 1000)
        pred = [(int(c), float(s), *bx) for bx, s, c in zip(p.boxes.xyxy.tolist(), p.boxes.conf.tolist(), p.boxes.cls.tolist())]
        m = match(gt, pred)
        for k in totals:
            totals[k] += m[k]
        per_image.append({"file": ip.name, **m})
        (correct if m["fp"] == m["missed"] == m["wrong_class"] == 0 else incorrect).append((ip, gt, pred))
    for label, items in (("correct", correct), ("incorrect", incorrect)):
        _example_grid(items[:12], names, out / f"test_examples_{label}.jpg")
    res["test_image_level"] = {"confidence": op, "iou": 0.5, **totals, "images": len(per_image),
                               "images_fully_correct": len(correct)}
    res["latency_ms_per_image_predict"] = {"median": round(float(np.median(latencies)), 2),
                                           "p90": round(float(np.percentile(latencies, 90)), 2)}
    res["model_file_mb"] = round(Path(weights).stat().st_size / 1e6, 2)
    res["imgsz"] = imgsz
    res["classes"] = names
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    (out / "test_per_image.json").write_text(json.dumps(per_image, indent=1))
    return res


def _example_grid(items, names, path):
    import cv2
    tiles = []
    for ip, gt, pred in items:
        img = cv2.imread(str(ip))
        for c, *b in gt:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 2)
            cv2.putText(img, f"GT {names[c]}", (int(b[0]) + 3, int(b[3]) - 6), 0, 0.5, (0, 200, 0), 2)
        for c, s, *b in pred:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 230), 2)
            cv2.putText(img, f"{names[c]} {s:.2f}", (int(b[0]) + 3, int(b[1]) + 16), 0, 0.5, (0, 0, 230), 2)
        tiles.append(cv2.resize(img, (320, 320)))
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def export_onnx(weights, imgsz=TRAIN_CONFIG["imgsz"]):
    """ONNX export matching the browser demo pipeline (one-to-many head + NMS in JS, dynamic shape)."""
    from ultralytics import YOLO
    return Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, end2end=False, dynamic=True, opset=17, simplify=True))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


MODEL_CARD = """# ObjectLens Custom YOLO: gesture and face detector

- **Base model:** Ultralytics YOLO26n pretrained on COCO, fine-tuned (transfer learning, not trained from scratch).
- **Classes:** {classes}
- **Training data:** "rockpaperscissors" by madhurrs-workspace on Roboflow Universe (CC BY 4.0), re-split by
  ObjectLens into leakage-aware train/val/test groups (see dataset manifest and split report).
- **Input size:** {imgsz} px. **Epochs run:** {epochs}. **Device:** {device}. **Training time:** {minutes} min.
- **Test results (held-out split):** precision {p}, recall {r}, mAP50 {map50}, mAP50-95 {map}.
  Per-class results are in metrics.json. Test 'face' has few samples and its metrics are noisy.
- **Intended use:** academic demonstration of hand-gesture (rock, paper, peace-sign) and face detection in ObjectLens.
- **Limitations:** small dataset (1,203 images at 416x416), inconsistent face annotation (background and on-screen
  faces often unlabelled), limited diversity of people and settings. Confidence scores are not accuracy.
- **Licenses:** weights derived from Ultralytics YOLO26n (AGPL-3.0); training data CC BY 4.0 (attribution above).
"""


def package(run, eval_dir, reports, out_zip, data=None):
    """Bundle weights, ONNX, configs, logs, metrics, plots, dataset reports, versions and checksums."""
    run, eval_dir, reports = Path(run), Path(eval_dir), Path(reports)
    best = run / "weights" / "best.pt"
    onnx = export_onnx(best)
    metrics = json.loads((eval_dir / "metrics.json").read_text())
    meta = json.loads((run / "training_meta.json").read_text()) if (run / "training_meta.json").exists() else {}
    args = yaml.safe_load((run / "args.yaml").read_text())
    if "resume" in args:
        meta["resumed"] = bool(args["resume"])
    epochs_run = sum(1 for line in (run / "results.csv").read_text().splitlines()[1:] if line.strip())
    t = metrics["test"]
    card = MODEL_CARD.format(classes=", ".join(metrics["classes"]), imgsz=metrics["imgsz"], epochs=epochs_run,
                             device=meta.get("device", {}).get("gpu", meta.get("device", {}).get("cpu", "unknown")),
                             minutes=round(meta.get("wall_time_s", 0) / 60, 1), p=t["precision"], r=t["recall"],
                             map50=t["map50"], map=t["map50_95"])
    files = {"weights/best.pt": best, "weights/last.pt": run / "weights" / "last.pt", "weights/best.onnx": onnx,
             "train/args.yaml": run / "args.yaml", "train/results.csv": run / "results.csv"}
    for ext in ("*.png", "*.jpg", "*.svg"):
        for p in run.glob(ext):
            files[f"train/plots/{p.name}"] = p
    for p in eval_dir.rglob("*"):
        if p.is_file():
            files[f"eval/{p.relative_to(eval_dir).as_posix()}"] = p
    for p in reports.glob("*"):
        if p.is_file():
            files[f"dataset/{p.name}"] = p
    if data:
        files["dataset/data.yaml"] = Path(data)
    extra = {
        "class_mapping.json": json.dumps({i: n for i, n in enumerate(metrics["classes"])}, indent=1),
        "training_meta.json": json.dumps({**meta, "epochs_run": epochs_run, "config": args}, indent=1, default=str),
        "versions.json": json.dumps(device_info(), indent=1),
        "MODEL_CARD.md": card,
    }
    sums = []
    out_zip = Path(out_zip)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, p in sorted(files.items()):
            if Path(p).exists():
                z.write(p, arc)
                sums.append(f"{sha256(p)}  {arc}")
        for arc, text in extra.items():
            z.writestr(arc, text)
            sums.append(f"{hashlib.sha256(text.encode()).hexdigest()}  {arc}")
        z.writestr("SHA256SUMS.txt", "\n".join(sums) + "\n")
    return out_zip


def verify_package(zip_path):
    """Check every file against SHA256SUMS.txt and the required contents. Returns the parsed metrics."""
    required = {"weights/best.pt", "weights/best.onnx", "class_mapping.json", "eval/metrics.json",
                "train/results.csv", "train/args.yaml", "MODEL_CARD.md", "SHA256SUMS.txt"}
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        missing = required - names
        if missing:
            raise ValueError(f"artifact package is missing: {sorted(missing)}")
        for line in z.read("SHA256SUMS.txt").decode().splitlines():
            digest, arc = line.split("  ", 1)
            if hashlib.sha256(z.read(arc)).hexdigest() != digest:
                raise ValueError(f"checksum mismatch for {arc}")
        return json.loads(z.read("eval/metrics.json")), json.loads(z.read("class_mapping.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--project", default="runs/objectlens")
    t.add_argument("--epochs", type=int)
    t.add_argument("--fraction", type=float, help="use part of the training set (smoke tests)")
    t.add_argument("--no-resume", action="store_true")
    e = sub.add_parser("evaluate")
    e.add_argument("--weights", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    p = sub.add_parser("package")
    p.add_argument("--run", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--reports", required=True)
    p.add_argument("--data")
    p.add_argument("--out", default="objectlens_custom_model_artifacts.zip")
    v = sub.add_parser("verify")
    v.add_argument("zip")
    a = ap.parse_args()
    if a.cmd == "train":
        extra = {k: v for k, v in (("epochs", a.epochs), ("fraction", a.fraction)) if v is not None}
        train(a.data, a.project, resume=not a.no_resume, **extra)
    elif a.cmd == "evaluate":
        print(json.dumps(evaluate(a.weights, a.data, a.out), indent=1))
    elif a.cmd == "package":
        print(package(a.run, a.eval, a.reports, a.out, a.data))
    else:
        m, c = verify_package(a.zip)
        print("OK", c, {k: m["test"][k] for k in ("precision", "recall", "map50", "map50_95")})


if __name__ == "__main__":
    main()
