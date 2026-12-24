"""Dataset validation, split integrity, artifact checks and notebook structure (no model weights needed)."""
import ast
import csv
import re
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from objectlens import dataset, training

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "ObjectLens_Custom_YOLO_Training.ipynb"
NAMES = ["face", "paper", "peace-sign", "rock"]


# ---------- annotation parsing ----------

def test_parse_label_valid():
    boxes, errors = dataset.parse_label("3 0.5 0.5 0.2 0.3\n\n0 0.1 0.1 0.2 0.2\n", 4)
    assert errors == [] and boxes == [(3, 0.5, 0.5, 0.2, 0.3), (0, 0.1, 0.1, 0.2, 0.2)]


@pytest.mark.parametrize("line,why", [
    ("4 0.5 0.5 0.2 0.2", "invalid class"), ("-1 0.5 0.5 0.2 0.2", "invalid class"),
    ("1.5 0.5 0.5 0.2 0.2", "non-numeric"), ("1 0.5 0.5 0 0.2", "non-positive"),
    ("1 1.2 0.5 0.2 0.2", "normalised"), ("1 0.95 0.5 0.2 0.2", "outside"),
    ("1 0.5 0.5 0.2", "expected 5"), ("1 a 0.5 0.2 0.2", "non-numeric"),
])
def test_parse_label_rejects(line, why):
    boxes, errors = dataset.parse_label(line, 4)
    assert boxes == [] and len(errors) == 1 and why in errors[0]


def test_empty_label_is_a_valid_negative():
    assert dataset.parse_label("", 4) == ([], [])


def test_source_stem_and_capture_time():
    assert dataset.source_stem("IMG20220224161126_jpg.rf.f586c74c276c6f33f2909311c7942cf1.jpg") == "IMG20220224161126"
    assert dataset.source_stem("images-57-_jpeg_jpg.rf.be92a39d200b4050a63f03597813b28a.jpg") == "images-57-_jpeg"
    assert dataset.capture_time("IMG20220224161126").minute == 11
    assert dataset.capture_time("S__34734165") is None


def test_dhash_detects_near_duplicates():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((200, 200, 3)) * 255).astype(np.uint8), (15, 15), 0)
    jpg = cv2.imdecode(cv2.imencode(".jpg", cv2.resize(img, (150, 150)), [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)
    other = cv2.GaussianBlur((rng.random((200, 200, 3)) * 255).astype(np.uint8), (15, 15), 0)
    assert dataset.hamming(dataset.dhash(img), dataset.dhash(jpg)) <= dataset.NEAR_DUP_BITS
    assert dataset.hamming(dataset.dhash(img), dataset.dhash(other)) > dataset.NEAR_DUP_BITS


# ---------- grouping and splitting ----------

def test_find_groups_by_name_session_and_hash():
    items = [
        {"file": "a1", "stem": "IMG20220101120000", "dhash": 0},
        {"file": "a2", "stem": "IMG20220101120100", "dhash": 2 ** 63 - 1},       # 60 s later: same session
        {"file": "b1", "stem": "S__1", "dhash": 0xF0F0F0F0F0F0F0F0},
        {"file": "b2", "stem": "S__1", "dhash": 0x0F0F0F0F0F0F0F0F},              # same original name
        {"file": "c1", "stem": "web-1", "dhash": 0x123456789ABCDEF0},
        {"file": "c2", "stem": "web-2", "dhash": 0x123456789ABCDEF1},              # 1 bit apart: near-duplicate
        {"file": "d1", "stem": "IMG20220101130000", "dhash": 0xAAAAAAAAAAAAAAAA},  # an hour later: own group
    ]
    gid, near, reasons = dataset.find_groups(items)
    g = [gid[i] for i in range(len(items))]
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5]
    assert len({g[0], g[2], g[4], g[6]}) == 4
    assert reasons["same photo session"] >= 1 and reasons["same original name"] >= 1 and reasons["near-duplicate image"] >= 1


def test_assign_splits_keeps_groups_whole_and_covers_classes():
    rng = np.random.default_rng(1)
    group_classes, sizes = {}, {}
    for g in range(120):
        c = int(rng.integers(0, 4))
        group_classes[g] = {c: int(rng.integers(1, 6))}
        sizes[g] = sum(group_classes[g].values())
    a1 = dataset.assign_splits(group_classes, sizes, NAMES, seed=7)
    a2 = dataset.assign_splits(group_classes, sizes, NAMES, seed=7)
    assert a1 == a2  # deterministic
    for split in ("train", "val", "test"):
        assert {c for g, s in a1.items() if s == split for c in group_classes[g]} == {0, 1, 2, 3}
    frac = {s: sum(sizes[g] for g, v in a1.items() if v == s) / sum(sizes.values()) for s in ("train", "val", "test")}
    assert 0.6 < frac["train"] < 0.8 and 0.08 < frac["val"] < 0.22 and 0.08 < frac["test"] < 0.22


def _make_dataset(root):
    """Tiny synthetic Roboflow-style export with known problems."""
    rng = np.random.default_rng(2)
    (root / "data.yaml").write_text(yaml.safe_dump({"nc": 4, "names": NAMES}))
    k = 0
    for split in ("train", "valid", "test"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
    for i in range(48):
        split = ("train", "valid", "test")[i % 3]
        img = cv2.GaussianBlur((rng.random((64, 64, 3)) * 255).astype(np.uint8), (9, 9), 0)
        name = f"img{i}_jpg.rf.{k:032x}"
        k += 1
        cv2.imwrite(str(root / split / "images" / f"{name}.jpg"), img)
        (root / split / "labels" / f"{name}.txt").write_text(f"{i % 4} 0.5 0.5 0.3 0.3\n")
    # exact duplicate, corrupt image, invalid label, missing label, and a valid negative (empty label)
    src = next((root / "train" / "images").iterdir())
    dup = root / "valid" / "images" / "copy_jpg.rf.ffff.jpg"
    dup.write_bytes(src.read_bytes())
    (root / "valid" / "labels" / "copy_jpg.rf.ffff.txt").write_text((root / "train" / "labels" / (src.stem + ".txt")).read_text())
    (root / "train" / "images" / "broken_jpg.rf.eeee.jpg").write_bytes(b"not an image")
    (root / "train" / "labels" / "broken_jpg.rf.eeee.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    cv2.imwrite(str(root / "test" / "images" / "badlabel_jpg.rf.dddd.jpg"), np.full((64, 64, 3), 40, np.uint8))
    (root / "test" / "labels" / "badlabel_jpg.rf.dddd.txt").write_text("9 0.5 0.5 0.2 0.2\n")
    cv2.imwrite(str(root / "test" / "images" / "nolabel_jpg.rf.cccc.jpg"), np.full((64, 64, 3), 90, np.uint8))
    cv2.imwrite(str(root / "train" / "images" / "negative_jpg.rf.bbbb.jpg"), np.full((64, 64, 3), 160, np.uint8))
    (root / "train" / "labels" / "negative_jpg.rf.bbbb.txt").write_text("")


def test_audit_and_prepare_on_synthetic_dataset(tmp_path):
    raw, out, rep = tmp_path / "raw", tmp_path / "prepared", tmp_path / "report"
    raw.mkdir()
    _make_dataset(raw)
    summary = dataset.prepare(raw, out, rep, seed=42)
    audit = json.loads((rep / "audit.json").read_text())
    assert audit["corrupted_images"] == ["broken_jpg.rf.eeee.jpg"]
    assert audit["missing_labels"] == ["nolabel_jpg.rf.cccc.jpg"]
    assert list(audit["invalid_annotations"]) == ["badlabel_jpg.rf.dddd.jpg"]
    assert audit["empty_labels"] == ["negative_jpg.rf.bbbb.jpg"]
    assert len(audit["exact_duplicate_sets"]) == 1
    reasons = set(summary["excluded"].values())
    assert {"corrupted image", "missing label file", "invalid annotation"} <= reasons
    assert any(r.startswith("exact duplicate") for r in reasons)
    assert "negative_jpg.rf.bbbb.jpg" not in summary["excluded"]  # valid negatives are kept
    assert summary["groups_crossing_splits"] == 0
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == NAMES and "path" not in data  # path must resolve relative to the yaml
    for split in ("train", "val", "test"):
        imgs = {p.stem for p in (out / split / "images").iterdir()}
        labels = {p.stem for p in (out / split / "labels").iterdir()}
        assert imgs == labels and imgs
    rows = list(csv.DictReader(open(rep / "manifest.csv")))
    assert len(rows) == summary["kept_images"]
    assert all(r["sha256"] == hashlib.sha256((out / r["split"] / "images" / r["file"]).read_bytes()).hexdigest() for r in rows)
    for name in ("original_split_class_distribution.png", "objectlens_split_class_distribution.png",
                 "image_and_box_statistics.png", "annotated_samples.jpg"):
        assert (rep / name).exists(), name


REAL_MANIFEST = ROOT / "reports" / "dataset" / "manifest.csv"


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="real dataset report not generated")
def test_committed_split_has_no_leakage_and_all_classes():
    rows = list(csv.DictReader(open(REAL_MANIFEST)))
    group_splits = defaultdict(set)
    for r in rows:
        group_splits[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in group_splits.values())
    assert len({r["sha256"] for r in rows}) == len(rows)
    for split in ("val", "test"):
        for n in NAMES:
            assert sum(int(r[f"n_{n}"]) for r in rows if r["split"] == split) > 0, (split, n)
    report = json.loads((REAL_MANIFEST.parent / "split_report.json").read_text())
    assert report["groups_crossing_splits"] == 0 and report["seed"] == 42


# ---------- evaluation helpers and artifacts ----------

def test_match_counts_errors():
    gt = [(3, 0, 0, 10, 10), (1, 20, 20, 30, 30), (0, 50, 50, 60, 60)]
    pred = [(3, 0.9, 0, 0, 10, 10),        # correct
            (3, 0.8, 20, 20, 30, 30),      # right place, wrong class
            (2, 0.7, 80, 80, 90, 90)]      # false positive
    assert training.match(gt, pred) == {"tp": 1, "fp": 1, "missed": 1, "wrong_class": 1}


def _artifact(path, tamper=False, drop=None):
    files = {"weights/best.pt": b"pt", "weights/best.onnx": b"onnx", "class_mapping.json": json.dumps({0: "face"}).encode(),
             "eval/metrics.json": json.dumps({"test": {"map50": 0.5}}).encode(), "train/results.csv": b"epoch\n1\n",
             "train/args.yaml": b"imgsz: 416\n", "MODEL_CARD.md": b"# card\n"}
    if drop:
        files.pop(drop)
    with zipfile.ZipFile(path, "w") as z:
        sums = []
        for arc, data in files.items():
            z.writestr(arc, b"changed" if tamper and arc == "weights/best.pt" else data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {arc}")
        z.writestr("SHA256SUMS.txt", "\n".join(sums) + "\n")
    return path


def test_verify_package(tmp_path):
    metrics, classes = training.verify_package(_artifact(tmp_path / "ok.zip"))
    assert metrics["test"]["map50"] == 0.5 and classes == {"0": "face"}
    with pytest.raises(ValueError, match="checksum"):
        training.verify_package(_artifact(tmp_path / "bad.zip", tamper=True))
    with pytest.raises(ValueError, match="missing"):
        training.verify_package(_artifact(tmp_path / "missing.zip", drop="weights/best.onnx"))


def test_training_config_is_gesture_safe():
    c = training.TRAIN_CONFIG
    assert training.BASE_MODEL == "yolo26n.pt" and c["imgsz"] == 416 and c["seed"] == 42
    assert c["flipud"] == 0.0 and 0 < c["fliplr"] <= 0.5 and c["degrees"] <= 15 and c["epochs"] <= 50


# ---------- notebook ----------

def test_notebook_structure_and_secrets():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert re.findall(r"^## \d+\. (.+)$", md, re.M) == [
        "Choose a run mode",
        "Audit the dataset and split it by group",
        "Fine-tune YOLO26n and choose a checkpoint",
        "Evaluate on the held-out test set",
        "Export the model and verify the package",
    ]
    assert "AYUSH RAHUL BIDWAI" in md
    for src in code_cells:
        ast.parse(src)  # every cell is plain, valid Python (no shell magics)
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code"), "commit notebooks without outputs"
    joined = "\n".join(code_cells)
    assert 'userdata.get("ROBOFLOW_API_KEY")' in joined and "print(api_key" not in joined
    assert not re.search(r"""(api_key|ROBOFLOW_API_KEY)\s*=\s*["'][A-Za-z0-9]{8,}""", joined), "hard-coded key"
    for needed in ('os.getenv("OBJECTLENS_NOTEBOOK_MODE", "review")', "training.train(", "training.evaluate(",
                   "training.package(", "training.verify_package(", "dataset.prepare(",
                   "dataset.verify_against_manifest("):
        assert needed in joined, needed


def test_fetch_zip_rejects_wrong_checksum_and_verifies_manifest(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_dataset(raw)
    archive = tmp_path / "ds.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in raw.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(raw).as_posix())
    url = archive.resolve().as_uri()
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        dataset.fetch_zip(url, tmp_path / "bad", "0" * 64)
    root = dataset.fetch_zip(url, tmp_path / "good", hashlib.sha256(archive.read_bytes()).hexdigest())
    rows = [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for s in ("train", "valid", "test") for p in (root / s / "images").glob("*")]
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "sha256"])
        w.writeheader()
        w.writerows(rows)
    assert dataset.verify_against_manifest(root, manifest)["ok"]
    rows[0]["sha256"] = "0" * 64
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "sha256"])
        w.writeheader()
        w.writerows(rows)
    assert dataset.verify_against_manifest(root, manifest)["changed"] == [rows[0]["file"]]


def test_mirror_constants_are_pinned():
    assert dataset.MIRROR_URL.startswith("https://github.com/YushBytes/objectlens/releases/download/")
    assert len(dataset.MIRROR_SHA256) == 64
