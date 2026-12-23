"""Dataset audit and leakage-aware re-splitting for the ObjectLens gesture model.

    python -m objectlens.dataset audit   --data datasets/rps_v1_raw --out reports/dataset
    python -m objectlens.dataset prepare --data datasets/rps_v1_raw --out datasets/objectlens_gestures \
                                         --report reports/dataset [--seed 42]

Input: a YOLO-format export (train/valid/test with images/ and labels/, data.yaml with `names`).
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
NEAR_DUP_BITS = 6      # dHash Hamming distance treated as "near-duplicate" (64-bit hash)
SESSION_SECONDS = 120  # phone photos (IMGyyyymmddhhmmss) taken this close together share a group
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


# ---------- small, testable pieces ----------

def parse_label(text, nc):
    """Parse YOLO label text. Returns (boxes, errors); boxes are (cls, xc, yc, w, h)."""
    boxes, errors = [], []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {i}: expected 5 values, got {len(parts)}")
            continue
        try:
            c = int(parts[0])
            xc, yc, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"line {i}: non-numeric value")
            continue
        if parts[0] != str(c) or not 0 <= c < nc:
            errors.append(f"line {i}: invalid class id {parts[0]}")
        elif not (w > 0 and h > 0):
            errors.append(f"line {i}: non-positive size")
        elif not all(0 <= v <= 1 for v in (xc, yc, w, h)):
            errors.append(f"line {i}: coordinates not normalised to [0, 1]")
        elif xc - w / 2 < -1e-3 or yc - h / 2 < -1e-3 or xc + w / 2 > 1 + 1e-3 or yc + h / 2 > 1 + 1e-3:
            errors.append(f"line {i}: box extends outside the image")
        else:
            boxes.append((c, xc, yc, w, h))
    return boxes, errors


def source_stem(filename):
    """Original upload name of a Roboflow export file ('IMG1_jpg.rf.<hash>.jpg' -> 'IMG1')."""
    stem = Path(filename).stem
    return re.sub(r"_(jpe?g|png|bmp|webp|heic)\.rf\.[0-9a-f]+$", "", stem, flags=re.I)


def capture_time(stem):
    """Timestamp encoded in phone file names like IMG20220224161126, else None."""
    m = re.match(r"IMG_?(20\d{6})_?(\d{6})", stem)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def dhash(img, size=8):
    """64-bit difference hash of a BGR image (robust to resizing and compression)."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


# ---------- acquisition ----------

REFERENCE = {"workspace": "madhurrs-workspace", "project": "rockpaperscissors-szdkh-ipbu8", "version": 1,
             "format": "yolov5pytorch", "license": "CC BY 4.0"}


def download_roboflow(dest, api_key, workspace=REFERENCE["workspace"], project=REFERENCE["project"],
                      version=REFERENCE["version"], fmt=REFERENCE["format"]):
    """Download a Roboflow dataset export with the official REST API. The key and the signed download
    link are never printed or stored; the ZIP's SHA-256 is recorded in dest/SOURCE.json."""
    import io
    import urllib.parse
    import urllib.request
    import zipfile
    if not api_key:
        raise ValueError("A Roboflow API key is required (Colab: add the ROBOFLOW_API_KEY secret).")
    url = f"https://api.roboflow.com/{workspace}/{project}/{version}/{fmt}?" + urllib.parse.urlencode({"api_key": api_key})
    try:
        meta = json.loads(urllib.request.urlopen(url, timeout=120).read())
        data = urllib.request.urlopen(meta["export"]["link"], timeout=600).read()
    except Exception as e:  # never surface the URL (it contains the key)
        raise RuntimeError(f"Roboflow download failed ({type(e).__name__}). Check the API key and dataset access.") from None
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for m in zf.infolist():
            if not str((dest / m.filename).resolve()).startswith(str(dest.resolve())):
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
        zf.extractall(dest)
    (dest / "SOURCE.json").write_text(json.dumps({**REFERENCE, "workspace": workspace, "project": project,
                                                  "version": version, "format": fmt,
                                                  "zip_sha256": hashlib.sha256(data).hexdigest()}, indent=1))
    return dest


# Unmodified CC BY 4.0 mirror of REFERENCE, published as a GitHub release so training works without an API key.
MIRROR_URL = "https://github.com/YushBytes/objectlens/releases/download/dataset-rps-v1/objectlens_rps_v1_yolo.zip"
MIRROR_SHA256 = "92bb59fc0b97f091e62e485b5fdac32cfe0b6b1efdcd63e6b47808a19300022b"
MANIFEST = Path(__file__).resolve().parent.parent / "reports" / "dataset" / "manifest.csv"


def fetch_zip(url, dest, sha256):
    """Download a dataset ZIP, refuse it unless its SHA-256 matches, then extract it safely."""
    import urllib.request
    data = urllib.request.urlopen(url, timeout=600).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"dataset checksum mismatch: expected {sha256}, got {digest}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "_download.zip"
    tmp.write_bytes(data)
    try:
        return extract_zip(tmp, dest)
    finally:
        tmp.unlink()


def verify_against_manifest(root, manifest=MANIFEST):
    """Check that every image matches the committed manifest (same files, same SHA-256)."""
    expected = {r["file"]: r["sha256"] for r in csv.DictReader(open(manifest))}
    actual = {}
    for split in SPLITS:
        for ip in (Path(root) / split / "images").glob("*"):
            actual[ip.name] = hashlib.sha256(ip.read_bytes()).hexdigest()
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(f for f in set(expected) & set(actual) if expected[f] != actual[f])
    return {"expected": len(expected), "found": len(actual), "missing": missing, "extra": extra, "changed": changed,
            "ok": not (missing or extra or changed)}


def extract_zip(zip_path, dest):
    """Use a dataset ZIP uploaded by hand (same export format) instead of the API."""
    import zipfile
    dest = Path(dest)
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.infolist():
            if not str((dest / m.filename).resolve()).startswith(str(dest.resolve())):
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
        zf.extractall(dest)
    roots = [p.parent for p in dest.rglob("data.yaml")]
    if not roots:
        raise RuntimeError("No data.yaml found in the ZIP; export the dataset in YOLO format.")
    return roots[0]


# ---------- loading ----------

def load(root):
    root = Path(root)
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    items = []
    for split in SPLITS:
        idir = root / split / "images"
        if not idir.exists():
            continue
        for ip in sorted(idir.iterdir()):
            if ip.suffix.lower() not in IMG_EXT:
                continue
            lp = root / split / "labels" / (ip.stem + ".txt")
            data = ip.read_bytes()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            item = {"file": ip.name, "path": ip, "orig_split": split, "sha256": hashlib.sha256(data).hexdigest(),
                    "stem": source_stem(ip.name), "label_exists": lp.exists(), "corrupt": img is None,
                    "boxes": [], "errors": []}
            if img is not None:
                item["h"], item["w"] = img.shape[:2]
                item["dhash"] = dhash(img)
            if lp.exists():
                item["boxes"], item["errors"] = parse_label(lp.read_text(), len(names))
                item["label_path"] = lp
            items.append(item)
    return names, items


def find_groups(items):
    """Union images that share an original name, are near-duplicates or come from one photo session."""
    uf = UnionFind(len(items))
    reasons = Counter()
    by_stem = defaultdict(list)
    for i, it in enumerate(items):
        by_stem[it["stem"]].append(i)
    for idx in by_stem.values():
        for j in idx[1:]:
            if uf.find(j) != uf.find(idx[0]):
                reasons["same original name"] += 1
            uf.union(idx[0], j)
    hashed = [(i, it["dhash"]) for i, it in enumerate(items) if "dhash" in it]
    near_pairs = []
    hs = np.array([h for _, h in hashed], dtype=np.uint64)
    for a in range(len(hashed)):
        x = np.bitwise_xor(hs[a + 1:], hs[a])
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for off in np.nonzero(d <= NEAR_DUP_BITS)[0]:
            i, j = hashed[a][0], hashed[a + 1 + off][0]
            near_pairs.append((i, j, int(d[off])))
            if uf.find(i) != uf.find(j):
                reasons["near-duplicate image"] += 1
            uf.union(i, j)
    timed = sorted((t, i) for i, it in enumerate(items) if (t := capture_time(it["stem"])))
    for (t1, i), (t2, j) in zip(timed, timed[1:]):
        if (t2 - t1).total_seconds() <= SESSION_SECONDS:
            if uf.find(i) != uf.find(j):
                reasons["same photo session"] += 1
            uf.union(i, j)
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[uf.find(i)].append(i)
    gid = {}
    for n, members in enumerate(sorted(groups.values(), key=lambda m: items[m[0]]["file"])):
        for i in members:
            gid[i] = n
    return gid, near_pairs, dict(reasons)


# ---------- audit ----------

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_PATH = Path(__file__).resolve().parent.parent / "weights" / "face_detection_yunet_2023mar.onnx"


def face_candidates(items, names, min_score=0.6):
    """Images where OpenCV's YuNet face detector (MIT, opencv_zoo) sees a face but the dataset has no
    'face' box. A review aid only: on this dataset YuNet found 66/130 labelled-face images and also
    fires on some hands, so candidates must be checked by eye."""
    if "face" not in names:
        return []
    if not YUNET_PATH.exists():
        import urllib.request
        YUNET_PATH.parent.mkdir(exist_ok=True)
        YUNET_PATH.write_bytes(urllib.request.urlopen(YUNET_URL, timeout=60).read())
    det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), min_score)
    face_id = names.index("face")
    out = []
    for it in items:
        if it["corrupt"] or any(b[0] == face_id for b in it["boxes"]):
            continue
        img = cv2.imread(str(it["path"]))
        det.setInputSize((img.shape[1], img.shape[0]))
        faces = det.detect(img)[1]
        if faces is not None:
            out.append({"file": it["file"], "yunet_score": round(float(faces[:, -1].max()), 3)})
    return out


def stats(items, names, split_key):
    per_split = defaultdict(lambda: {"images": 0, "objects": Counter(), "images_with": Counter()})
    for it in items:
        s = per_split[it[split_key]]
        s["images"] += 1
        for c in {b[0] for b in it["boxes"]}:
            s["images_with"][names[c]] += 1
        for b in it["boxes"]:
            s["objects"][names[b[0]]] += 1
    return {k: {"images": v["images"], "objects": dict(sorted(v["objects"].items())),
                "images_with_class": dict(sorted(v["images_with"].items()))} for k, v in sorted(per_split.items())}


def audit(root, out, face_check=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names, items = load(root)
    gid, near_pairs, reasons = find_groups(items)
    sha_groups = defaultdict(list)
    for it in items:
        sha_groups[it["sha256"]].append(it["file"])
    exact = [v for v in sha_groups.values() if len(v) > 1]
    leak_groups = {g for g in set(gid.values()) if len({items[i]["orig_split"] for i in gid if gid[i] == g}) > 1}
    boxes = [(it, b) for it in items for b in it["boxes"]]
    report = {
        "dataset_root": str(root), "classes": names,
        "images": len(items),
        "label_files": sum(it["label_exists"] for it in items),
        "missing_labels": [it["file"] for it in items if not it["label_exists"]],
        "empty_labels": [it["file"] for it in items if it["label_exists"] and not it["boxes"] and not it["errors"]],
        "corrupted_images": [it["file"] for it in items if it["corrupt"]],
        "invalid_annotations": {it["file"]: it["errors"] for it in items if it["errors"]},
        "original_splits": stats(items, names, "orig_split"),
        "objects_total": len(boxes),
        "objects_per_class": dict(sorted(Counter(names[b[0]] for _, b in boxes).items())),
        "objects_per_image": dict(sorted(Counter(len(it["boxes"]) for it in items).items())),
        "image_sizes": dict(Counter(f"{it['w']}x{it['h']}" for it in items if "w" in it).most_common(10)),
        "box_area_fraction_quantiles": {q: round(float(np.quantile([b[3] * b[4] for _, b in boxes], q)), 4)
                                        for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)} if boxes else {},
        "exact_duplicate_sets": exact,
        "near_duplicate_pairs": len(near_pairs),
        "near_duplicate_pairs_across_original_splits": sum(items[i]["orig_split"] != items[j]["orig_split"] for i, j, _ in near_pairs),
        "distinct_original_names": len({it["stem"] for it in items}),
        "groups": len(set(gid.values())), "group_merge_reasons": reasons,
        "largest_groups": sorted(Counter(gid.values()).values(), reverse=True)[:10],
        "groups_spanning_original_splits": len(leak_groups),
        "face_label_review_candidates": face_candidates(items, names) if face_check else "not run",
    }
    (out / "audit.json").write_text(json.dumps(report, indent=1, default=str))
    figures(items, names, near_pairs, out)
    return report, items, names, gid


# ---------- figures ----------

def _bar(ax, data, title, xlabel, ylabel):
    ax.bar(list(data), list(data.values()), color="#3b7d6a")
    for i, v in enumerate(data.values()):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def draw_boxes(img, boxes, names):
    h, w = img.shape[:2]
    colors = [(66, 135, 245), (60, 180, 75), (230, 160, 30), (220, 60, 60)]
    for c, xc, yc, bw, bh in boxes:
        x1, y1, x2, y2 = int((xc - bw / 2) * w), int((yc - bh / 2) * h), int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        col = colors[c % len(colors)]
        t = max(2, w // 300)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, t)
        cv2.putText(img, names[c], (x1 + 4, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 900), col, t)
    return img


def figures(items, names, near_pairs, out, split_key="orig_split", prefix="original"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = sorted({it[split_key] for it in items})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    _bar(axes[0], {s: sum(it[split_key] == s for it in items) for s in splits}, f"Images per split ({prefix})", "split", "images")
    width = 0.8 / len(splits)
    for k, s in enumerate(splits):
        cnt = Counter(names[b[0]] for it in items if it[split_key] == s for b in it["boxes"])
        axes[1].bar(np.arange(len(names)) + k * width, [cnt.get(n, 0) for n in names], width, label=s)
    axes[1].set_xticks(np.arange(len(names)) + width * (len(splits) - 1) / 2, names)
    axes[1].set_title(f"Objects per class and split ({prefix})")
    axes[1].set_xlabel("class")
    axes[1].set_ylabel("objects")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / f"{prefix}_split_class_distribution.png", dpi=110)
    plt.close(fig)
    if prefix != "original":
        return

    boxes = [b for it in items for b in it["boxes"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ws = [it["w"] for it in items if "w" in it]
    hs = [it["h"] for it in items if "h" in it]
    axes[0].scatter(ws, hs, s=6, alpha=0.4, color="#3b7d6a")
    axes[0].set_title("Image resolution")
    axes[0].set_xlabel("width (px)")
    axes[0].set_ylabel("height (px)")
    for c, n in enumerate(names):
        axes[1].hist([b[3] * b[4] for b in boxes if b[0] == c], bins=25, alpha=0.55, label=n)
    axes[1].set_title("Box area (fraction of image)")
    axes[1].set_xlabel("box area / image area")
    axes[1].set_ylabel("objects")
    axes[1].legend()
    opi = Counter(len(it["boxes"]) for it in items)
    _bar(axes[2], dict(sorted(opi.items())), "Objects per image", "objects in image", "images")
    fig.tight_layout()
    fig.savefig(out / "image_and_box_statistics.png", dpi=110)
    plt.close(fig)

    # annotated samples: 4 per class
    rng = random.Random(0)
    tiles = []
    for c in range(len(names)):
        pool = [it for it in items if not it["corrupt"] and any(b[0] == c for b in it["boxes"])]
        for it in rng.sample(pool, min(4, len(pool))):
            img = draw_boxes(cv2.imread(str(it["path"])), it["boxes"], names)
            tiles.append(cv2.resize(img, (320, 320)))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
    if rows:
        cv2.imwrite(str(out / "annotated_samples.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])

    # near-duplicate examples
    pairs = [p for p in near_pairs if items[p[0]]["stem"] != items[p[1]]["stem"]][:4] or near_pairs[:4]  # hashed => decodable
    if pairs:
        strip = [np.hstack([cv2.resize(cv2.imread(str(items[i]["path"])), (240, 240)),
                            cv2.resize(cv2.imread(str(items[j]["path"])), (240, 240))]) for i, j, _ in pairs]
        cv2.imwrite(str(out / "near_duplicate_examples.jpg"), np.vstack(strip), [cv2.IMWRITE_JPEG_QUALITY, 80])


# ---------- split preparation ----------

def assign_splits(group_classes, group_sizes, names, seed=42):
    """Greedy, deterministic group split: rarest classes first, each group goes to the split that is
    furthest below its target share for that group's classes. Groups never cross splits."""
    rng = random.Random(seed)
    totals = Counter()
    for cls in group_classes.values():
        for c, n in cls.items():
            totals[c] += n
    order = list(group_classes)
    rng.shuffle(order)
    order.sort(key=lambda g: min((totals[c] for c in group_classes[g]), default=10 ** 9))
    have = {s: Counter() for s in TARGET}
    imgs = Counter()
    assignment = {}
    n_imgs = sum(group_sizes.values())
    for g in order:
        cls = group_classes[g]

        def deficit(s, cls=cls):
            parts = [TARGET[s] - have[s][c] / totals[c] for c in cls if totals[c]] or [TARGET[s] - imgs[s] / max(n_imgs, 1)]
            return sum(parts) / len(parts)
        best = max(TARGET, key=lambda s: (deficit(s), TARGET[s]))
        assignment[g] = best
        imgs[best] += group_sizes[g]
        for c, n in cls.items():
            have[best][c] += n
    return assignment


def prepare(root, out, report_dir, seed=42, face_check=False):
    report, items, names, gid = audit(root, report_dir, face_check)
    report_dir = Path(report_dir)
    out = Path(out)
    excluded = {}
    seen_sha = {}
    for i, it in enumerate(items):
        if it["corrupt"]:
            excluded[i] = "corrupted image"
        elif not it["label_exists"]:
            excluded[i] = "missing label file"
        elif it["errors"]:
            excluded[i] = "invalid annotation"
        elif it["sha256"] in seen_sha:
            excluded[i] = f"exact duplicate of {items[seen_sha[it['sha256']]]['file']}"
        else:
            seen_sha[it["sha256"]] = i
    kept = [i for i in range(len(items)) if i not in excluded]
    group_classes, group_sizes = defaultdict(Counter), Counter()
    for i in kept:
        group_sizes[gid[i]] += 1
        for b in items[i]["boxes"]:
            group_classes[gid[i]][b[0]] += 1
    for g in group_sizes:
        group_classes.setdefault(g, Counter())
    assignment = assign_splits(dict(group_classes), group_sizes, names, seed)

    if out.exists():
        shutil.rmtree(out)
    rows = []
    for i in kept:
        it = items[i]
        split = assignment[gid[i]]
        it["split"] = split
        for sub in ("images", "labels"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy2(it["path"], out / split / "images" / it["file"])
        shutil.copy2(it["label_path"], out / split / "labels" / (Path(it["file"]).stem + ".txt"))
        rows.append({"file": it["file"], "split": split, "group": gid[i], "original_split": it["orig_split"],
                     "source_name": it["stem"], "sha256": it["sha256"], "width": it["w"], "height": it["h"],
                     **{f"n_{n}": sum(b[0] == c for b in it["boxes"]) for c, n in enumerate(names)}})
    (out / "data.yaml").write_text(yaml.safe_dump({
        "train": "train/images", "val": "val/images", "test": "test/images",
        "nc": len(names), "names": names}, sort_keys=False))
    with open(report_dir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["file"])))
    split_items = [items[i] for i in kept]
    split_stats = stats(split_items, names, "split")
    summary = {
        "seed": seed, "target_fractions": TARGET, "kept_images": len(kept),
        "excluded": {items[i]["file"]: why for i, why in excluded.items()},
        "splits": split_stats,
        "image_fraction": {s: round(v["images"] / len(kept), 3) for s, v in split_stats.items()},
        "groups_crossing_splits": sum(len({assignment[gid[i]] for i in kept if gid[i] == g}) > 1 for g in set(gid[i] for i in kept)),
        "dataset_yaml": str(out / "data.yaml"),
    }
    summary["groups_per_split"] = dict(Counter(assignment[g] for g in {gid[i] for i in kept}))
    (report_dir / "split_report.json").write_text(json.dumps(summary, indent=1, default=str))
    figures(split_items, names, [], report_dir, split_key="split", prefix="objectlens")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--data", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--face-check", action="store_true", help="flag possibly unlabelled faces with OpenCV YuNet")
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--face-check", action="store_true", help="flag possibly unlabelled faces with OpenCV YuNet")
    args = ap.parse_args()
    if args.cmd == "audit":
        r = audit(args.data, args.out, args.face_check)[0]
        print(json.dumps({k: v for k, v in r.items() if k not in ("face_label_review_candidates", "exact_duplicate_sets")}, indent=1, default=str))
    else:
        s = prepare(args.data, args.out, args.report, args.seed, args.face_check)
        print(json.dumps({k: v for k, v in s.items() if k != "excluded"}, indent=1), f"\nexcluded: {len(s['excluded'])}")


if __name__ == "__main__":
    main()
