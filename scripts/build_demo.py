"""Build the static browser demo (GitHub Pages) into build/demo/.

    python scripts/build_demo.py [--repo-url URL]

Exports YOLO26n and YOLOE to ONNX, downloads a pinned onnxruntime-web release from the npm registry and
renders the normal ObjectLens template in demo mode. Nothing generated here is committed to Git.
Needs: requirements.txt + requirements-dev.txt (onnx, onnxslim).
"""
import argparse
import ast
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "demo"
ORT_VERSION = "1.31.1"
ORT_URL = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz"
ORT_LICENSE_URL = f"https://raw.githubusercontent.com/microsoft/onnxruntime/v{ORT_VERSION}/LICENSE"
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]


def export_models(dst):
    from ultralytics import YOLO
    import onnxruntime  # noqa: F401  (fail early if missing)
    # One-to-many head + NMS in JS, dynamic shape for rectangular letterboxing: matches the local app's predict().
    path = YOLO(str(ROOT / "weights" / "yolo26n.pt")).export(
        format="onnx", imgsz=640, end2end=False, dynamic=True, opset=17, simplify=True)
    install_model(path, dst, "yolo26n", "Ultralytics YOLO26n pretrained weights", 80)
    # Keep NMS in the YOLOE graph to avoid transferring all 4,585 class scores to JavaScript.
    path = YOLO(str(ROOT / "weights" / "yoloe-11s-seg-pf.pt")).export(
        format="onnx", imgsz=480, nms=True, conf=0.01, iou=0.7, opset=17, simplify=True)
    install_model(path, dst, "yoloe-11s-seg-pf", "Ultralytics YOLOE-11s prompt-free weights", 4585)


def install_model(path, dst, stem, source, expected_names):
    import onnx

    graph = onnx.load(path, load_external_data=False)
    md = {value.key: value.value for value in graph.metadata_props}
    names = ast.literal_eval(md["names"])
    labels = [names[i] for i in sorted(names)]
    if isinstance(expected_names, int):
        valid = len(labels) == expected_names
    else:
        valid = labels == expected_names
    if not valid:
        raise ValueError(f"Unexpected class mapping in {path}")
    shutil.copy(path, dst / f"{stem}.onnx")
    (dst / f"{stem}.json").write_text(json.dumps({
        "names": labels,
        "source": source,
        "license": md.get("license", "AGPL-3.0"),
    }, indent=1))


def fetch_ort(dst):
    data = urllib.request.urlopen(ORT_URL, timeout=120).read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for name in ORT_FILES:
            member = tar.getmember(f"package/dist/{name}")
            if not member.isfile():
                raise RuntimeError(f"unexpected tar entry {member.name}")
            (dst / name).write_bytes(tar.extractfile(member).read())  # explicit paths only: no tar path traversal
    # The npm package ships no LICENSE file; take the MIT license from the matching release tag.
    (dst / "onnxruntime-web-LICENSE.txt").write_bytes(urllib.request.urlopen(ORT_LICENSE_URL, timeout=60).read())


def render(out, repo_url, gesture_model):
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "templates"), autoescape=True)
    html = env.get_template("index.html").render(
        demo=True, repo_url=repo_url, open_model=True, gesture_model=gesture_model,
        url_for=lambda _endpoint, filename: f"static/{filename}")
    (out / "index.html").write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/YushBytes/objectlens")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--vendor-dir", type=Path, help="existing pinned browser runtime and license")
    ap.add_argument("--gesture-onnx", type=Path, help="ONNX checkpoint from the ObjectLens training artifacts")
    args = ap.parse_args()
    out = args.out
    for d in ("static", "vendor", "models"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for f in ("app.js", "app.css", "logo.svg"):
        shutil.copy(ROOT / "static" / f, out / "static" / f)
    shutil.copy(ROOT / "demo" / "browser-api.js", out / "browser-api.js")
    shutil.copy(ROOT / "LICENSE", out / "LICENSE.txt")
    (out / ".nojekyll").write_text("")
    model_dir = out / "models"
    export_models(model_dir)
    gesture_notice = ""
    if args.gesture_onnx:
        install_model(args.gesture_onnx, model_dir, "objectlens-gestures",
                      "ObjectLens fine-tuned YOLO26n", ["face", "paper", "peace-sign", "rock"])
        gesture_notice = ("- models/objectlens-gestures.onnx: ObjectLens fine-tuned YOLO26n (AGPL-3.0); "
                          "trained on the rockpaperscissors dataset (CC BY 4.0).\n")
    else:
        for filename in ("objectlens-gestures.onnx", "objectlens-gestures.json"):
            (model_dir / filename).unlink(missing_ok=True)
    (out / "NOTICE.txt").write_text(
        "ObjectLens browser demo\n"
        "- ObjectLens source code: AGPL-3.0 (LICENSE.txt). Source: " + args.repo_url + "\n"
        "- models/yolo26n.onnx: Ultralytics YOLO26n pretrained weights, AGPL-3.0 (https://ultralytics.com/license)\n"
        "- models/yoloe-11s-seg-pf.onnx: Ultralytics YOLOE pretrained weights, AGPL-3.0\n"
        + gesture_notice +
        f"- vendor/: onnxruntime-web {ORT_VERSION}, MIT License (vendor/onnxruntime-web-LICENSE.txt)\n")
    vendor = out / "vendor"
    if args.vendor_dir:
        if args.vendor_dir.resolve() != vendor.resolve():
            for filename in [*ORT_FILES, "onnxruntime-web-LICENSE.txt"]:
                shutil.copy(args.vendor_dir / filename, vendor / filename)
    else:
        fetch_ort(vendor)
    render(out, args.repo_url, bool(args.gesture_onnx))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"built {out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
