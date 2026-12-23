"""Build the static browser demo (GitHub Pages) into build/demo/.

    python scripts/build_demo.py [--repo-url URL]

Exports YOLO26n to ONNX, downloads a pinned onnxruntime-web release from the npm registry and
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


def export_model(dst):
    from ultralytics import YOLO
    import onnxruntime  # noqa: F401  (fail early if missing)
    # One-to-many head + NMS in JS, dynamic shape for rectangular letterboxing: matches the local app's predict().
    path = YOLO(str(ROOT / "weights" / "yolo26n.pt")).export(
        format="onnx", imgsz=640, end2end=False, dynamic=True, opset=17, simplify=True)
    import onnxruntime as ort
    md = ort.InferenceSession(path).get_modelmeta().custom_metadata_map
    names = ast.literal_eval(md["names"])
    shutil.copy(path, dst / "yolo26n.onnx")
    (dst / "yolo26n.json").write_text(json.dumps({
        "names": [names[i] for i in sorted(names)],
        "source": "Ultralytics YOLO26n pretrained weights, exported to ONNX by scripts/build_demo.py",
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


def render(repo_url):
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "templates"), autoescape=True)
    html = env.get_template("index.html").render(
        demo=True, repo_url=repo_url, url_for=lambda _endpoint, filename: f"static/{filename}")
    (OUT / "index.html").write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/YushBytes/objectlens")
    args = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    for d in ("static", "vendor", "models"):
        (OUT / d).mkdir(parents=True)
    for f in ("app.js", "app.css", "logo.svg"):
        shutil.copy(ROOT / "static" / f, OUT / "static" / f)
    shutil.copy(ROOT / "demo" / "browser-api.js", OUT / "browser-api.js")
    shutil.copy(ROOT / "LICENSE", OUT / "LICENSE.txt")
    (OUT / ".nojekyll").write_text("")
    (OUT / "NOTICE.txt").write_text(
        "ObjectLens browser demo\n"
        "- ObjectLens source code: AGPL-3.0 (LICENSE.txt). Source: " + args.repo_url + "\n"
        "- models/yolo26n.onnx: Ultralytics YOLO26n pretrained weights, AGPL-3.0 (https://ultralytics.com/license)\n"
        f"- vendor/: onnxruntime-web {ORT_VERSION}, MIT License (vendor/onnxruntime-web-LICENSE.txt)\n")
    export_model(OUT / "models")
    fetch_ort(OUT / "vendor")
    render(args.repo_url)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"built {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
