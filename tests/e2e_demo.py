"""Browser check for the static demo (run manually; not collected by pytest).

    python scripts/build_demo.py
    python -m http.server 8766 --directory build/demo --bind 127.0.0.1      # serve the demo
    python app.py                                                           # reference server (8765)
    python tests/e2e_demo.py --demo http://127.0.0.1:8766/ --server http://127.0.0.1:8765 \
        --fake-video cam.y4m --out shots/

Compares in-browser ONNX detections with the Flask/PyTorch server on the same images.
Needs `pip install playwright pillow requests`.
"""
import argparse
import io
import json
import time
from pathlib import Path

import requests
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
STREET = ROOT / "samples" / "street_cc0.jpg"
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{' - ' + str(detail) if detail else ''}")


def exif6(src, dst):
    exif = Image.Exif()
    exif[0x0112] = 6  # viewer must rotate 90 degrees clockwise
    Image.open(src).convert("RGB").transpose(Image.ROTATE_90).save(dst, "JPEG", exif=exif.tobytes(), quality=95)


def server_detect(server, path, conf=0.4):
    s = requests.Session()
    s.trust_env = False
    with open(path, "rb") as f:
        return s.post(f"{server}/api/detect", files={"image": f}, data={"model": "coco", "conf": conf}).json()


def ui_result(page):
    # each <li> is "<span>0.87</span>person"; read textContent because the list may be collapsed
    confs = [float(li.text_content()[:4]) for li in page.locator("#r-dets li").all()]
    return {"total": int(page.locator("#r-total").inner_text()),
            "per_class": page.locator("#r-per-class li").all_inner_texts(),
            "confs": sorted(confs)}


def run_detect(page, path):
    page.set_input_files("#file", str(path))
    page.wait_for_function("document.getElementById('photo').naturalWidth > 0")
    page.click("#img-detect")
    page.wait_for_function("document.getElementById('r-total').textContent !== '–'", timeout=120000)
    page.wait_for_selector("#busy", state="hidden", timeout=120000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="http://127.0.0.1:8766/")
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--fake-video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--channel", default="msedge")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rotated = out / "street_exif6.jpg"
    exif6(STREET, rotated)
    origin = args.demo.split("/")[2]

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-video-capture={args.fake_video}"])
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, permissions=["camera"], accept_downloads=True)
        page = ctx.new_page()
        errors, foreign = [], []
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: origin not in r.url and not r.url.startswith(("data:", "blob:")) and foreign.append(r.url))

        t0 = time.time()
        page.goto(args.demo)
        page.wait_for_function("document.getElementById('status-text').textContent === 'Runs in your browser'")
        check("demo loads in browser mode", page.locator(".demo-note").is_visible())
        check("open vocabulary is selectable and hosted gestures are disabled",
              page.locator('input[name="model"][value="open"]').is_enabled()
              and page.locator('input[name="model"][value="gestures"]').is_disabled())
        page.wait_for_function("/80 available/.test(document.getElementById('class-summary').textContent)")

        # Parity with the server (real inference on both sides)
        page.click("#mode-image")
        run_detect(page, STREET)
        first_ms = round((time.time() - t0) * 1000)
        ui = ui_result(page)
        ref = server_detect(args.server, STREET)
        ref_confs = sorted(round(d["confidence"], 2) for d in ref["detections"])
        conf_ok = len(ui["confs"]) == len(ref_confs) and all(abs(a - b) <= 0.03 for a, b in zip(ui["confs"], ref_confs))
        check("browser ONNX matches server PyTorch (counts per class)",
              ui["total"] == ref["summary"]["total"] and conf_ok,
              f"browser {ui['per_class']} {ui['confs']} | server {ref['summary']['per_class']} {ref_confs}")
        check("timing shown", page.locator("#m-inf").inner_text().endswith("ms"),
              f"inference {page.locator('#m-inf').inner_text()}, total {page.locator('#m-total').inner_text()}, first load+detect {first_ms} ms")
        page.screenshot(path=str(out / "demo-image.png"))

        # EXIF-rotated copy gives the same result and an upright, correctly proportioned view
        run_detect(page, rotated)
        ui2 = ui_result(page)
        box = page.evaluate("(() => { const m = document.getElementById('media'); return [m.clientWidth, m.clientHeight]; })()")
        nat = page.evaluate("[document.getElementById('photo').naturalWidth, document.getElementById('photo').naturalHeight]")
        check("EXIF orientation: same detections as upright", ui2["total"] == ui["total"], f"{ui2['per_class']}")
        check("EXIF orientation: displayed upright with correct aspect", nat == [1280, 934] and abs(box[0] / box[1] - 1280 / 934) < 0.01,
              f"natural {nat}, box {box}")
        page.screenshot(path=str(out / "demo-exif.png"))

        # Class filter and download
        page.check('input[name="classmode"][value="some"]')
        page.fill("#class-search", "person")
        page.wait_for_timeout(300)
        page.locator("#class-list li label", has_text="person").first.click()
        page.wait_for_timeout(600)
        page.wait_for_selector("#busy", state="hidden")
        check("class filter", all(t.startswith("person") for t in page.locator("#r-per-class li").all_inner_texts()))
        with page.expect_download() as dl:
            page.click("#download")
        data = Path(dl.value.path()).read_bytes()
        w, h = Image.open(io.BytesIO(data)).size
        check("annotated download upright at original size", dl.value.suggested_filename == "objectlens_street_exif6_coco.png" and (w, h) == (1280, 934),
              f"{dl.value.suggested_filename} {w}x{h}")
        page.check('input[name="classmode"][value="all"]')

        page.check('input[name="model"][value="open"]')
        page.wait_for_function("/4,585 available/.test(document.getElementById('class-summary').textContent)")
        run_detect(page, STREET)
        opened = ui_result(page)
        check("open vocabulary runs in the browser", opened["total"] > 0 and len(opened["confs"]) == opened["total"],
              opened["per_class"])
        page.check('input[name="model"][value="coco"]')

        # Corrupted file
        bad = out / "broken.jpg"
        bad.write_bytes(b"\xff\xd8\xff not really a jpeg")
        page.set_input_files("#file", str(bad))
        page.wait_for_selector("#alert:not([hidden])")
        check("corrupted image handled", "could not be opened" in page.locator("#alert-text").inner_text())
        page.click("#alert-close")

        # Live camera (fake device)
        page.click("#mode-camera")
        page.click("#cam-start")
        page.wait_for_function("document.getElementById('stage-state').textContent === 'Live'", timeout=20000)
        page.wait_for_timeout(6000)
        fps = page.locator("#m-fps").inner_text()
        check("live camera in browser", fps != "–" and page.locator("#r-total").inner_text() != "–",
              f"fps={fps}, inference {page.locator('#m-inf').inner_text()}, objects {page.locator('#r-total').inner_text()}")
        page.screenshot(path=str(out / "demo-camera.png"))
        page.click("#cam-stop")
        check("camera stopped and released", page.evaluate("!document.getElementById('video').srcObject"))

        for vw, vh, name in [(1024, 768, "tablet"), (390, 844, "mobile")]:
            page.set_viewport_size({"width": vw, "height": vh})
            page.wait_for_timeout(300)
            check(f"no horizontal overflow at {vw}px", not page.evaluate("document.documentElement.scrollWidth > innerWidth + 1"))
            page.screenshot(path=str(out / f"demo-{name}.png"), full_page=name == "mobile")

        check("no requests to other origins (nothing uploaded)", not foreign, foreign[:5])
        check("no console errors", not errors, errors[:5])
        browser.close()

    passed = sum(ok for _, ok, _ in results)
    print(f"\n{passed}/{len(results)} checks passed")
    (out / "demo-results.json").write_text(json.dumps(results, indent=1, default=str))
    raise SystemExit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
