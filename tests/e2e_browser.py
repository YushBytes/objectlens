"""Browser end-to-end check for the ObjectLens UI (run manually; not collected by pytest).

    python tests/e2e_browser.py --url http://127.0.0.1:8765 --fake-video cam.y4m --out shots/ \
        [--hosted-image rock.jpg]   # optional: makes ONE real Roboflow request

Needs `pip install playwright` (any environment) and Microsoft Edge or Chrome installed.
Local-model checks use real inference. Hosted webcam throttling and error states are checked with
network-level mocks (labelled MOCK) so no Roboflow credits are spent.
"""
import argparse
import json
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "street_cc0.jpg"
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{' - ' + str(detail) if detail else ''}")


def text(page, sel):
    return page.locator(sel).inner_text().strip()


def wait_result(page, timeout=60000):
    page.wait_for_function("document.getElementById('r-total').textContent !== '–'", timeout=timeout)
    page.wait_for_selector("#busy", state="hidden", timeout=timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--fake-video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--channel", default="msedge")
    ap.add_argument("--hosted-image")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    key = ""
    env = ROOT / ".env"
    if env.exists():
        m = re.search(r"^ROBOFLOW_API_KEY=(.*)$", env.read_text(), re.M)
        key = (m.group(1).strip() if m else "")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            f"--use-file-for-fake-video-capture={args.fake_video}"])
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, permissions=["camera"], accept_downloads=True)
        page = ctx.new_page()
        console_errors, failed = [], []
        page.on("console", lambda m: m.type == "error" and console_errors.append(m.text))
        page.on("pageerror", lambda e: console_errors.append(str(e)))
        page.on("requestfailed", lambda r: failed.append(r.url))
        requests_log = []
        page.on("request", lambda r: requests_log.append((time.time(), r.method, r.url)))

        # 1. Startup
        page.goto(args.url)
        page.wait_for_function("document.getElementById('status-text').textContent === 'Server online'")
        check("startup: server online, no camera request on load", page.evaluate("!document.getElementById('video').srcObject"))
        check("default model is YOLO26n", page.locator('input[name="model"][value="coco"]').is_checked())
        page.screenshot(path=str(out / "01-start-camera-off.png"))

        # 2. Image detection (real, local)
        page.click("#mode-image")
        page.set_input_files("#file", str(SAMPLE))
        page.wait_for_function("document.getElementById('photo').naturalWidth > 0")
        page.click("#img-detect")
        wait_result(page)
        total = int(text(page, "#r-total"))
        per_class = page.locator("#r-per-class li").all_inner_texts()
        boxes = page.evaluate("""() => { const c = document.getElementById('overlay');
            const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0;
            for (let i = 3; i < d.length; i += 4) if (d[i]) n++; return n; }""")
        check("image detection (YOLO26n) shows results", total > 0, f"{total} objects {per_class}")
        check("bounding boxes drawn on overlay", boxes > 0, f"{boxes} painted px")
        check("no FPS for still image", text(page, "#m-fps") == "–")
        check("timing shown", text(page, "#m-inf").endswith("ms") and text(page, "#m-rtt").endswith("ms"),
              f"inference {text(page, '#m-inf')}, round trip {text(page, '#m-rtt')}")
        page.screenshot(path=str(out / "02-image-coco.png"))

        # 3. Download annotated image (must match current result, original size)
        with page.expect_download() as dl:
            page.click("#download")
        d = dl.value
        path = out / d.suggested_filename
        d.save_as(path)
        head = path.read_bytes()[:24]  # PNG IHDR holds width and height
        w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        check("annotated download", d.suggested_filename == "objectlens_street_cc0_coco.png" and (w, h) == (1280, 934),
              f"{d.suggested_filename} {w}x{h}")

        # 4. Confidence change re-runs once on release
        before = len([r for r in requests_log if r[2].endswith("/api/detect")])
        page.evaluate("""() => { const s = document.getElementById('conf');
            for (const v of [0.5, 0.6, 0.7, 0.9]) { s.value = v; s.dispatchEvent(new Event('input')); }
            s.dispatchEvent(new Event('change')); }""")
        page.wait_for_timeout(400)
        wait_result(page)
        page.wait_for_timeout(300)
        after = len([r for r in requests_log if r[2].endswith("/api/detect")])
        hi_total = int(text(page, "#r-total"))
        check("slider drag sends one request", after - before == 1, f"{after - before} request(s)")
        check("higher threshold gives <= detections", hi_total <= total and "0.90" in text(page, "#result-meta"),
              f"{total} -> {hi_total} ({text(page, '#result-meta')})")
        page.click("#conf-reset")
        page.wait_for_timeout(400)
        wait_result(page)

        # 5. Class filter
        page.check('input[name="classmode"][value="some"]')
        page.wait_for_timeout(500)
        wait_result(page)
        check("empty selection = no detections (not an error)", text(page, "#r-total") == "0"
              and page.locator("#class-empty-warn").is_visible() and page.locator("#alert").is_hidden())
        page.fill("#class-search", "person")
        page.wait_for_timeout(300)
        page.locator("#class-list li label", has_text=re.compile(r"^person$")).click()
        page.wait_for_timeout(500)
        wait_result(page)
        pc = page.locator("#r-per-class li").all_inner_texts()
        check("class filter 'person' only", all(t.startswith("person") for t in pc) and "1 class filter" in text(page, "#result-meta"), pc)
        page.screenshot(path=str(out / "03-class-filter.png"))

        # 6. Model switch resets classes + results; YOLOE vocabulary is searchable and bounded
        page.check('input[name="model"][value="open"]')
        check("model switch clears result", text(page, "#r-total") == "–")
        check("model switch resets class filter", page.locator('input[name="classmode"][value="all"]').is_checked())
        page.wait_for_function("/4,585/.test(document.getElementById('class-summary').textContent)", timeout=60000)
        page.check('input[name="classmode"][value="some"]')
        rows = page.locator("#class-list li").count()
        check("YOLOE class list bounded", rows <= 100, f"{rows} rows rendered of 4,585")
        page.fill("#class-search", "shoe")
        page.wait_for_timeout(300)
        check("YOLOE class search", page.locator("#class-list li").count() > 0, page.locator("#class-list li").all_inner_texts()[:5])
        page.check('input[name="classmode"][value="all"]')
        page.click("#img-detect")
        wait_result(page, 120000)
        check("open-vocabulary detection", int(text(page, "#r-total")) > 0, page.locator("#r-per-class li").all_inner_texts())
        page.screenshot(path=str(out / "04-image-yoloe.png"))

        # 7. Stale result prevention: switch model while a request is in flight
        page.click("#img-detect")
        page.wait_for_timeout(30)
        page.check('input[name="model"][value="coco"]')
        page.wait_for_timeout(2500)
        check("in-flight result from previous model discarded", text(page, "#r-total") == "–" and page.locator("#download").is_disabled())

        # 7b. EXIF orientation, JPEG download, image replacement and reset (real inference)
        from PIL import Image  # noqa: E402  (only needed here)
        exif = Image.Exif()
        exif[0x0112] = 6
        rotated = out / "street_exif6.jpg"
        Image.open(SAMPLE).convert("RGB").transpose(Image.ROTATE_90).save(rotated, "JPEG", exif=exif.tobytes(), quality=95)
        page.set_input_files("#file", str(SAMPLE))
        page.wait_for_function("document.getElementById('photo').naturalWidth > 0")
        page.click("#img-detect")
        wait_result(page)
        upright_counts = page.locator("#r-per-class li").all_inner_texts()
        page.set_input_files("#file", str(rotated))  # replace image: previous result must disappear
        check("replacing the image clears the old result", text(page, "#r-total") == "–" and page.locator("#download").is_disabled())
        page.wait_for_function("document.getElementById('photo').naturalWidth > 0")
        page.click("#img-detect")
        wait_result(page)
        box = page.evaluate("[document.getElementById('media').clientWidth, document.getElementById('media').clientHeight]")
        nat = page.evaluate("[document.getElementById('photo').naturalWidth, document.getElementById('photo').naturalHeight]")
        check("EXIF-rotated photo: same detections as upright", page.locator("#r-per-class li").all_inner_texts() == upright_counts,
              page.locator("#r-per-class li").all_inner_texts())
        check("EXIF-rotated photo: shown upright, boxes on server coordinates", nat == [1280, 934] and abs(box[0] / box[1] - 1280 / 934) < 0.01,
              f"natural {nat}, box {box}")
        page.screenshot(path=str(out / "04b-exif-rotated.png"))
        page.select_option("#dl-format", "jpg")
        with page.expect_download() as dl:
            page.click("#download")
        jpg = Image.open(dl.value.path())
        check("annotated JPEG download, upright original size", dl.value.suggested_filename == "objectlens_street_exif6_coco.jpg"
              and jpg.format == "JPEG" and jpg.size == (1280, 934), f"{dl.value.suggested_filename} {jpg.format} {jpg.size}")
        page.select_option("#dl-format", "png")
        page.click("#img-clear")
        check("clear resets the image workspace", page.locator("#empty-image").is_visible() and text(page, "#r-total") == "–"
              and page.locator("#img-detect").is_disabled())

        # 8. Live camera (fake device, real local inference)
        page.click("#mode-image")
        page.click("#mode-camera")
        page.click("#cam-start")
        page.wait_for_function("document.getElementById('stage-state').textContent === 'Live'", timeout=20000)
        page.wait_for_timeout(5000)
        fps = text(page, "#m-fps")
        frames = len([r for r in requests_log if r[2].endswith("/api/frame")])
        check("live camera detection", text(page, "#r-total") not in ("–",) and fps != "–", f"fps={fps}, frames sent={frames}, objects={text(page, '#r-total')}")
        page.screenshot(path=str(out / "05-live-camera.png"))
        with page.expect_download() as dl:
            page.click("#download")
        check("save annotated camera frame", dl.value.suggested_filename.startswith("objectlens_camera-frame_coco"), dl.value.suggested_filename)

        page.click("#cam-stop")
        n0 = len([r for r in requests_log if r[2].endswith("/api/frame")])
        page.wait_for_timeout(1500)
        n1 = len([r for r in requests_log if r[2].endswith("/api/frame")])
        check("camera stop releases tracks and stops requests",
              page.evaluate("!document.getElementById('video').srcObject") and n1 - n0 <= 1 and text(page, "#stage-state") == "Camera off",
              f"{n1 - n0} request(s) after stop")

        # leaving camera workspace releases the camera
        page.click("#cam-start")
        page.wait_for_function("!!document.getElementById('video').srcObject")
        page.click("#mode-image")
        check("leaving camera mode releases camera", page.evaluate("!document.getElementById('video').srcObject"))
        page.click("#mode-camera")

        # 9. Camera disconnected
        page.click("#cam-start")
        page.wait_for_function("!!document.getElementById('video').srcObject")
        page.evaluate("document.getElementById('video').srcObject.getVideoTracks()[0].dispatchEvent(new Event('ended'))")
        page.wait_for_timeout(300)
        check("camera disconnect handled", "disconnected" in text(page, "#alert-text"), text(page, "#alert-text"))

        # 10. Hosted throttling (MOCK: /api/frame intercepted, no Roboflow calls)
        hosted_calls = []

        def fake_frame(route):
            body = route.request.post_data_buffer or b""
            if b'name="model"\r\n\r\ngestures' not in body:
                return route.continue_()
            hosted_calls.append(time.time())
            time.sleep(0.3)
            route.fulfill(json={"model": "gestures", "width": 640, "height": 480, "detections": [
                {"class": "rock", "confidence": 0.8, "box": [100, 100, 300, 300]}],
                "summary": {"total": 1, "unique_classes": 1, "per_class": {"rock": 1}, "confidences": [0.8],
                            "average_confidence": 0.8, "model": "gestures", "conf_threshold": 0.4, "class_filter": None},
                "timing": {"inference_ms": 60, "inference_includes_network": False, "hosted_roundtrip_ms": 280,
                           "total_ms": 285, "processed_fps": 0.6}})
        page.route("**/api/frame", fake_frame)
        page.click("#alert-close")
        page.check('input[name="model"][value="gestures"]')
        page.click("#cam-start")
        page.wait_for_function("!!document.getElementById('video').srcObject")
        page.wait_for_timeout(2500)
        check("MOCK hosted: no frames sent until explicit start", len(hosted_calls) == 0 and text(page, "#stage-state") == "Camera on · paused")
        page.click("#live-toggle")
        check("MOCK hosted: external-service indicator visible", page.locator("#hosted-flag").is_visible())
        page.wait_for_timeout(7000)
        gaps = [round(b - a, 2) for a, b in zip(hosted_calls, hosted_calls[1:])]
        check("MOCK hosted: >=1.5 s between requests, none overlapping", gaps and min(gaps) >= 1.45, f"{len(hosted_calls)} calls, gaps {gaps}")
        page.screenshot(path=str(out / "06-hosted-live-mock.png"))
        page.click("#live-toggle")
        c0 = len(hosted_calls)
        page.wait_for_timeout(3000)
        check("MOCK hosted: requests stop immediately when paused", len(hosted_calls) - c0 <= 0, f"{len(hosted_calls) - c0} after pause")

        # 429 handling
        page.unroute("**/api/frame")
        page.route("**/api/frame", lambda r: r.fulfill(status=429, json={"error": "Roboflow rate limit reached."}))
        page.click("#live-toggle")
        page.wait_for_timeout(800)
        check("MOCK hosted: 429 pauses detection with message", "rate limit" in text(page, "#alert-text").lower()
              and text(page, "#stage-state") == "Camera on · paused", text(page, "#alert-text"))
        page.unroute("**/api/frame")
        page.click("#cam-stop")
        page.check('input[name="model"][value="coco"]')

        # 11. Backend unavailable (MOCK: requests aborted)
        page.click("#mode-image")
        page.set_input_files("#file", str(SAMPLE))
        page.wait_for_function("document.getElementById('photo').naturalWidth > 0")
        page.route("**/api/**", lambda r: r.abort())
        page.click("#img-detect")
        page.wait_for_selector("#alert:not([hidden])")
        check("backend offline handled", "Cannot reach" in text(page, "#alert-text") and text(page, "#status-text") == "Server offline")
        page.unroute("**/api/**")
        page.click("#alert-action")
        wait_result(page)
        check("retry recovers after backend returns", text(page, "#status-text") == "Server online")

        # 12. Invalid file
        bad = out / "not-an-image.png"
        bad.write_bytes(b"this is not a png")
        page.set_input_files("#file", str(bad))
        page.wait_for_selector("#alert:not([hidden])")
        check("corrupted image rejected", "could not be opened" in text(page, "#alert-text"), text(page, "#alert-text"))
        page.click("#alert-close")

        # 13. Model information dialog
        page.click("#btn-info")
        page.wait_for_timeout(500)
        info = text(page, "#info-dialog")
        check("model info dialog", all(s in info for s in ("YOLO26n", "YOLOE-11s", "Roboflow", "CC BY 4.0", "does not train")))
        page.screenshot(path=str(out / "07-model-info.png"))
        page.keyboard.press("Escape")

        # 14. Optional: ONE real hosted image request
        if args.hosted_image:
            page.check('input[name="model"][value="gestures"]')
            page.set_input_files("#file", args.hosted_image)
            page.wait_for_function("document.getElementById('photo').naturalWidth > 0")
            page.click("#img-detect")
            wait_result(page)
            check("REAL hosted image detection", True, f"{text(page, '#r-per-class')!r} inf={text(page, '#m-inf')} roboflow={text(page, '#m-hosted')}")
            page.screenshot(path=str(out / "08-hosted-image-real.png"))
            page.check('input[name="model"][value="coco"]')

        # 15. Responsive layouts
        for w, h, name in [(1440, 900, "desktop"), (1024, 768, "tablet"), (390, 844, "mobile")]:
            page.set_viewport_size({"width": w, "height": h})
            page.wait_for_timeout(300)
            overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1")
            check(f"no horizontal overflow at {w}px", not overflow)
            page.screenshot(path=str(out / f"09-{name}.png"), full_page=(name == "mobile"))
        page.set_viewport_size({"width": 1440, "height": 900})

        # 16. Credentials not exposed
        html = page.content()
        js = page.evaluate("fetch('/static/app.js').then(r => r.text())")
        storage = page.evaluate("JSON.stringify({...localStorage}) + JSON.stringify({...sessionStorage})")
        check("API key not in page, JS, storage", key and key not in html and key not in js and key not in storage
              and storage == "{}{}", "key loaded from .env for comparison" if key else "no key in .env to compare")

        # 17. Keyboard focus
        page.keyboard.press("Tab")
        check("keyboard focus reaches controls", page.evaluate("document.activeElement !== document.body"))

        # Camera permission denied (separate context with the API rejecting)
        ctx2 = browser.new_context(viewport={"width": 1280, "height": 800})
        ctx2.add_init_script("""navigator.mediaDevices.getUserMedia = () =>
            Promise.reject(new DOMException('denied', 'NotAllowedError'));""")
        p2 = ctx2.new_page()
        p2.goto(args.url)
        p2.wait_for_function("document.getElementById('status-text').textContent === 'Server online'")
        p2.click("#cam-start")
        p2.wait_for_selector("#alert:not([hidden])")
        check("camera permission denied handled", "permission was denied" in text(p2, "#alert-text"), text(p2, "#alert-text"))
        p2.screenshot(path=str(out / "10-camera-denied.png"))
        ctx2.close()

        real_errors = [e for e in console_errors if "Failed to load resource" not in e and "ERR_FAILED" not in e]
        check("no unexpected console errors", not real_errors, real_errors[:5])
        browser.close()

    passed = sum(ok for _, ok, _ in results)
    print(f"\n{passed}/{len(results)} checks passed")
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    raise SystemExit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
