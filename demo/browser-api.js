/* ObjectLens browser demo: serves the app's /api/* requests using ONNX Runtime Web. */
(() => {
"use strict";

const CONFIG = { conf_default: 0.4, conf_min: 0.01, conf_max: 0.99, max_upload_mb: 10, max_side: 8000, default_model: "coco", annotated_formats: ["png", "jpg"] };
const STRIDE = 32, IOU = 0.5, MAX_DET = 300;
const LOCAL_ONLY = "Available in the local ObjectLens app only (it needs the Python server).";
const assets = {
  coco: { stem: "yolo26n", size: 640 },
  ...(window.OBJECTLENS_OPEN_MODEL ? { open: { stem: "yoloe-11s-seg-pf", size: 480, withNms: true } } : {}),
  ...(window.OBJECTLENS_GESTURE_MODEL ? { "gestures-local": { stem: "objectlens-gestures", size: 416 } } : {}),
};

const metadata = new Map();
const sessions = new Map();
const loaded = new Set();
let queue = Promise.resolve(); // one inference at a time
const meters = new Map(); // webcam session -> frame timestamps

class HttpError extends Error { constructor(status, msg) { super(msg); this.status = status; } }

function json(body, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function loadMeta(id) {
  if (!metadata.has(id)) {
    const request = nativeFetch(`models/${assets[id].stem}.json`).then((response) => {
      if (!response.ok) throw new Error("Model metadata unavailable");
      return response.json();
    }).catch(() => {
      metadata.delete(id);
      throw new HttpError(503, "The browser model labels could not be loaded. Try again.");
    });
    metadata.set(id, request);
  }
  return metadata.get(id);
}

function loadModel(id) {
  if (!sessions.has(id)) {
    sessions.set(id, (async () => {
      ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
      // GitHub Pages is not cross-origin isolated, so threads are unavailable there.
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const session = await ort.InferenceSession.create(`models/${assets[id].stem}.onnx`, {
        executionProviders: ["wasm"], graphOptimizationLevel: "all",
      });
      loaded.add(id);
      return session;
    })().catch(() => {
      sessions.delete(id);
      throw new HttpError(503, "The browser model could not be loaded. Check your connection and try again.");
    }));
  }
  return sessions.get(id);
}

function parseConf(v) {
  if (v == null || v === "") return CONFIG.conf_default;
  const c = Number(v);
  if (!Number.isFinite(c)) throw new HttpError(400, "Confidence threshold must be a number.");
  if (c < CONFIG.conf_min || c > CONFIG.conf_max) throw new HttpError(400, `Confidence threshold must be between ${CONFIG.conf_min} and ${CONFIG.conf_max}.`);
  return c;
}

async function decode(file) {
  if (!file || !file.size) throw new HttpError(400, "No image data received.");
  if (file.size > CONFIG.max_upload_mb * 1048576) throw new HttpError(413, `Upload too large. Maximum size is ${CONFIG.max_upload_mb} MB.`);
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: "from-image" }); } // apply EXIF like OpenCV
  catch { throw new HttpError(415, "Unsupported or corrupted image. Use JPEG, PNG, WebP or BMP."); }
  if (Math.max(bmp.width, bmp.height) > CONFIG.max_side) { bmp.close(); throw new HttpError(413, `Image is too large (${bmp.width}x${bmp.height}). Maximum side is ${CONFIG.max_side}px.`); }
  return bmp;
}

function letterbox(bmp, { size, withNms }) {
  const w = bmp.width, h = bmp.height;
  const r = Math.min(size / w, size / h);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const W = withNms ? size : Math.ceil(nw / STRIDE) * STRIDE;
  const H = withNms ? size : Math.ceil(nh / STRIDE) * STRIDE;
  const left = Math.round((W - nw) / 2 - 0.1), top = Math.round((H - nh) / 2 - 0.1);
  const c = new OffscreenCanvas(W, H);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingQuality = "medium";
  ctx.drawImage(bmp, left, top, nw, nh);
  const px = ctx.getImageData(0, 0, W, H).data;
  const plane = W * H, data = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    data[i] = px[i * 4] / 255;
    data[plane + i] = px[i * 4 + 1] / 255;
    data[2 * plane + i] = px[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", data, [1, 3, H, W]), r, left, top };
}

function iou(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

function rawDetections(out, conf) {
  const [, rows, n] = out.dims; // [1, 4 + classes, anchors]
  const d = out.data, cand = [];
  for (let i = 0; i < n; i++) {
    let best = 0, cls = 0;
    for (let c = 4; c < rows; c++) { const s = d[c * n + i]; if (s > best) { best = s; cls = c - 4; } }
    if (best < conf) continue;
    const cx = d[i], cy = d[n + i], bw = d[2 * n + i], bh = d[3 * n + i];
    cand.push({ score: best, cls, box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] });
  }
  cand.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const c of cand) { // greedy class-aware non-maximum suppression
    if (kept.length >= MAX_DET) break;
    if (kept.every((k) => k.cls !== c.cls || iou(k.box, c.box) <= IOU)) kept.push(c);
  }
  return kept;
}

function boxedDetections(out, conf) {
  const [, count, columns] = out.dims; // x1, y1, x2, y2, score, class, optional mask coefficients
  const detections = [];
  for (let index = 0; index < count; index++) {
    const start = index * columns;
    const score = out.data[start + 4];
    if (score >= conf) {
      detections.push({ score, cls: out.data[start + 5], box: Array.from(out.data.subarray(start, start + 4)) });
    }
  }
  return detections;
}

function scaleDetections(kept, names, lb, w, h) {
  const clamp = (v, hi) => Math.min(Math.max(v, 0), hi);
  return kept.map((k) => {
    const [x1, y1, x2, y2] = k.box;
    return {
      class: names[k.cls],
      confidence: Math.round(k.score * 1e4) / 1e4,
      box: [clamp((x1 - lb.left) / lb.r, w), clamp((y1 - lb.top) / lb.r, h), clamp((x2 - lb.left) / lb.r, w), clamp((y2 - lb.top) / lb.r, h)]
        .map((v) => Math.round(v * 10) / 10),
    };
  });
}

function summarize(dets, id, conf, classes) {
  const per = Object.create(null);
  for (const d of dets) per[d.class] = (per[d.class] || 0) + 1;
  const confs = dets.map((d) => d.confidence);
  return {
    total: dets.length, unique_classes: Object.keys(per).length,
    per_class: Object.fromEntries(Object.entries(per).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))),
    confidences: confs,
    average_confidence: confs.length ? Math.round((confs.reduce((a, b) => a + b, 0) / confs.length) * 1e4) / 1e4 : null,
    model: id, conf_threshold: conf, class_filter: classes,
  };
}

function parseClasses(raw, id, names) {
  if (raw == null || raw === "") return null;
  let c;
  try { c = JSON.parse(raw); } catch { throw new HttpError(400, "'classes' must be a JSON list."); }
  if (!Array.isArray(c) || !c.every((x) => typeof x === "string")) throw new HttpError(400, "'classes' must be a list of class names.");
  const unknown = c.filter((x) => !names.includes(x));
  if (unknown.length) throw new HttpError(400, `Class(es) not supported by model '${id}': ${unknown.slice(0, 5).join(", ")}.`);
  return [...new Set(c)];
}

function checkModel(model) {
  if (Object.hasOwn(assets, model)) return;
  if (model === "open" || model === "gestures") throw new HttpError(503, LOCAL_ONLY);
  throw new HttpError(400, `Unknown model '${model}'.`);
}

async function detect(form) {
  const t0 = performance.now();
  const id = form.get("model") || "coco";
  checkModel(id);
  const conf = parseConf(form.get("conf"));
  const { names } = await loadMeta(id);
  const classes = parseClasses(form.get("classes"), id, names);
  const bmp = await decode(form.get("image"));
  const w = bmp.width, h = bmp.height;
  try {
    const asset = assets[id];
    const session = await loadModel(id);
    const lb = letterbox(bmp, asset);
    const run = queue.then(async () => {
      const t = performance.now();
      const out = await session.run({ [session.inputNames[0]]: lb.tensor }, [session.outputNames[0]]);
      return { out: out[session.outputNames[0]], ms: performance.now() - t };
    });
    queue = run.catch(() => {});
    let res;
    try { res = await run; } catch { throw new HttpError(500, "Inference failed unexpectedly."); }
    const kept = asset.withNms ? boxedDetections(res.out, conf) : rawDetections(res.out, conf);
    let dets = scaleDetections(kept, names, lb, w, h);
    if (classes) dets = dets.filter((d) => classes.includes(d.class));
    return {
      model: id, width: w, height: h, detections: dets, summary: summarize(dets, id, conf, classes),
      timing: { inference_ms: Math.round(res.ms * 10) / 10, inference_includes_network: false, total_ms: Math.round((performance.now() - t0) * 10) / 10 },
    };
  } finally { bmp.close(); }
}

function fps(sessionId) {
  const now = performance.now() / 1000;
  const t = meters.get(sessionId) || [];
  t.push(now);
  while (now - t[0] > 3) t.shift();
  meters.set(sessionId, t);
  return t.length < 2 ? null : Math.round(((t.length - 1) / (t[t.length - 1] - t[0])) * 100) / 100;
}

function color(name) { // matches the server's palette idea: stable colour per class
  let hsh = 0;
  for (const ch of name) hsh = (hsh * 31 + ch.codePointAt(0)) >>> 0;
  return `hsl(${hsh % 360} 70% 45%)`;
}

async function annotate(form, fmt) {
  if (!["png", "jpg"].includes(fmt)) throw new HttpError(400, "format must be 'png' or 'jpg'.");
  let dets;
  try { dets = JSON.parse(form.get("detections") || ""); } catch { throw new HttpError(400, "'detections' must be JSON."); }
  if (!Array.isArray(dets) || dets.length > 1000) throw new HttpError(400, "'detections' must be a list of at most 1000 items.");
  const bmp = await decode(form.get("image"));
  const c = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = c.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  const scale = Math.max(bmp.width, bmp.height) / 1000;
  const lw = Math.max(1, Math.round(2 * scale)), fs = Math.max(11, Math.round(15 * scale));
  ctx.font = `600 ${fs}px system-ui, sans-serif`;
  ctx.textBaseline = "top";
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.box.map(Number);
    if (![x1, y1, x2, y2].every(Number.isFinite) || typeof d.class !== "string") continue;
    ctx.strokeStyle = ctx.fillStyle = color(d.class);
    ctx.lineWidth = lw;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${d.class} ${Number(d.confidence).toFixed(2)}`;
    const tw = ctx.measureText(label).width + 8, th = fs + 6;
    const ty = y1 - th >= 0 ? y1 - th : y1;
    ctx.fillRect(x1, ty, tw, th);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x1 + 4, ty + 3);
  }
  bmp.close();
  const blob = await c.convertToBlob({ type: fmt === "jpg" ? "image/jpeg" : "image/png", quality: 0.92 });
  const stem = ((form.get("filename") || "image").replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40)) || "image";
  return new Response(blob, { headers: { "Content-Type": blob.type, "Content-Disposition": `attachment; filename=objectlens_${stem}_${form.get("model") || "coco"}.${fmt}` } });
}

const MODELS = [
  { id: "coco", label: "Common objects", kind: "yolo", name: "YOLO26n", task: "Object detection (COCO)", execution: "local",
    description: "YOLO26 nano running in your browser with ONNX Runtime Web.",
    tradeoff: "Runs in this browser tab with WebAssembly. Slower than the local app.", limitations: "Only the 80 COCO categories.",
    attribution: "Ultralytics YOLO26 pretrained weights (AGPL-3.0), exported to ONNX; ONNX Runtime Web (MIT).",
    available: true, unavailable_reason: null },
  { id: "open", label: "Open vocabulary", kind: "yolo", name: "YOLOE-11s prompt-free", task: "Open-vocabulary object detection", execution: "local",
    description: "4,585 built-in classes.", tradeoff: "Larger download and slower inference than YOLO26n.", limitations: "Fine-grained labels can overlap.",
    attribution: "Ultralytics YOLOE (AGPL-3.0).", available: !!assets.open, unavailable_reason: assets.open ? null : LOCAL_ONLY },
  { id: "gestures", label: "Hand gestures", kind: "roboflow", name: "Rock-paper-scissors YOLO26s (Roboflow)", task: "Hand gesture detection", execution: "hosted",
    description: "", tradeoff: "Needs a private Roboflow API key, which must never be published in a static site.",
    limitations: "Local app only.", attribution: "'rockpaperscissors' by madhurrs-workspace on Roboflow Universe (CC BY 4.0).",
    available: false, unavailable_reason: "Local app only: it needs a private Roboflow API key kept on a server." },
];
if (assets["gestures-local"]) MODELS.push({
  id: "gestures-local", label: "Hand gestures (local)", kind: "yolo", name: "ObjectLens gesture detector",
  task: "Hand gesture and face detection", execution: "local",
  description: "ObjectLens YOLO26n fine-tuned for hand gestures and faces.",
  tradeoff: "Runs in this browser tab.", limitations: "Four classes: face, paper, peace-sign, and rock.",
  attribution: "Ultralytics YOLO26n and the CC BY 4.0 rockpaperscissors dataset.",
  available: true, unavailable_reason: null,
});

async function route(path, opts) {
  const url = new URL(path, location.href);
  const p = url.pathname.replace(/^.*\/api\//, "/api/");
  const method = (opts?.method || "GET").toUpperCase();
  if (method === "GET" && p === "/api/health") return json({ status: "ok", loaded_models: [...loaded].sort(), hosted_configured: false });
  if (method === "GET" && p === "/api/config") return json(CONFIG);
  if (method === "GET" && p === "/api/models") return json({ models: MODELS });
  const m = /^\/api\/models\/([^/]+)\/classes$/.exec(p);
  if (method === "GET" && m) {
    const id = decodeURIComponent(m[1]);
    if (id === "gestures") return json({ model: id, classes: ["face", "paper", "peace-sign", "rock"], count: 4 });
    checkModel(id);
    const names = (await loadMeta(id)).names;
    return json({ model: id, classes: names, count: names.length });
  }
  if (method === "POST" && (p === "/api/detect" || p === "/api/frame")) {
    const form = opts.body;
    const sid = form.get("session");
    if (p === "/api/frame" && !/^[A-Za-z0-9_-]{1,64}$/.test(sid || "")) throw new HttpError(400, "Missing or invalid 'session' id.");
    const r = await detect(form);
    if (p === "/api/frame") r.timing.processed_fps = fps(sid);
    return json(r);
  }
  if (method === "POST" && p === "/api/annotate") return annotate(opts.body, url.searchParams.get("format") || "png");
  throw new HttpError(404, "Not found.");
}

const nativeFetch = window.fetch.bind(window);
window.fetch = async (input, opts = {}) => {
  const path = typeof input === "string" ? input : input.url;
  if (!/^\/?api\//.test(path) && !/\/api\//.test(new URL(path, location.href).pathname)) return nativeFetch(input, opts);
  if (opts.signal?.aborted) throw new DOMException("Aborted", "AbortError");
  try {
    return await route(path, opts);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    if (e instanceof HttpError) return json({ error: e.message }, e.status);
    console.error(e);
    return json({ error: "Unexpected error in the browser demo." }, 500);
  }
};

loadModel("coco").catch(() => {}); // prefetch only the default model
})();
