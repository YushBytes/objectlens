/* ObjectLens frontend. Vanilla JS; every server string is rendered with textContent. */
(() => {
"use strict";

const $ = (id) => document.getElementById(id);
const HOSTED_INTERVAL_MS = 1500; // browser-side gap between hosted frames (server enforces >= 1 s)
const LOCAL_FRAME_MAX = 640;     // webcam frames are downscaled to this width before upload
const CLASS_LIST_LIMIT = 100;    // render at most this many class rows; search narrows the rest
const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const IMAGE_EXT = /\.(jpe?g|png|webp|bmp)$/i;
const DEMO = !!window.OBJECTLENS_DEMO; // static browser build: /api/* is served by browser-api.js

const S = {
  config: { conf_default: 0.4, conf_min: 0.01, conf_max: 0.99, max_upload_mb: 10 },
  models: [], model: "coco", conf: 0.4,
  classMode: "all", selected: new Set(), classes: {}, classSearch: "",
  mode: "camera",
  gen: 0,              // bumps whenever in-flight results must be discarded
  inflight: null,      // AbortController of the current request
  result: null,        // {data, source:{blob, name, w, h}, gen, rtt, live}
  stale: false,
  online: null,
  // camera
  stream: null, live: false, loopId: 0, session: null, lastHostedAt: 0, previousFrame: null,
  // image
  file: null, fileUrl: null,
};

const modelInfo = (id = S.model) => S.models.find((m) => m.id === id);
const isHosted = (id = S.model) => modelInfo(id)?.kind === "roboflow";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const newSession = () => (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2));
const fmtMs = (v) => (v == null ? "–" : `${v < 10 ? v.toFixed(1) : Math.round(v)} ms`);
const announce = (msg) => { $("sr").textContent = msg; };

function el(tag, props = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) if (c != null) n.append(c);
  return n;
}
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "ic");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}
function classColor(name) {
  let h = 0;
  for (const ch of name) h = (h * 31 + ch.codePointAt(0)) >>> 0;
  return `hsl(${h % 360} 70% 62%)`;
}

/* ---------- API ---------- */

class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    setOnline(false);
    throw new ApiError("Cannot reach the ObjectLens server. Is it still running?", 0);
  }
  setOnline(true);
  if (!res.ok) {
    let msg = `Request failed (HTTP ${res.status}).`;
    try { msg = (await res.json()).error || msg; } catch { /* non-JSON body */ }
    throw new ApiError(msg, res.status);
  }
  return res;
}

function setOnline(ok) {
  if (S.online === ok) return;
  S.online = ok;
  $("status").className = `status ${ok ? "ok" : "bad"}`;
  $("status-text").textContent = DEMO ? (ok ? "Runs in your browser" : "Demo error") : ok ? "Server online" : "Server offline";
  if (ok && $("alert").dataset.kind === "offline") hideAlert();
}

async function healthCheck() {
  try { await api("/api/health"); } catch { /* status already updated */ }
}

/* ---------- Alerts and busy state ---------- */

function showAlert(message, { action, onAction, kind = "" } = {}) {
  $("alert-text").textContent = message;
  $("alert").dataset.kind = kind;
  const btn = $("alert-action");
  btn.hidden = !action;
  if (action) { btn.textContent = action; btn.onclick = () => { hideAlert(); onAction(); }; }
  $("alert").hidden = false;
}
function hideAlert() { $("alert").hidden = true; $("alert").dataset.kind = ""; }
function showApiError(err, retry) {
  if (err.name === "AbortError") return;
  const offline = err.status === 0;
  showAlert(err.message, {
    kind: offline ? "offline" : "",
    action: retry ? "Retry" : null,
    onAction: retry,
  });
}
function setBusy(text) {
  $("busy").hidden = !text;
  if (text) $("busy-text").textContent = text;
}

/* ---------- Model selection ---------- */

function renderModels() {
  const list = $("model-list");
  list.replaceChildren();
  for (const m of S.models) {
    const input = el("input", { type: "radio", name: "model", value: m.id, checked: m.id === S.model, disabled: !m.available });
    input.addEventListener("change", () => selectModel(m.id));
    list.append(el("label", { class: "model" },
      input,
      el("span", { class: "model-name" }, m.label, el("span", { class: `badge ${m.execution}`, text: m.execution === "hosted" ? "Hosted" : "Local" })),
      el("span", { class: "model-sub", text: `${m.name}. ${m.tradeoff}` }),
      m.available ? null : el("span", { class: "model-reason", text: m.unavailable_reason }),
    ));
  }
}

function selectModel(id) {
  if (id === S.model) return;
  const wasLive = S.live;
  S.model = id;
  invalidate(); // drop the previous model's in-flight and displayed results
  resetClassFilter();
  loadClasses(id);
  updateModeUi();
  if (wasLive && isHosted(id)) {
    // never silently start sending frames to an external service
    stopLive();
    showAlert("Live detection paused: the gesture model runs on Roboflow's servers. Press “Start hosted detection” to send frames.");
  } else if (wasLive) {
    S.session = newSession();
  }
  announce(`Model changed to ${modelInfo().label}.`);
}

/* ---------- Classes ---------- */

async function loadClasses(id) {
  if (S.classes[id] !== undefined) return renderClasses();
  $("class-summary").textContent = "Loading…";
  try {
    const d = await (await api(`/api/models/${encodeURIComponent(id)}/classes`)).json();
    S.classes[id] = d.classes; // null = model does not expose its classes
  } catch (e) {
    S.classes[id] = undefined;
    $("class-summary").textContent = "Unavailable";
    return;
  }
  if (id === S.model) renderClasses();
}

function resetClassFilter() {
  S.classMode = "all";
  S.selected = new Set();
  S.classSearch = "";
  $("class-search").value = "";
  document.querySelector('input[name="classmode"][value="all"]').checked = true;
  renderClasses();
}

function renderClasses() {
  const names = S.classes[S.model];
  const some = S.classMode === "some";
  $("class-picker").hidden = !some;
  $("class-empty-warn").hidden = !(some && S.selected.size === 0);
  if (names === undefined) { $("class-summary").textContent = "Loading…"; return; }
  if (names === null) {
    $("class-summary").textContent = "Classes not listed";
    $("class-list").replaceChildren();
    return;
  }
  $("class-summary").textContent = some ? `${S.selected.size} of ${names.length} selected` : `${names.length.toLocaleString()} available`;
  if (!some) return;

  const chips = $("class-chips");
  chips.replaceChildren();
  const sel = [...S.selected];
  for (const name of sel.slice(0, 24)) {
    chips.append(el("button", { type: "button", class: "chip", "aria-label": `Remove ${name}`, onclick: () => toggleClass(name, false) }, name, icon("x")));
  }
  if (sel.length > 24) chips.append(el("span", { class: "muted small", text: `+${sel.length - 24} more` }));

  const q = S.classSearch.trim().toLowerCase();
  const matches = q ? names.filter((n) => n.toLowerCase().includes(q)) : names;
  const shown = matches.slice(0, CLASS_LIST_LIMIT);
  const list = $("class-list");
  list.replaceChildren(...shown.map((name, i) => {
    const cb = el("input", { type: "checkbox", id: `cls-${i}`, checked: S.selected.has(name) });
    cb.addEventListener("change", () => toggleClass(name, cb.checked));
    return el("li", {}, el("label", { for: `cls-${i}` }, cb, el("span", { text: name })));
  }));
  $("class-more").textContent = matches.length > shown.length
    ? `Showing ${shown.length} of ${matches.length.toLocaleString()} matches. Type to narrow the list.` : "";
  $("class-add-matching").disabled = shown.length === 0;
}

function toggleClass(name, on) {
  if (on) S.selected.add(name); else S.selected.delete(name);
  renderClasses();
  settingsChanged();
}

function classesParam() {
  return S.classMode === "all" ? null : JSON.stringify([...S.selected]);
}

/* ---------- Settings changes ---------- */

let rerunTimer = null;
function settingsChanged() {
  S.previousFrame = null;
  if (S.mode !== "image" || !S.result || S.result.live) return; // live camera picks settings up on the next frame
  if (isHosted()) { markStale(true); return; } // hosted calls cost credits: wait for the user
  clearTimeout(rerunTimer);
  rerunTimer = setTimeout(detectImage, 250);
}

function setConf(v) {
  S.conf = Math.min(S.config.conf_max, Math.max(S.config.conf_min, Number(v)));
  $("conf").value = S.conf;
  $("conf-out").textContent = S.conf.toFixed(2);
}

/* ---------- Results rendering ---------- */

function invalidate() {
  S.gen++;
  S.previousFrame = null;
  if (S.inflight) S.inflight.abort();
  S.inflight = null;
  S.result = null;
  clearTimeout(rerunTimer);
  setBusy(null);
  renderResult();
  drawOverlay();
}

function markStale(on) {
  S.stale = on;
  $("stale-note").hidden = !on;
  $("results").closest(".results").classList.toggle("is-stale", on);
  updateDownload();
  drawOverlay(); // boxes from an outdated result are hidden, summary is dimmed
}

function renderResult() {
  const r = S.result?.data;
  markStale(false);
  $("r-per-class").replaceChildren();
  $("r-dets").replaceChildren();
  $("r-dets-wrap").hidden = !r || r.detections.length === 0;
  $("r-empty").hidden = !r || r.detections.length > 0;
  const s = r?.summary;
  $("r-total").textContent = s ? s.total : "–";
  $("r-classes").textContent = s ? s.unique_classes : "–";
  $("r-avg").textContent = s?.average_confidence != null ? s.average_confidence.toFixed(2) : "–";
  $("result-meta").textContent = r
    ? `${modelInfo(r.model)?.name ?? r.model} · ≥ ${s.conf_threshold.toFixed(2)}${s.class_filter ? ` · ${s.class_filter.length} class filter` : ""} · ${S.result.live ? "live" : new Date().toLocaleTimeString()}`
    : "No result yet";
  if (r) {
    const max = Math.max(1, ...Object.values(s.per_class));
    for (const [name, n] of Object.entries(s.per_class)) {
      const bar = el("span", { class: "bar" }, el("i"));
      bar.firstChild.style.width = `${(n / max) * 100}%`;
      bar.firstChild.style.background = classColor(name);
      const sw = el("span", { class: "swatch" });
      sw.style.background = classColor(name);
      $("r-per-class").append(el("li", {}, sw, el("span", { text: name }), el("b", { text: String(n) }), bar));
    }
    const dets = [...r.detections].sort((a, b) => b.confidence - a.confidence).slice(0, 200);
    $("r-dets").replaceChildren(...dets.map((d) => el("li", {}, el("span", { text: d.confidence.toFixed(2) }), d.class)));
    $("r-dets-count").textContent = `(${r.detections.length})`;
  }
  renderMetrics();
  updateDownload();
}

function renderMetrics() {
  const r = S.result;
  const t = r?.data.timing;
  const hosted = r && isHosted(r.data.model);
  $("m-fps").textContent = r?.live && t.processed_fps != null ? t.processed_fps.toFixed(1) : "–";
  $("m-inf-label").textContent = hosted ? "Model inference (Roboflow)" : "Model inference";
  $("m-inf").textContent = t ? fmtMs(t.inference_ms) + (t.inference_includes_network ? " *" : "") : "–";
  $("m-total").textContent = t ? fmtMs(t.total_ms) : "–";
  $("m-rtt").textContent = r ? fmtMs(r.rtt) : "–";
  $("m-net").textContent = r ? fmtMs(Math.max(0, r.rtt - t.total_ms)) : "–";
  $("m-hosted-row").hidden = !hosted;
  $("m-hosted").textContent = hosted ? fmtMs(t.hosted_roundtrip_ms) : "–";
  $("m-total-label").textContent = DEMO ? "Total processing" : "Server processing";
  $("m-net-row").hidden = DEMO; // no network in the browser build
  $("m-note").textContent = hosted
    ? "Inference time is reported by Roboflow; its round trip adds upload and queueing."
    : DEMO ? "FPS: frames finished in the last 3 s (live camera only)."
    : "FPS: frames finished in the last 3 s (live camera only). Network = round trip − server time.";
}

/* ---------- Overlay ---------- */

function fitMedia() {
  const src = currentSourceSize();
  const media = $("media");
  if (!src) { media.hidden = true; return; }
  media.hidden = false;
  const stage = $("stage");
  const scale = Math.min(stage.clientWidth / src.w, stage.clientHeight / src.h);
  media.style.width = `${Math.floor(src.w * scale)}px`;
  media.style.height = `${Math.floor(src.h * scale)}px`;
  drawOverlay();
}

function currentSourceSize() {
  if (S.mode === "camera" && S.stream && $("video").videoWidth) return { w: $("video").videoWidth, h: $("video").videoHeight };
  if (S.mode === "image" && S.file && $("photo").naturalWidth) {
    // The server's decoded size (EXIF orientation applied) is the coordinate system of the boxes.
    const r = S.result?.data;
    return r ? { w: r.width, h: r.height } : { w: $("photo").naturalWidth, h: $("photo").naturalHeight };
  }
  return null;
}

function drawOverlay() {
  const c = $("overlay");
  const box = $("media");
  const dpr = window.devicePixelRatio || 1;
  const w = box.clientWidth, h = box.clientHeight;
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const r = S.result?.data;
  if (!r || !w || S.stale) return;
  const s = (w / r.width) * dpr; // result coordinates -> canvas pixels
  ctx.setTransform(s, 0, 0, s, 0, 0);
  const px = 1 / s * dpr; // one CSS pixel in result coordinates
  ctx.lineWidth = 2 * px;
  ctx.font = `600 ${12 * px}px system-ui, sans-serif`;
  ctx.textBaseline = "top";
  for (const d of r.detections) {
    const [x1, y1, x2, y2] = d.box;
    const color = classColor(d.class);
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${d.class} ${d.confidence.toFixed(2)}`;
    const tw = ctx.measureText(label).width + 8 * px;
    const th = 17 * px;
    const ty = y1 - th >= 0 ? y1 - th : y1;
    ctx.fillStyle = color;
    ctx.fillRect(x1 - ctx.lineWidth / 2, ty, tw, th);
    ctx.fillStyle = "#0b0c0d";
    ctx.fillText(label, x1 + 4 * px, ty + 3 * px);
  }
}

/* ---------- Camera ---------- */

function cameraErrorMessage(e) {
  switch (e?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission was denied. Allow camera access in your browser's site settings, then press Start camera again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera was found. Connect a camera or pick another device.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is in use by another application, or the system blocked it. Close other apps using the camera and try again.";
    default:
      return "The camera could not be started.";
  }
}

async function startCamera(deviceId) {
  hideAlert();
  if (!navigator.mediaDevices?.getUserMedia) {
    showAlert(window.isSecureContext
      ? "This browser does not support camera access. Try a current version of Chrome, Edge or Firefox."
      : "Camera access needs a secure page. Open ObjectLens at http://127.0.0.1 or http://localhost.");
    return;
  }
  stopCamera(false);
  $("cam-start").disabled = true;
  $("stage-state").textContent = "Requesting camera…";
  try {
    const video = deviceId ? { deviceId: { exact: deviceId } } : { width: { ideal: 1280 }, height: { ideal: 720 } };
    S.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
  } catch (e) {
    S.stream = null;
    $("cam-start").disabled = false;
    updateModeUi();
    showAlert(cameraErrorMessage(e), { action: "Try again", onAction: () => startCamera() });
    return;
  }
  const track = S.stream.getVideoTracks()[0];
  track.addEventListener("ended", () => {
    if (!S.stream) return;
    stopCamera();
    showAlert("The camera was disconnected or turned off.", { action: "Restart camera", onAction: () => startCamera() });
  });
  const v = $("video");
  v.srcObject = S.stream;
  try { await v.play(); } catch { /* autoplay with muted video normally succeeds */ }
  if (!v.videoWidth) await new Promise((r) => v.addEventListener("loadedmetadata", r, { once: true }));
  await listCameras(track.getSettings().deviceId);
  $("empty-camera").hidden = true;
  updateModeUi();
  fitMedia();
  announce("Camera started.");
  if (!isHosted()) startLive(); // local models start straight away; hosted needs a second, explicit press
}

async function listCameras(activeId) {
  const sel = $("camera-select");
  try {
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    sel.replaceChildren(...cams.map((d, i) => el("option", { value: d.deviceId, selected: d.deviceId === activeId, text: d.label || `Camera ${i + 1}` })));
    sel.disabled = cams.length < 2;
  } catch { sel.disabled = true; }
}

function stopCamera(updateUi = true) {
  stopLive();
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop()); // releases the device
  S.stream = null;
  $("video").srcObject = null;
  if (S.mode === "camera") invalidate();
  if (updateUi) {
    $("empty-camera").hidden = S.mode !== "camera";
    fitMedia();
    updateModeUi();
  }
}

function captureFrame() {
  const v = $("video");
  const scale = Math.min(1, LOCAL_FRAME_MAX / v.videoWidth);
  const c = document.createElement("canvas");
  c.width = Math.round(v.videoWidth * scale);
  c.height = Math.round(v.videoHeight * scale);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve({ blob: b, w: c.width, h: c.height }) : reject(new Error("capture failed"))), "image/jpeg", 0.85));
}

function boxOverlap(a, b) {
  const width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const intersection = width * height;
  const area = (box) => (box[2] - box[0]) * (box[3] - box[1]);
  return intersection > 0 ? intersection / (area(a) + area(b) - intersection) : 0;
}

function steadyFrame(data) {
  const previous = S.previousFrame;
  S.previousFrame = data;
  const compatible = previous && previous.model === data.model && previous.width === data.width
    && previous.height === data.height && previous.summary.conf_threshold === data.summary.conf_threshold
    && JSON.stringify(previous.summary.class_filter) === JSON.stringify(data.summary.class_filter);
  const unmatched = compatible ? [...previous.detections] : [];
  const detections = [...data.detections].sort((a, b) => b.confidence - a.confidence).filter((current) => {
    let match = -1;
    let best = 0.3;
    unmatched.forEach((candidate, index) => {
      if (candidate.class !== current.class) return;
      const overlap = boxOverlap(current.box, candidate.box);
      if (overlap >= best) { match = index; best = overlap; }
    });
    if (match === -1) return false;
    unmatched.splice(match, 1);
    return true;
  });
  const counts = new Map();
  for (const d of detections) counts.set(d.class, (counts.get(d.class) || 0) + 1);
  const confidences = detections.map((d) => d.confidence);
  const average = confidences.length ? confidences.reduce((a, b) => a + b, 0) / confidences.length : null;
  const perClass = Object.fromEntries([...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])));
  return { ...data, detections, summary: { ...data.summary, total: detections.length,
    unique_classes: counts.size, per_class: perClass, confidences, average_confidence: average } };
}

async function detectFrame(live) {
  if (!S.stream) return false;
  const gen = S.gen;
  const loopId = S.loopId;
  const model = S.model;
  let frame;
  try { frame = await captureFrame(); } catch { S.previousFrame = null; return true; }
  if (gen !== S.gen || !S.stream || (live && loopId !== S.loopId)) return true;
  const fd = new FormData();
  fd.append("image", frame.blob, "frame.jpg");
  fd.append("model", model);
  fd.append("conf", S.conf);
  const cls = classesParam();
  if (cls !== null) fd.append("classes", cls);
  if (live) fd.append("session", S.session);
  const ctrl = new AbortController();
  S.inflight = ctrl;
  if (isHosted(model)) S.lastHostedAt = performance.now();
  const t0 = performance.now();
  try {
    const data = await (await api(live ? "/api/frame" : "/api/detect", { method: "POST", body: fd, signal: ctrl.signal })).json();
    if (gen !== S.gen || !S.stream || (live && loopId !== S.loopId)) return true;
    const displayed = live && !isHosted(model) ? steadyFrame(data) : data;
    S.result = { data: displayed, gen, rtt: performance.now() - t0, live, source: { blob: frame.blob, name: "camera-frame", w: frame.w, h: frame.h } };
    renderResult();
    drawOverlay();
    return true;
  } catch (e) {
    if (e.name === "AbortError" || gen !== S.gen) return true;
    stopLive();
    if (e.status === 429) {
      showAlert("Roboflow's rate limit was reached, so live detection is paused. Wait a few seconds, then start it again.", {
        action: "Resume", onAction: () => startLive(),
      });
    } else {
      showApiError(e, () => (live ? startLive() : detectFrame(false)));
    }
    return false;
  } finally {
    if (S.inflight === ctrl) S.inflight = null;
  }
}

function startLive() {
  if (!S.stream || S.live) return;
  hideAlert();
  S.live = true;
  S.previousFrame = null;
  S.session = newSession();
  const id = ++S.loopId;
  updateModeUi();
  (async () => {
    while (S.live && id === S.loopId) {
      const started = performance.now();
      const ok = await detectFrame(true); // awaits the response: one request in flight, no queue
      if (!ok) break;
      const gap = isHosted() ? HOSTED_INTERVAL_MS : 0;
      const wait = started + gap - performance.now();
      await (wait > 0 ? sleep(wait) : new Promise(requestAnimationFrame));
    }
  })();
}

function stopLive() {
  if (!S.live) return;
  S.live = false;
  S.loopId++;
  if (S.inflight) S.inflight.abort(); // stop hosted requests immediately
  S.inflight = null;
  updateModeUi();
}

async function snapshot() {
  if (isHosted() && performance.now() - S.lastHostedAt < HOSTED_INTERVAL_MS) return;
  $("snapshot").disabled = true;
  hideAlert();
  setBusy("Detecting one frame…");
  await detectFrame(false);
  setBusy(null);
  updateModeUi();
}

/* ---------- Image analysis ---------- */

function validateFile(f) {
  if (!IMAGE_TYPES.includes(f.type) && !IMAGE_EXT.test(f.name)) return "Unsupported file type. Use JPEG, PNG, WebP or BMP.";
  if (f.size > S.config.max_upload_mb * 1024 * 1024) return `This file is ${(f.size / 1048576).toFixed(1)} MB. The limit is ${S.config.max_upload_mb} MB.`;
  if (f.size === 0) return "This file is empty.";
  return null;
}

function setFile(f) {
  hideAlert();
  const problem = validateFile(f);
  if (problem) { showAlert(problem); return; }
  invalidate();
  if (S.fileUrl) URL.revokeObjectURL(S.fileUrl);
  S.file = f;
  S.fileUrl = URL.createObjectURL(f); // stays in the browser; uploaded only when you press Detect
  const img = $("photo");
  img.onload = () => { $("empty-image").hidden = true; img.hidden = false; fitMedia(); updateModeUi(); };
  img.onerror = () => { clearImage(); showAlert("This image could not be opened. The file may be corrupted."); };
  img.src = S.fileUrl;
  $("file-name").textContent = f.name;
  updateModeUi();
}

function clearImage() {
  invalidate();
  if (S.fileUrl) URL.revokeObjectURL(S.fileUrl);
  S.file = null; S.fileUrl = null;
  $("photo").removeAttribute("src");
  $("photo").hidden = true;
  $("file-name").textContent = "No image selected";
  $("empty-image").hidden = S.mode !== "image";
  fitMedia();
  updateModeUi();
}

async function detectImage() {
  if (!S.file) return;
  clearTimeout(rerunTimer);
  if (S.inflight) S.inflight.abort();
  const gen = ++S.gen;
  const file = S.file, model = S.model;
  hideAlert();
  setBusy(isHosted(model) ? "Sending image to Roboflow…" : `Running ${modelInfo(model).name}…`);
  $("img-detect").disabled = true;
  const fd = new FormData();
  fd.append("image", file, file.name);
  fd.append("model", model);
  fd.append("conf", S.conf);
  const cls = classesParam();
  if (cls !== null) fd.append("classes", cls);
  const ctrl = new AbortController();
  S.inflight = ctrl;
  const t0 = performance.now();
  try {
    const data = await (await api("/api/detect", { method: "POST", body: fd, signal: ctrl.signal })).json();
    if (gen !== S.gen) return;
    S.result = { data, gen, rtt: performance.now() - t0, live: false, source: { blob: file, name: file.name } };
    renderResult();
    fitMedia(); // re-fit to the server-decoded size, then draws the boxes
    announce(`${data.summary.total} object${data.summary.total === 1 ? "" : "s"} detected.`);
  } catch (e) {
    if (gen !== S.gen) return;
    showApiError(e, detectImage);
  } finally {
    if (S.inflight === ctrl) S.inflight = null;
    if (gen === S.gen) setBusy(null);
    updateModeUi();
  }
}

/* ---------- Download ---------- */

function updateDownload() {
  const ok = !!S.result && !S.stale && S.result.gen === S.gen;
  $("download").disabled = !ok;
  $("download-note").textContent = !S.result ? "Run a detection first."
    : S.stale ? "Settings changed. Run detection again to download."
    : S.result.live ? "Saves the latest processed camera frame with its boxes."
    : "Full-resolution image with the boxes shown above.";
}

async function download() {
  const r = S.result;
  if (!r || S.stale) return;
  const fmt = $("dl-format").value;
  const fd = new FormData();
  fd.append("image", r.source.blob, r.source.name);
  fd.append("filename", r.source.name);
  fd.append("model", r.data.model);
  fd.append("detections", JSON.stringify(r.data.detections)); // exactly the result on screen, no new inference
  $("download").disabled = true;
  try {
    const res = await api(`/api/annotate?format=${fmt}`, { method: "POST", body: fd });
    const name = /filename="?([^";]+)"?/.exec(res.headers.get("Content-Disposition") || "")?.[1] || `objectlens.${fmt}`;
    const url = URL.createObjectURL(await res.blob());
    const a = el("a", { href: url, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    announce(`Downloaded ${name}.`);
  } catch (e) {
    showAlert(`Download failed: ${e.message}`);
  } finally {
    updateDownload();
  }
}

/* ---------- Mode and UI state ---------- */

function setMode(mode) {
  if (mode === S.mode) return;
  if (S.mode === "camera") stopCamera(false); // leaving the camera workspace releases the device
  S.mode = mode;
  invalidate();
  hideAlert();
  $("mode-camera").setAttribute("aria-pressed", mode === "camera");
  $("mode-image").setAttribute("aria-pressed", mode === "image");
  $("stage-title").textContent = mode === "camera" ? "Live camera" : "Image analysis";
  $("camera-controls").hidden = mode !== "camera";
  $("image-controls").hidden = mode !== "image";
  $("empty-camera").hidden = mode !== "camera";
  $("empty-image").hidden = mode !== "image" || !!S.file;
  $("video").hidden = mode !== "camera";
  $("photo").hidden = mode !== "image" || !S.file;
  fitMedia();
  updateModeUi();
}

function updateModeUi() {
  const hosted = isHosted();
  const cam = !!S.stream;
  $("cam-start").disabled = cam;
  $("cam-stop").disabled = !cam;
  $("snapshot").disabled = !cam || S.live || !!S.inflight;
  const lt = $("live-toggle");
  lt.disabled = !cam;
  lt.classList.toggle("active", S.live);
  lt.querySelector("use").setAttribute("href", S.live ? "#i-pause" : "#i-scan");
  lt.querySelector("span").textContent = S.live ? "Pause detection" : hosted ? "Start hosted detection" : "Start live detection";
  $("hosted-flag").hidden = !(S.mode === "camera" && S.live && hosted);
  $("img-detect").disabled = !S.file || (!!S.inflight && S.mode === "image");
  $("img-detect").lastChild.textContent = hosted ? "Send to Roboflow" : "Detect objects";
  $("img-clear").disabled = !S.file;

  const pill = $("stage-state");
  pill.className = "pill";
  if (S.mode === "camera") {
    if (!cam) pill.textContent = "Camera off";
    else if (S.live) { pill.textContent = hosted ? "Live · hosted" : "Live"; pill.classList.add(hosted ? "hosted" : "live"); }
    else pill.textContent = "Camera on · paused";
  } else {
    pill.textContent = S.file ? (S.result ? "Analysed" : "Ready") : "No image";
  }
  $("privacy").textContent = hosted
    ? "Hosted model: images and camera frames you send are uploaded to Roboflow's servers (external service). Your API key stays on the ObjectLens server."
    : DEMO ? "Browser demo: images and camera frames are processed inside this browser tab and are never uploaded."
    : "Local model: images and frames are processed on this computer by the ObjectLens server and are not stored.";
  updateDownload();
}

/* ---------- Model information dialog ---------- */

async function openInfo() {
  const body = $("info-body");
  const render = () => body.replaceChildren(...S.models.map((m) => {
    const names = S.classes[m.id];
    const count = names === undefined ? "Loading…" : names === null ? "Not listed by the hosted API" : `${names.length.toLocaleString()} classes` + (names.length <= 12 ? `: ${names.join(", ")}` : "");
    const row = (k, v) => [el("dt", { text: k }), el("dd", { text: v })];
    return el("section", { class: "info-model" },
      el("h3", {}, m.name, el("span", { class: `badge ${m.execution}`, text: m.execution === "hosted" ? "Hosted" : "Local" })),
      el("dl", {}, ...row("Task", m.task), ...row("Runs", m.execution === "hosted" ? "Roboflow serverless API (needs internet and an API key)" : "On this computer"),
        ...row("Classes", count), ...row("Trade-off", m.tradeoff), ...row("Limitations", m.limitations), ...row("Attribution", m.attribution),
        ...(m.available ? [] : row("Status", m.unavailable_reason))),
    );
  }));
  render();
  $("info-dialog").showModal();
  await Promise.all(S.models.filter((m) => m.available && S.classes[m.id] === undefined).map((m) => loadClasses(m.id)));
  render();
}

/* ---------- Wiring ---------- */

function wire() {
  $("mode-camera").onclick = () => setMode("camera");
  $("mode-image").onclick = () => setMode("image");
  $("btn-info").onclick = openInfo;
  $("info-close").onclick = () => $("info-dialog").close();
  $("alert-close").onclick = hideAlert;

  $("conf").addEventListener("input", (e) => setConf(e.target.value)); // label only while dragging
  $("conf").addEventListener("change", settingsChanged);              // request once on release
  $("conf-reset").onclick = () => { setConf(S.config.conf_default); settingsChanged(); };

  document.querySelectorAll('input[name="classmode"]').forEach((r) => r.addEventListener("change", () => {
    S.classMode = r.value;
    renderClasses();
    settingsChanged();
  }));
  let searchTimer;
  $("class-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { S.classSearch = e.target.value; renderClasses(); }, 120);
  });
  $("class-add-matching").onclick = () => {
    const names = S.classes[S.model] || [];
    const q = S.classSearch.trim().toLowerCase();
    (q ? names.filter((n) => n.toLowerCase().includes(q)) : names).slice(0, CLASS_LIST_LIMIT).forEach((n) => S.selected.add(n));
    renderClasses();
    settingsChanged();
  };
  $("class-clear").onclick = () => { S.selected.clear(); renderClasses(); settingsChanged(); };

  $("cam-start").onclick = () => startCamera();
  $("cam-stop").onclick = () => { stopCamera(); announce("Camera stopped."); };
  $("camera-select").onchange = (e) => startCamera(e.target.value);
  $("live-toggle").onclick = () => (S.live ? stopLive() : startLive());
  $("snapshot").onclick = snapshot;

  const pick = () => $("file").click();
  $("btn-choose").onclick = pick;
  $("img-replace").onclick = pick;
  $("file").onchange = (e) => { if (e.target.files[0]) setFile(e.target.files[0]); e.target.value = ""; };
  $("img-detect").onclick = detectImage;
  $("img-clear").onclick = clearImage;
  const stage = $("stage");
  stage.addEventListener("dragover", (e) => { if (S.mode !== "image") return; e.preventDefault(); stage.classList.add("dragging"); });
  stage.addEventListener("dragleave", () => stage.classList.remove("dragging"));
  stage.addEventListener("drop", (e) => {
    if (S.mode !== "image") return;
    e.preventDefault();
    stage.classList.remove("dragging");
    const f = e.dataTransfer.files[0];
    if (f) setFile(f);
  });

  $("download").onclick = download;
  $("reset-all").onclick = () => {
    if (S.model !== "coco" && modelInfo("coco")) {
      document.querySelector('input[name="model"][value="coco"]').checked = true;
      selectModel("coco");
    }
    setConf(S.config.conf_default);
    resetClassFilter();
    if (S.mode === "image") clearImage();
    hideAlert();
  };

  new ResizeObserver(fitMedia).observe(stage);
  window.addEventListener("pagehide", () => stopCamera(false));
}

async function init() {
  wire();
  updateModeUi();
  try {
    const [cfg, models] = await Promise.all([
      api("/api/config").then((r) => r.json()),
      api("/api/models").then((r) => r.json()),
    ]);
    S.config = cfg;
    S.models = models.models;
  } catch (e) {
    showApiError(e, () => location.reload());
    return;
  }
  document.querySelectorAll(".max-mb").forEach((n) => { n.textContent = S.config.max_upload_mb; });
  $("conf").min = S.config.conf_min;
  $("conf").max = S.config.conf_max;
  $("conf").step = 0.01;
  setConf(S.config.conf_default);
  S.model = S.config.default_model;
  renderModels();
  updateModeUi();
  loadClasses(S.model);
  setInterval(healthCheck, 15000);
}

init();
})();
