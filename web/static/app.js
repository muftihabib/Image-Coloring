// ColorLens — runs the Zhang et al. colorization network fully in the browser.
const $ = id => document.getElementById(id);
const drop = $("drop"), fileInput = $("file");
const MODEL_URL = "static/model/colorizer.onnx";
const MAX_SIDE = 1600, NET = 224;

/* ---------- model loading ---------- */
let sessionPromise = null;
function setStatus(text, cls) { $("status").textContent = text; $("status").className = "pill " + (cls || ""); }

async function fetchWithProgress(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("Model file not found (" + r.status + ")");
  const total = +r.headers.get("content-length") || 0;
  const reader = r.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) onProgress(got / total);
  }
  const buf = new Uint8Array(got); let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

function loadModel() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      setStatus("loading model 0%");
      const bytes = await fetchWithProgress(MODEL_URL, p => setStatus(`loading model ${Math.round(p * 100)}%`));
      setStatus("starting model…");
      const providers = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
      let s;
      try { s = await ort.InferenceSession.create(bytes, { executionProviders: providers }); }
      catch (e) { s = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }); }
      setStatus("model ready", "ok");
      return s;
    })().catch(e => { sessionPromise = null; setStatus("model failed to load", "bad"); throw e; });
  }
  return sessionPromise;
}
loadModel().catch(() => {});

/* ---------- colour maths (sRGB D65 <-> CIE Lab, same as OpenCV) ---------- */
const WX = 0.950456, WZ = 1.088754;
const lin = c => c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
const gam = c => c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
const labF = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
const labFinv = t => { const t3 = t * t * t; return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787; };

function rgbToL(rgba, n) {
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = lin(rgba[4 * i] / 255), g = lin(rgba[4 * i + 1] / 255), b = lin(rgba[4 * i + 2] / 255);
    const y = 0.212671 * r + 0.71516 * g + 0.072169 * b;
    L[i] = 116 * labF(y) - 16;
  }
  return L;
}

function labToRgb(L, ab, n, out) {
  for (let i = 0; i < n; i++) {
    const fy = (L[i] + 16) / 116, fx = fy + ab[2 * i] / 500, fz = fy - ab[2 * i + 1] / 200;
    const X = labFinv(fx) * WX, Y = labFinv(fy), Z = labFinv(fz) * WZ;
    const r = 3.240479 * X - 1.53715 * Y - 0.498535 * Z;
    const g = -0.969256 * X + 1.875991 * Y + 0.041556 * Z;
    const b = 0.055648 * X - 0.204043 * Y + 1.057311 * Z;
    out[4 * i] = Math.max(0, Math.min(1, gam(r))) * 255;
    out[4 * i + 1] = Math.max(0, Math.min(1, gam(g))) * 255;
    out[4 * i + 2] = Math.max(0, Math.min(1, gam(b))) * 255;
    out[4 * i + 3] = 255;
  }
}

// Bilinear resize with half-pixel centres (matches cv2.resize INTER_LINEAR).
function resize(src, sw, sh, dw, dh, ch) {
  const dst = new Float32Array(dw * dh * ch);
  const xs = sw / dw, ys = sh / dh;
  for (let y = 0; y < dh; y++) {
    const fy = Math.max(0, (y + 0.5) * ys - 0.5), y0 = Math.min(sh - 1, Math.floor(fy)), y1 = Math.min(sh - 1, y0 + 1), wy = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = Math.max(0, (x + 0.5) * xs - 0.5), x0 = Math.min(sw - 1, Math.floor(fx)), x1 = Math.min(sw - 1, x0 + 1), wx = fx - x0;
      for (let c = 0; c < ch; c++) {
        const a = src[(y0 * sw + x0) * ch + c], b = src[(y0 * sw + x1) * ch + c];
        const d = src[(y1 * sw + x0) * ch + c], e = src[(y1 * sw + x1) * ch + c];
        dst[(y * dw + x) * ch + c] = (a * (1 - wx) + b * wx) * (1 - wy) + (d * (1 - wx) + e * wx) * wy;
      }
    }
  }
  return dst;
}

/* ---------- colourise ---------- */
async function colorize(bitmap) {
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const w = Math.round(bitmap.width * scale), h = Math.round(bitmap.height * scale);
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, w, h);
  const src = ctx.getImageData(0, 0, w, h);
  const n = w * h;

  const L = rgbToL(src.data, n);
  const input = resize(L, w, h, NET, NET, 1);
  for (let i = 0; i < input.length; i++) input[i] -= 50;

  const session = await loadModel();
  const res = await session.run({ data_l: new ort.Tensor("float32", input, [1, 1, NET, NET]) });
  const abSmall = res.ab.data; // [1,2,56,56] planar
  // planar -> interleaved
  const hw = 56 * 56, inter = new Float32Array(hw * 2);
  for (let i = 0; i < hw; i++) { inter[2 * i] = abSmall[i]; inter[2 * i + 1] = abSmall[hw + i]; }
  const ab = resize(inter, 56, 56, w, h, 2);

  const out = ctx.createImageData(w, h);
  labToRgb(L, ab, n, out.data);
  const oc = document.createElement("canvas"); oc.width = w; oc.height = h;
  oc.getContext("2d").putImageData(out, 0, 0);
  ctx.putImageData(src, 0, 0);
  return { w, h, original: cv.toDataURL("image/jpeg", 0.92), colorized: oc.toDataURL("image/jpeg", 0.92) };
}

/* ---------- UI ---------- */
drop.onclick = () => fileInput.click();
drop.onkeydown = e => { if (e.key === "Enter" || e.key === " ") fileInput.click(); };
fileInput.onchange = () => fileInput.files[0] && handle(fileInput.files[0]);
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => e.dataTransfer.files[0] && handle(e.dataTransfer.files[0]));
$("reset").onclick = () => { $("result").hidden = true; drop.hidden = false; fileInput.value = ""; };

async function handle(file) {
  $("error").hidden = true;
  if (!file.type.startsWith("image/")) return fail("Please choose an image file.");
  if (file.size > 25 * 1024 * 1024) return fail("File larger than 25 MB.");
  drop.hidden = true; $("result").hidden = true; $("loading").hidden = false;
  $("loadingText").textContent = "Colorizing… (first run also loads the model)";
  try {
    const bitmap = await createImageBitmap(file);
    const t0 = performance.now();
    const d = await colorize(bitmap);
    show(d, Math.round(performance.now() - t0));
  } catch (e) { console.error(e); fail("Could not colorize this image: " + e.message); }
  finally { $("loading").hidden = true; }
}
function fail(msg) { $("error").textContent = msg; $("error").hidden = false; drop.hidden = false; }

function show(d, ms) {
  $("before").src = d.original; $("after").src = d.colorized;
  $("download").href = d.colorized;
  $("meta").textContent = `${d.w}×${d.h}px · ${(ms / 1000).toFixed(1)} s`;
  $("result").hidden = false;
  $("after").onload = () => { fitBefore(); setPos(50); };
  fitBefore(); setPos(50);
}

/* ---------- before/after slider ---------- */
const cmp = $("compare");
function fitBefore() { $("before").style.width = cmp.clientWidth + "px"; }
function setPos(p) {
  p = Math.max(0, Math.min(100, p));
  $("beforeWrap").style.width = p + "%"; $("handle").style.left = p + "%";
}
function move(e) { const r = cmp.getBoundingClientRect(); setPos((e.clientX - r.left) / r.width * 100); }
cmp.addEventListener("pointerdown", e => { cmp.setPointerCapture(e.pointerId); move(e); cmp.onpointermove = move; });
cmp.addEventListener("pointerup", () => cmp.onpointermove = null);
window.addEventListener("resize", fitBefore);
