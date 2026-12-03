const $ = id => document.getElementById(id);
const drop = $("drop"), fileInput = $("file");

fetch(API_BASE + "/api/health").then(r => r.json()).then(h => {
  $("status").textContent = h.model_loaded ? "model ready" : "model not loaded";
  $("status").className = "pill " + (h.model_loaded ? "ok" : "bad");
}).catch(() => { $("status").textContent = "offline"; $("status").className = "pill bad"; });

drop.onclick = () => fileInput.click();
drop.onkeydown = e => { if (e.key === "Enter" || e.key === " ") fileInput.click(); };
fileInput.onchange = () => fileInput.files[0] && upload(fileInput.files[0]);
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]));
$("reset").onclick = () => { $("result").hidden = true; drop.hidden = false; fileInput.value = ""; };

async function upload(file) {
  $("error").hidden = true; drop.hidden = true; $("result").hidden = true; $("loading").hidden = false;
  const fd = new FormData(); fd.append("file", file);
  try {
    const r = await fetch(API_BASE + "/api/colorize", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Request failed");
    show(data);
  } catch (e) {
    $("error").textContent = e.message; $("error").hidden = false; drop.hidden = false;
  } finally { $("loading").hidden = true; }
}

function show(d) {
  $("before").src = d.original; $("after").src = d.colorized;
  $("download").href = d.colorized;
  $("meta").textContent = `${d.width}×${d.height}px · ${d.latency_ms} ms`;
  $("result").hidden = false;
  fitBefore(); setPos(50);
}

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
