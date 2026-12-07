// Before/after swipe, zoom, and the preview's run estimate. Uses event
// delegation, so it keeps working after htmx swaps content in.

document.addEventListener("input", (e) => {
  if (e.target.matches(".compare .slider")) {
    e.target.closest(".compare").style.setProperty("--pos", e.target.value + "%");
  }
  if (e.target.matches("[data-estimate-range]")) updateEstimate();
});

document.addEventListener("click", (e) => {
  const zoom = e.target.closest("[data-zoom]");
  if (!zoom) return;
  const viewport = document.getElementById(zoom.dataset.zoom);
  const on = viewport.classList.toggle("zoomed");
  zoom.textContent = on ? "Fit to screen" : "Actual size";
  zoom.setAttribute("aria-pressed", on);
});

function parseRange(text) {
  text = (text || "").trim();
  if (!text) return [-Infinity, Infinity];
  const [low, high] = text.split("-");
  const a = parseFloat(low), b = high === undefined ? a : parseFloat(high);
  return isNaN(a) || isNaN(b) ? null : [a, b];
}

function fmtBytes(n) {
  const units = ["B", "KB", "MB", "GB"];
  for (const unit of units) {
    if (n < 1024) return unit === "B" || unit === "KB" ? `${n.toFixed(0)} ${unit}` : `${n.toFixed(1)} ${unit}`;
    n /= 1024;
  }
  return `${n.toFixed(1)} TB`;
}

function fmtDuration(s) {
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  let m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  m %= 60;
  return m ? `${h} h ${m} min` : `${h} h`;
}

function updateEstimate() {
  const el = document.querySelector("[data-estimate]");
  const input = document.querySelector("[data-estimate-range]");
  if (!el || !input) return;
  const range = parseRange(input.value);
  const out = document.getElementById("range-estimate");
  if (!range) { out.textContent = "Enter a chapter number or a range like 1-10."; return; }
  const chapters = JSON.parse(el.dataset.chapters);
  const ratio = parseFloat(el.dataset.ratio), spp = parseFloat(el.dataset.spp);
  let n = 0, pages = 0, bytes = 0;
  for (const [number, p, b] of chapters) {
    if (number >= range[0] && number <= range[1]) { n++; pages += p; bytes += b; }
  }
  if (!n) { out.textContent = "No downloaded chapters in that range."; return; }
  const what = `${n} chapter${n === 1 ? "" : "s"}, ${pages} pages`;
  out.textContent = isNaN(ratio)
    ? `${what}. Estimates appear once a sample page is done.`
    : `${what}: about ${fmtBytes(bytes * ratio)} and ${fmtDuration(pages * spp)} (before skipping chapters already done).`;
}

document.addEventListener("DOMContentLoaded", updateEstimate);
document.addEventListener("htmx:afterSettle", updateEstimate);
