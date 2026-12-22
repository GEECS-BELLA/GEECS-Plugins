"use strict";

const palette = document.querySelector("#wall-map");
const paletteKey = "geecs.cameraWall.colormap";
// every viewer's palettes, in their order and labels (frame-viewer.js); the saved choice, else the default
let saved = null;
try { saved = localStorage.getItem(paletteKey); } catch (_) { /* Storage may be disabled for a kiosk. */ }
GeecsFrameViewer.paletteOptions(palette, saved);

palette.addEventListener("change", () => {
  try { localStorage.setItem(paletteKey, palette.value); } catch (_) { /* Kiosk storage. */ }
});


let hare;
async function watchTarget(tile) {
  const svg = tile.querySelector(".aim");
  if (!svg || !tile.dataset.device) return;
  const path = svg.querySelector("path");
  const values = {};
  function draw() {
    const {width, height, crosshair1_x: x, crosshair1_y: y} = values;
    path.removeAttribute("d");
    if (![1, true].includes(values.crosshair1_use) || !(width > 0 && height > 0) ||
        !Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x >= width || y >= height) return;
    const geometry = tile.wallGeometry;
    if (!geometry || geometry.width !== width || geometry.height !== height) return;
    const rgb = ["r", "g", "b"].map(k => values["crosshair1_" + k]);
    const sx = values.crosshair1_sx, sy = values.crosshair1_sy;
    if (![...rgb, sx, sy].every(Number.isFinite)) return;
    const halfX = Math.max(sx / 2, 8 * width / svg.clientWidth);
    const halfY = Math.max(sy / 2, 8 * height / svg.clientHeight);
    if (![halfX, halfY].every(Number.isFinite)) return;
    // Partial edge bins occupy a whole display pixel. Map the target through
    // that final bin (the first bin on a reversed display axis).
    const project = (p, length, reversed) => {
      const step = geometry.step, bins = Math.ceil(length / step);
      const pos = reversed ? length - p : p;
      const i = Math.min(bins - 1, Math.floor(pos / step));
      const coord = i + (pos - i * step) / Math.min(step, length - i * step);
      return (reversed ? bins - coord : coord) * length / bins;
    };
    const cx = project(x + 0.5, width, geometry.flipX);
    const cy = project(y + 0.5, height, geometry.flipY);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    path.setAttribute("stroke", GeecsCameraRules.crosshairColour(...rgb));
    path.setAttribute("d", `M${cx-halfX} ${cy}h${2*halfX} M${cx} ${cy-halfY}v${2*halfY}`);
  }
  const observer = new ResizeObserver(draw);
  observer.observe(svg);

  tile.addEventListener("geometry", draw);
  const wanted = new Set(["width", "height", ...["use","x","y","sx","sy","r","g","b"].map(k => "crosshair1_" + k)]);
  wanted.add("transform");
  async function subscribe() {
    try {
      const url = document.body.dataset.root + "/api/devices/" + encodeURIComponent(tile.dataset.device);
      const response = await fetch(url, { signal: AbortSignal.timeout(5000) });
      if (!response.ok) throw new Error("Device unavailable");
      const {roles} = await response.json();
      const entries = roles.filter(e => e.pv && wanted.has(e.role));
      if (!entries.length) throw new Error("Camera roles unavailable");
      hare ||= GeecsHare.fromPage();
      for (const {role, pv, choices} of entries) {
        hare.watch([pv], (_, frame, meta) => {
          const live = frame?.connected && !["INVALID","MAJOR"].includes(frame.severity);
          values[role] = live ? frame.value : null;
          if (role === "transform") {
            const name = live && GeecsCameraRules.transformName(frame, {enumChoices: meta.enumChoices || choices});
            if (tile.dataset.transform !== (name || "")) {
              tile.dataset.transform = name || "";
              tile.dispatchEvent(new Event("orientation"));
            }
          }
          draw();
        });
      }
    } catch (_) { setTimeout(subscribe, 10000); }
  }
  subscribe();
}

function cameraView(tile) {
  const canvas = tile.querySelector("canvas"), context = canvas.getContext("2d");
  const white = tile.querySelector("input"), output = tile.querySelector("output");
  const footer = tile.querySelector("footer"), label = tile.querySelector(".form");
  let raw, lut, problem, form, visible = false, active = false, pageOpen = true;
  function paint() {
    if (!raw) return;
    const name = tile.dataset.transform;
    const oriented = GeecsCameraRules.transformFrame(name, raw.data, raw.width, raw.height);
    const frame = oriented || raw;
    const swaps = ["Rot90", "Rot270", "Rot90Mirror", "Rot270Mirror"].includes(name);
    tile.wallGeometry = oriented && {
      width: swaps ? raw.sh : raw.sw, height: swaps ? raw.sw : raw.sh, step: raw.step,
      flipX: ["Rot90", "Rot180", "Mirror", "Rot270Mirror"].includes(name),
      flipY: ["Rot180", "Rot270", "Rot180Mirror", "Rot270Mirror"].includes(name)
    };
    canvas.width = frame.width;
    canvas.height = frame.height;
    lut ||= GeecsCameraRules.lut(palette.value, "linear", 0, Number(white.value), raw.full);
    const image = context.createImageData(frame.width, frame.height);
    GeecsCameraRules.paint(frame.data, raw.full, lut, image.data);
    context.putImageData(image, 0, 0);
    canvas.hidden = false;
    tile.dispatchEvent(new Event("geometry"));
  }
  function status() {
    if (!raw || problem) { footer.textContent = problem || "Connecting"; return; }
    const age = GeecsCameraRules.relayFrameAge(raw, performance.now());
    footer.textContent = (age < GeecsCameraRules.CLOCK_AHEAD_S ? "Check source clock" : age > GeecsCameraRules.HELD_S ? "Held frame" : "Frame") + // the pop-out's thresholds too
      " " + raw.number + " · " + age.toFixed(1) + " s" + (tile.wallGeometry ? "" : " · orientation unknown");
  }
  function levels() { lut = null; output.value = white.value + " counts"; paint(); }
  white.addEventListener("input", levels);
  palette.addEventListener("change", levels);
  tile.addEventListener("orientation", paint);
  setInterval(status, 1000);
  const stream = GeecsFrameRelayClient(tile.dataset.frameUrl, tile.dataset.device, tile.dataset.bin, frame => {
    if (Number(white.max) !== frame.full || white.disabled) {
      white.max = String(frame.full);
      white.value = String(frame.full);
      white.disabled = false;
      lut = null;
    }
    raw = frame;
    output.value = white.value + " counts";
    label.textContent = form === "full" ? "Full · 16-bit" : "Overview · bin " + raw.step;
    paint();
  }, reason => { problem = reason; status(); }, "Alignment panel");
  function update() {
    stream(pageOpen && active && visible && !document.hidden ? form : null);
  }
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); }).observe(tile);
  document.addEventListener("visibilitychange", update);
  window.addEventListener("pagehide", () => { pageOpen = false; update(); });
  window.addEventListener("pageshow", () => { pageOpen = true; update(); });
  watchTarget(tile);
  return selected => {
    active = !selected || selected === tile.dataset.key;
    const full = selected === tile.dataset.key;
    const next = full ? "full" : "overview";
    if (form !== next) {
      raw = null; problem = ""; tile.wallGeometry = null;
      tile.dispatchEvent(new Event("geometry"));
      canvas.hidden = true;
      label.textContent = full ? "Full · 16-bit" : "Overview";
      status();
    }
    form = next;
    tile.hidden = !active;
    tile.querySelector(".details").hidden = !full;
    update();
  };
}

const main = document.querySelector(".camera-wall");
const views = Array.from(main.querySelectorAll(".camera-tile"), cameraView);
const back = document.querySelector("#wall-back");
function navigate() {
  const selected = new URL(location.href).searchParams.get("inspect");
  main.classList.toggle("inspection", !!selected);
  back.hidden = !selected;
  views.forEach(view => view(selected));
}
for (const link of [back, ...main.querySelectorAll(".inspect")]) {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button) return;
    event.preventDefault();
    if (location.href !== link.href) history.pushState(null, "", link.href);
    navigate();
  });
}
window.addEventListener("popstate", navigate);
navigate();
