"use strict";

function inspectCamera(tile) {
  const canvas = tile.querySelector("canvas"), chip = tile.querySelector(".chip");
  const footer = tile.querySelector("footer"), context = canvas.getContext("2d");
  const white = tile.querySelector("input"), level = tile.querySelector("output");
  let raw = null;
  let token = "", meta = null, problem = "", lut = null, full = 0;

  function paint() {
    if (!raw) return;
    const oriented = GeecsCameraRules.transformFrame(tile.dataset.transform, raw.data, raw.width, raw.height);
    const frame = oriented || raw;
    canvas.width = frame.width;
    canvas.height = frame.height;
    tile.dataset.oriented = String(!!oriented);
    if (!lut) lut = GeecsCameraRules.lut(palette.value, "linear", 0, Number(white.value), full);
    level.textContent = white.value + " counts";
    const image = context.createImageData(canvas.width, canvas.height);
    GeecsCameraRules.paint(frame.data, full, lut, image.data);
    context.putImageData(image, 0, 0);
  }
  palette.addEventListener("change", () => { lut = null; paint(); });
  tile.addEventListener("orientation", paint);
  white.addEventListener("input", () => { lut = null; paint(); });

  function status() {
    const age = meta ? Date.now() / 1000 - meta.stamp : null;
    const state = problem ? "failed" : age === null ? "unknown" : age < -1 || age > 3 ? "degraded" : "ok";
    chip.dataset.state = state;
    chip.textContent = problem || (age === null ? "Connecting" : age < -1 ? "Check source clock" : age > 3 ? "Held frame" : "Receiving");
    if (meta) {
      const orientation = tile.dataset.oriented === "true" ? tile.dataset.transform : "driver orientation · crosshair unavailable";
      footer.textContent = `Frame ${meta.frame} · ${age.toFixed(1)} s old · ${orientation === "None" ? "driver orientation" : orientation}`;
      footer.title = `${meta.width} × ${meta.height} · native · 0–${full} counts`;
    }
  }
  setInterval(status, 250);

  async function poll() {
    try {
      if (document.hidden) return;
      const url = new URL(tile.dataset.frameUrl, location.href);
      url.searchParams.set("size", "native");
      if (token) url.searchParams.set("since", token);
      await GeecsCameraRules.within(3500, async (signal) => {
        const response = await fetch(url, {signal, credentials: "omit", referrerPolicy: "no-referrer", cache: "no-store"});
        if (response.status === 204) { problem = ""; return; }
        if (!response.ok) throw new Error(response.status === 503 ? await response.text() : `HTTP ${response.status}`);
        const next = JSON.parse(response.headers.get("X-Frame"));
        if (next.step !== 1) throw new Error("Native resolution unavailable from this relay");
        const decoded = GeecsCameraRules.decodeRaw(await response.arrayBuffer(), next);
        if (!decoded.ok) throw new Error(decoded.why);
        if (full !== decoded.full) {
          full = decoded.full;
          white.max = String(full);
          white.value = String(full);
          white.disabled = false;
          lut = null;
        }
        raw = decoded;
        paint();
        canvas.hidden = false;
        tile.dispatchEvent(new Event("geometry"));
        meta = next;
        token = response.headers.get("X-Token");
        problem = "";
      });
    } catch (err) {
      problem = err.message;
    } finally {
      status();
      setTimeout(poll, 500);
    }
  }
  poll();
}
function previewCamera(img) {
  const label = img.closest("a").querySelector("small");
  const tile = img.closest(".camera-tile");
  let retry;
  function lost() {
    img.dataset.failed = "true";
    tile.dispatchEvent(new Event("geometry"));
  }
  img.addEventListener("load", () => {
    delete img.dataset.failed;
    tile.dispatchEvent(new Event("geometry"));
  });
  function start() {
    if (document.hidden) return;
    label.textContent = "MJPG1";
    img.src = img.dataset.mjpgUrl;
  }
  function stop() {
    clearTimeout(retry);
    img.removeAttribute("src");
    lost();
  }
  img.addEventListener("error", () => {
    if (!img.hasAttribute("src") || document.hidden) return;
    lost();
    label.textContent = "Preview unavailable";
    clearTimeout(retry);
    retry = setTimeout(start, 3000);
  });
  document.addEventListener("visibilitychange", () => document.hidden ? stop() : start());
  window.addEventListener("pagehide", stop);
  window.addEventListener("pageshow", () => { if (!img.hasAttribute("src")) start(); });
  start();
}

const palette = document.querySelector("#wall-map");
const paletteKey = "geecs.cameraWall.colormap";
for (const name of Object.keys(GeecsCameraRules.MAPS)) palette.add(new Option(name, name));
try {
  const saved = localStorage.getItem(paletteKey);
  if (Object.hasOwn(GeecsCameraRules.MAPS, saved)) palette.value = saved;
} catch (_) { /* Storage may be disabled for a kiosk. */ }

function applyPalette() {
  const rgb = GeecsCameraRules.lut(palette.value, "linear", 0, 255);
  document.querySelectorAll("#wall-colors feComponentTransfer > *").forEach((channel, i) => {
    channel.setAttribute("tableValues", rgb.filter((_, j) => j % 3 === i).map(v => v / 255).join(" "));
  });
  for (const img of document.querySelectorAll("[data-mjpg-url]")) {
    img.style.filter = palette.value === "grey" ? "none" : "url(#wall-colors)";
  }
}
palette.addEventListener("change", () => {
  applyPalette();
  try { localStorage.setItem(paletteKey, palette.value); } catch (_) { /* Kiosk storage. */ }
});
applyPalette();

let hare;
async function watchTarget(tile) {
  const svg = tile.querySelector(".aim");
  if (!svg || !tile.dataset.device) return;
  const path = svg.querySelector("path"), img = tile.querySelector("img"), canvas = tile.querySelector("canvas");
  const values = {};
  function draw() {
    const {width, height, crosshair1_x: x, crosshair1_y: y} = values;
    path.removeAttribute("d");
    if (![1, true].includes(values.crosshair1_use) || !(width > 0 && height > 0) ||
        !Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x >= width || y >= height) return;
    if (img) {
      if (img.dataset.failed || !img.hasAttribute("src") || !img.naturalWidth) return;
      const [w, h] = GeecsCameraRules.imageSize(img.naturalWidth, img.naturalHeight, width, height);
      if (w !== width || h !== height) return;
    }
    if (canvas && (tile.dataset.oriented !== "true" || canvas.width !== width || canvas.height !== height)) return;
    const rgb = ["r", "g", "b"].map(k => values["crosshair1_" + k]);
    const sx = values.crosshair1_sx, sy = values.crosshair1_sy;
    if (![...rgb, sx, sy].every(Number.isFinite)) return;
    const halfX = Math.max(sx / 2, 8 * width / svg.clientWidth);
    const halfY = Math.max(sy / 2, 8 * height / svg.clientHeight);
    if (![halfX, halfY].every(Number.isFinite)) return;
    const cx = x + 0.5, cy = y + 0.5;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    path.setAttribute("stroke", `rgb(${rgb.join(",")})`);
    path.setAttribute("d", `M${cx-halfX} ${cy}h${2*halfX} M${cx} ${cy-halfY}v${2*halfY}`);
  }
  const observer = new ResizeObserver(draw);
  observer.observe(svg);

  tile.addEventListener("geometry", draw);
  const wanted = new Set(["width", "height", ...["use","x","y","sx","sy","r","g","b"].map(k => "crosshair1_" + k)]);
  if (canvas) wanted.add("transform");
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
document.querySelectorAll("[data-mjpg-url]").forEach(previewCamera);
document.querySelectorAll("[data-frame-url]").forEach(inspectCamera);
document.querySelectorAll("[data-device]").forEach(watchTarget);
