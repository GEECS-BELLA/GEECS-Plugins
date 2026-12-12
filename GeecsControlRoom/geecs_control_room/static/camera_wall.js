"use strict";

function inspectCamera(tile) {
  const canvas = tile.querySelector("canvas"), chip = tile.querySelector(".chip");
  const footer = tile.querySelector("footer"), context = canvas.getContext("2d");
  const white = tile.querySelector("input"), level = tile.querySelector("output");
  let pixels = null;
  let token = "", meta = null, problem = "", lut = null, full = 0;

  function paint() {
    if (!pixels) return;
    if (!lut) lut = GeecsCameraRules.lut("grey", "linear", 0, Number(white.value), full);
    level.textContent = white.value + " counts";
    const image = context.createImageData(canvas.width, canvas.height);
    GeecsCameraRules.paint(pixels, full, lut, image.data);
    context.putImageData(image, 0, 0);
  }
  white.addEventListener("input", () => { lut = null; paint(); });

  function status() {
    const age = meta ? Date.now() / 1000 - meta.stamp : null;
    const state = problem ? "failed" : age === null ? "unknown" : age < -1 || age > 3 ? "degraded" : "ok";
    chip.dataset.state = state;
    chip.textContent = problem || (age === null ? "Connecting" : age < -1 ? "Check source clock" : age > 3 ? "Held frame" : "Receiving");
    if (meta) {
      footer.textContent = `Frame ${meta.frame} · ${age.toFixed(1)} s old`;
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
        pixels = decoded.data;
        canvas.width = decoded.width;
        canvas.height = decoded.height;
        paint();
        canvas.hidden = false;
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
  let retry;
  function start() {
    if (document.hidden) return;
    label.textContent = "MJPG1";
    img.src = img.dataset.mjpgUrl;
  }
  function stop() {
    clearTimeout(retry);
    img.removeAttribute("src");
  }
  img.addEventListener("error", () => {
    if (!img.hasAttribute("src") || document.hidden) return;
    label.textContent = "Preview unavailable";
    clearTimeout(retry);
    retry = setTimeout(start, 3000);
  });
  document.addEventListener("visibilitychange", () => document.hidden ? stop() : start());
  window.addEventListener("pagehide", stop);
  window.addEventListener("pageshow", () => { if (!img.hasAttribute("src")) start(); });
  start();
}

document.querySelectorAll("[data-mjpg-url]").forEach(previewCamera);
document.querySelectorAll("[data-frame-url]").forEach(inspectCamera);
