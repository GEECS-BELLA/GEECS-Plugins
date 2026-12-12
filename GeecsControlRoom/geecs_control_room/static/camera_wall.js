"use strict";

function watchTile(tile) {
  const canvas = tile.querySelector("canvas"), chip = tile.querySelector(".chip");
  const footer = tile.querySelector("footer"), context = canvas.getContext("2d");
  let token = "", meta = null, problem = "", lut = null, full = 0;

  function status() {
    const age = meta ? Date.now() / 1000 - meta.stamp : null;
    const state = problem ? "failed" : age === null ? "unknown" : age < -1 || age > 3 ? "degraded" : "ok";
    chip.dataset.state = state;
    chip.textContent = problem || (age === null ? "Connecting" : age < -1 ? "Check source clock" : age > 3 ? "Held frame" : "Receiving");
    if (meta) {
      footer.textContent = `Frame ${meta.frame} · ${age.toFixed(1)} s old`;
      footer.title = `${meta.width} × ${meta.height} · ${meta.step === 1 ? "native" : meta.step + "× peak overview"} · 0–${full} counts`;
    }
  }
  setInterval(status, 250);

  async function poll() {
    try {
      if (document.hidden) return;
      const url = new URL(tile.dataset.frameUrl, location.href);
      if (token) url.searchParams.set("since", token);
      await GeecsCameraRules.within(3500, async (signal) => {
        const response = await fetch(url, {signal, credentials: "omit", referrerPolicy: "no-referrer", cache: "no-store"});
        if (response.status === 204) { problem = ""; return; }
        if (!response.ok) throw new Error(response.status === 503 ? await response.text() : `HTTP ${response.status}`);
        const next = JSON.parse(response.headers.get("X-Frame"));
        const decoded = GeecsCameraRules.decodeRaw(await response.arrayBuffer(), next);
        if (!decoded.ok) throw new Error(decoded.why);
        if (full !== decoded.full) {
          full = decoded.full;
          lut = GeecsCameraRules.lut("grey", "linear", 0, full, full);
        }
        const image = context.createImageData(decoded.width, decoded.height);
        GeecsCameraRules.paint(decoded.data, full, lut, image.data);
        canvas.width = decoded.width;
        canvas.height = decoded.height;
        context.putImageData(image, 0, 0);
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
document.querySelectorAll("[data-frame-url]").forEach(watchTile);
