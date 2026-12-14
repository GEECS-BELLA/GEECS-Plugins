// The loop page's frame (device_loop.html): the camera's raw frame, from the configured relay or Control Room at most
// twice a second, with the loop's measured position and target on it. camera_rules.js gives the
// ask, the decoding, the levels, the paint and the fit (the camera page's own); loop_rules.js where
// the marks go and the words. The loop's values are the device page's (GeecsDevicePage, Hare's
// frames): nothing is computed from the image and nothing is written from here.
(function () {
  "use strict";
  const box = document.getElementById("loop-frame"), P = window.GeecsDevicePage;
  if (!box || !P) return;
  const R = window.GeecsCameraRules, L = window.GeecsLoopRules;
  const $ = (id) => document.getElementById(id);
  const viewport = $("loop-viewport"), canvas = $("loop-image"), ctx = canvas.getContext("2d");
  const frame = document.createElement("canvas"), fctx = frame.getContext("2d");
  const X = box.dataset.x, Y = box.dataset.y, PERIOD_MS = 500, TIMEOUT_MS = 5000;
  const token = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  let held = null, etag = null, changedAt = null, failed = null, vw = 0, vh = 0, queued = false;

  function take(f) { // a decoded frame: levels from its own histogram, then the grey map
    const lv = R.autoLevels(R.histogram(f.data, f.full), f.full);
    frame.width = f.width; frame.height = f.height;
    const img = fctx.createImageData(f.width, f.height);
    R.paint(f.data, f.full, R.lut("grey", "linear", lv.black, lv.white, f.full), img.data);
    fctx.putImageData(img, 0, 0);
    if (held && L.moved(f.tag, held.tag)) changedAt = performance.now(); // the first frame held is no change seen
    held = f;
  }

  function mark(c, view, p, colour, ring) {
    const [vx, vy] = R.toView(view, p[0], p[1]);
    c.save(); c.strokeStyle = colour; c.lineWidth = 1.5;
    c.beginPath();
    if (ring) { c.arc(vx, vy, 9, 0, 2 * Math.PI); c.moveTo(vx - 14, vy); c.lineTo(vx - 4, vy); c.moveTo(vx + 4, vy); c.lineTo(vx + 14, vy); c.moveTo(vx, vy - 14); c.lineTo(vx, vy - 4); c.moveTo(vx, vy + 4); c.lineTo(vx, vy + 14); }
    else { c.moveTo(vx - 7, vy - 7); c.lineTo(vx + 7, vy + 7); c.moveTo(vx - 7, vy + 7); c.lineTo(vx + 7, vy - 7); }
    c.stroke(); c.restore();
  }

  function draw() {
    queued = false;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const state = L.chip(!!held, changedAt === null ? null : (performance.now() - changedAt) / 1000, failed), chip = $("loop-frame-state");
    chip.textContent = state.text; chip.dataset.state = state.state;
    $("loop-frame-error").hidden = !failed; $("loop-frame-error-text").textContent = failed || "";
    const unit = L.notPixels(P.meta("value", X).units) || L.notPixels(P.meta("value", Y).units);
    const why = L.unusable(L.reasonWord(P.frame("reason"), P.meta("reason")));
    const m = L.marks({ valueX: P.frame("value", X), valueY: P.frame("value", Y), targetX: P.frame("setpoint_applied", X), targetY: P.frame("setpoint_applied", Y) }, held ? held.width : 0, held ? held.height : 0, why);
    $("loop-frame-note").textContent = unit ? `the loop's value is in ${unit}, not pixels: no marks` : L.note(m, X, Y, L.unjudged(L.reasonWord(P.frame("mode_taken"), P.meta("mode_taken"))));
    if (!held || !vw) return;
    const view = R.fit(vw, vh, held.width, held.height);
    ctx.setTransform(dpr * view.scale, 0, 0, dpr * view.scale, dpr * view.ox, dpr * view.oy);
    ctx.imageSmoothingEnabled = view.scale * dpr < 1; // magnified: square pixels
    ctx.drawImage(frame, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const crop = window.GeecsLoopPage && L.roiRect(window.GeecsLoopPage.crop, held.width, held.height), key = $("loop-frame-crop");
    if (key) key.hidden = !crop;
    if (crop) { // the recipe's crop: what the analysis measures inside, whatever the value's unit
      const [ax, ay] = R.toView(view, crop.x, crop.y), [bx, by] = R.toView(view, crop.x + crop.w, crop.y + crop.h);
      ctx.save(); ctx.strokeStyle = token("--trace-3"); ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.strokeRect(ax, ay, bx - ax, by - ay); ctx.restore();
    }
    if (unit) return;
    if (m.targetOn) mark(ctx, view, m.target, token("--accent"), true);
    if (m.measuredOn) mark(ctx, view, m.measured, token("--trace-2"), false);
  }
  const redraw = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };
  function resize() {
    const dpr = window.devicePixelRatio || 1, r = viewport.getBoundingClientRect();
    vw = r.width; vh = r.height;
    canvas.width = Math.round(vw * dpr); canvas.height = Math.round(vh * dpr);
    redraw();
  }

  async function poll() {
    for (;;) {
      const t0 = performance.now();
      if (!document.hidden) {
        try {
          const got = await R.within(TIMEOUT_MS, (signal) => R.fetchRaw(fetch, box.dataset.rawUrl, etag, signal));
          failed = null;
          if (got) { etag = got[0]; take(got[1]); }
        } catch (e) {
          etag = null; failed = String((e && e.message) || e); // the next ask is a full one
          redraw();
          await sleep(1000);
        }
        redraw();
      }
      await sleep(Math.max(0, PERIOD_MS - (performance.now() - t0)));
    }
  }

  if (window.GeecsLoopPage) window.GeecsLoopPage.on(redraw); // the recipe's crop, when the Measurement tab reads it
  P.on(redraw); // the marks follow the loop's values between frames, once a display frame
  new ResizeObserver(resize).observe(viewport);
  setInterval(redraw, 1000); // the chip's age, while nothing else changes
  if (box.dataset.relayUrl) {
    GeecsFrameRelayClient.deviceView(box, "Loop display", () => "full", take, reason => {
      failed = reason || null;
      redraw();
    });
  } else poll();
})();
