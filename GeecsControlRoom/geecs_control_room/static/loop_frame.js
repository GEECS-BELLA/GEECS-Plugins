// The loop page's frame (device_loop.html): the camera's raw frame, asked of this server at most
// twice a second, with the loop's measured position and target on it. camera_rules.js gives the
// answer's meaning, the decoding, the levels and the fit; loop_rules.js where the marks go and the
// words. The loop's values are the device page's (GeecsDevicePage, Hare's frames): nothing is
// computed from the image and nothing is written from here.
(function () {
  "use strict";
  const box = document.getElementById("loop-frame"), P = window.GeecsDevicePage;
  if (!box || !P) return;
  const R = window.GeecsCameraRules, L = window.GeecsLoopRules;
  const $ = (id) => document.getElementById(id);
  const viewport = $("loop-viewport"), canvas = $("loop-image"), ctx = canvas.getContext("2d");
  const frame = document.createElement("canvas"), fctx = frame.getContext("2d");
  const X = box.dataset.x, Y = box.dataset.y, POLL_MS = 500, TIMEOUT_MS = 8000;
  const token = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
  let held = null, etag = null, lastNew = 0, failed = null;

  function take(f) { // a decoded frame: levels from its own histogram, then the grey map
    const lv = R.autoLevels(R.histogram(f.data, f.full), f.full), lut = R.lut("grey", "linear", lv.black, lv.white, f.full);
    frame.width = f.width; frame.height = f.height;
    const img = fctx.createImageData(f.width, f.height), px = img.data, d = f.data;
    for (let i = 0, j = 0; i < d.length; i++, j += 4) {
      const k = 3 * (d[i] > f.full ? f.full : d[i]);
      px[j] = lut[k]; px[j + 1] = lut[k + 1]; px[j + 2] = lut[k + 2]; px[j + 3] = 255;
    }
    fctx.putImageData(img, 0, 0);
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
    const dpr = window.devicePixelRatio || 1, r = viewport.getBoundingClientRect();
    canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const state = L.chip(!!held, (performance.now() - lastNew) / 1000, failed), chip = $("loop-frame-state");
    chip.textContent = state.text; chip.dataset.state = state.state;
    $("loop-frame-error").hidden = !failed; $("loop-frame-error-text").textContent = failed || "";
    const m = L.marks({ valueX: P.frame("value", X), valueY: P.frame("value", Y), targetX: P.frame("setpoint_applied", X), targetY: P.frame("setpoint_applied", Y) }, held ? held.width : 0, held ? held.height : 0);
    $("loop-frame-note").textContent = L.note(m, X, Y);
    if (!held) return;
    const view = R.fit(r.width, r.height, held.width, held.height);
    ctx.setTransform(dpr * view.scale, 0, 0, dpr * view.scale, dpr * view.ox, dpr * view.oy);
    ctx.imageSmoothingEnabled = view.scale * dpr < 1; // magnified: square pixels
    ctx.drawImage(frame, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (m.targetOn) mark(ctx, view, m.target, token("--accent"), true);
    if (m.measuredOn) mark(ctx, view, m.measured, token("--trace-2"), false);
  }

  async function poll() {
    for (;;) {
      const t0 = performance.now();
      if (!document.hidden) {
        try {
          const got = await R.within(TIMEOUT_MS, async (signal) => {
            const r = await fetch(box.dataset.rawUrl, { cache: "no-store", headers: R.ifNoneMatch(etag), signal });
            const answer = R.rawAnswer(r.status);
            if (answer === "same") return null;
            if (answer === "error") { let d = `answered ${r.status}`; try { d = (await r.json()).detail || d; } catch (_) { /* not JSON */ } throw new Error(d); }
            const h = (k) => r.headers.get(k);
            const f = R.decodeRaw(await r.arrayBuffer(), { width: h("X-Frame-Width"), height: h("X-Frame-Height"), fullScale: h("X-Frame-Full-Scale"), tag: h("X-Frame-Tag") });
            if (!f.ok) throw new Error(f.why);
            return [h("ETag"), f];
          });
          failed = null;
          if (got) { etag = got[0]; take(got[1]); lastNew = performance.now(); }
        } catch (e) {
          etag = null; failed = String((e && e.message) || e); // the next ask is a full one
        }
        draw();
      }
      await new Promise((done) => setTimeout(done, Math.max(0, POLL_MS - (performance.now() - t0))));
    }
  }

  P.on(draw); // the marks follow the loop's values between frames
  window.addEventListener("resize", draw);
  poll();
})();
