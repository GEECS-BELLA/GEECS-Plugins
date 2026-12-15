// Browser transport for GeecsFrameRelay's FRAME_CONTRACT.md v0.2.
"use strict";
window.GeecsFrameRelayClient = function (endpoint, device, bin, onFrame, onStatus, who) {
  let viewer, form, token, timer, pending, failures = 0, generation = 0;
  async function poll() {
    if (!form || pending) return;
    const version = generation;
    const request = new AbortController();
    pending = request;
    let reachableUnavailable = false, status;
    let delay = form === "full" ? 500 : 1000;
    const watchdog = setTimeout(() => request.abort(), 6000);
    try {
      const url = new URL(endpoint);
      const params = url.searchParams;
      params.set("viewer", viewer);
      params.set("form", form);
      params.set("who", who);
      params.set("rate", form === "full" ? 2 : 1);
      if (form === "overview") {
        params.set("bin", bin);
        params.set("bin_mode", "peak");
      }
      if (token) params.set("since", token);
      const r = await fetch(url, {signal: request.signal, cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer"});
      if (version !== generation) return;
      if (!r.ok) {
        status = r.status;
        reachableUnavailable = r.status === 503;
        if (r.status === 429) {
          const body = await r.json();
          delay = Math.max(delay, Number(body.retry_after_s || 0) * 1000);
          const names = body.holders.map(h => [h.who, h.address].filter(Boolean).join(" · "));
          throw new Error(body.refused + " · " + names.join(", "));
        }
        throw new Error((await r.text()) || "HTTP " + r.status);
      }
      if (r.status !== 204) {
        const get = key => r.headers.get("X-Frame-" + key);
        if (get("Contract") !== "0.2" || get("Dtype") !== "uint16" || get("Form") !== form ||
            (device && get("Source") !== device) || get("Origin") !== "0,0") throw new Error("Unexpected relay frame");
        const [sw, sh] = (get("Sensor") || "").split(",").map(Number), step = Number(get("Bin"));
        const width = Number(get("Width")), height = Number(get("Height"));
        if (![sw, sh, step, width, height].every(n => Number.isInteger(n) && n > 0) ||
            Math.ceil(sw / step) !== width || Math.ceil(sh / step) !== height || (form === "full" && step !== 1))
          throw new Error("Invalid relay geometry");
        const ageHeader = get("Age");
        const age = Number(ageHeader);
        if (!ageHeader?.trim() || !Number.isFinite(age)) throw new Error("Invalid relay frame age");
        const receivedAt = performance.now();
        const raw = GeecsCameraRules.decodeRaw(await r.arrayBuffer(), {width, height, fullScale: Number(get("Full-Scale"))});
        if (version !== generation) return;
        if (!raw.ok) throw new Error(raw.why);
        onFrame({...raw, sw, sh, step, age, receivedAt, number: get("Number")});
        token = get("Token");

      }
      failures = 0;
      onStatus("");
    } catch (e) {
      if (version === generation) {
        // A newly opened monitor can need an initial callback. Keep its
        // lease alive during a reachable 503 even after a long outage.
        if (!reachableUnavailable) {
          delay = Math.max(delay, Math.min(30000, 2000 * 2 ** Math.min(failures++, 4)));
        }
        onStatus(e.message, status);
      }
    } finally {
      clearTimeout(watchdog);
      pending = null;
      if (form) timer = setTimeout(poll, version === generation ? delay : 0);
    }
  }
  return function setForm(next) {
    if (form === next) return;
    generation++;
    clearTimeout(timer);
    pending?.abort();
    token = null;
    failures = 0;
    form = next;
    if (!form && viewer) {
      const url = new URL("../release", endpoint);
      url.searchParams.set("viewer", viewer);
      fetch(url, {method: "POST", keepalive: true, credentials: "omit", referrerPolicy: "no-referrer"}).catch(() => {});
      viewer = null;
    }
    if (form) {
      // getRandomValues works on the lab's plain-HTTP development origin.
      viewer ||= Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16).padStart(8, "0")).join("");
      poll();
    }
  };
};

// Device and loop displays share visibility and lease handling. A hidden or
// navigated-away page releases the viewer; a relay refusal stays on this path.
// So does a page that pauses its frames (`data-frames-paused` on the box, said
// with a `geecs:frames` event on the document: a wavefront sensor's map views).
window.GeecsFrameRelayClient.deviceView = function (box, who, selectedForm, onFrame, onStatus) {
  const stream = GeecsFrameRelayClient(box.dataset.relayUrl, box.dataset.relaySource, 2,
    frame => onFrame({...frame, tag: frame.number}), onStatus, who);
  let open = true;
  const update = () => stream(open && !document.hidden && !box.dataset.framesPaused ? selectedForm() : null);
  document.addEventListener("visibilitychange", update);
  document.addEventListener("geecs:frames", update);
  window.addEventListener("pagehide", () => { open = false; update(); });
  window.addEventListener("pageshow", () => { open = true; update(); });
  update();
  return update;
};
