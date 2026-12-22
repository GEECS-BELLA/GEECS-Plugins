// The HASO page's rules, pure: no DOM, no fetch, no clock. haso.js draws what these say;
// tests/test_haso_rules_js.py runs each rule under node. The maps' bytes, the lines through a point, the pupil box
// in millimetres and what a drag of it writes, the words of each state (the notices, the pane in a map's place,
// LIFT's), the colour bar. The colour range and Hold are wavefront_maps_rules.js's, the box's edges and their
// drag camera_rules.js's: reused, never copied. Nothing here judges the device: the words say what the module's
// verdicts and the IOCs' own records say. window.GeecsHasoRules in the page, module.exports under node.
(function (rules, C) {
  "use strict";
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const num = (v, digits = 4) => String(Number(v.toPrecision(digits)));

  // A view's array role: the live wavefront's, or LIFT's of the same name. SPOTS is the camera's frame, no array.
  const SPOTS = "spots";
  const roleOf = (view, source) => (view === SPOTS ? null : (source === "lift" ? "lift_" : "") + view);
  // The map's kind as wavefront_maps_rules.js ranges it: light starts at zero, everything else is signed.
  const rangedAs = (view) => (view === "intensity_map" ? "intensity" : "wavefront");

  // ---- a map's answer: float32, row 0 first, `columns` × `rows`; refused in words when it does not fill them
  function decode(buffer, columns, rows) {
    const nx = Number(columns), ny = Number(rows);
    if (!(Number.isInteger(nx) && nx > 0 && Number.isInteger(ny) && ny > 0)) return { ok: false, why: "the map came without its grid" };
    if (buffer.byteLength !== nx * ny * 4) return { ok: false, why: `the map is ${buffer.byteLength} bytes for ${nx} × ${ny} points` };
    const values = new Float32Array(buffer);
    let blank = true;
    for (let i = 0; i < values.length && blank; i++) blank = !Number.isFinite(values[i]);
    return { ok: true, values, nx, ny, blank };
  }

  // ---- the point and the lines through it: `at` and `size` in one unit (mm on a map, px on the spots)
  const cell = (at, size, n) => Math.min(n - 1, Math.max(0, Math.floor((at / size) * n)));
  const centres = (size, n) => Array.from({ length: n }, (_, i) => ((i + 0.5) * size) / n);
  const orNull = (v) => (finite(v) ? v : null);
  function linesAt({ values, nx, ny }, [w, h], [x, y]) {
    const i = cell(x, w, nx), j = cell(y, h, ny);
    return {
      across: { at: centres(w, nx), values: Array.from({ length: nx }, (_, k) => orNull(values[j * nx + k])) },
      down: { at: centres(h, ny), values: Array.from({ length: ny }, (_, k) => orNull(values[k * nx + i])) },
      value: orNull(values[j * nx + i]),
    };
  }
  const inside = ([x, y], [w, h]) => x >= 0 && y >= 0 && x < w && y < h;

  // ---- the pupil: four edges in mm from the sensor's top left corner, drawn and dragged in hundredths
  const EDGES = ["left", "right", "top", "bottom"];
  const STEP = 100; // per mm: the records show two decimals
  // The box as drawn; null while an edge is unread. Either of a pair may be the larger: the analysis sorts them.
  function boxOf(p) {
    if (!EDGES.every((e) => finite(p[e]))) return null;
    return { left: Math.min(p.left, p.right), right: Math.max(p.left, p.right), top: Math.min(p.top, p.bottom), bottom: Math.max(p.top, p.bottom) };
  }
  const most = (size) => Math.floor(size * STEP + 1e-6) / STEP; // never past the sensor: the record refuses it
  // A drag of the box from where it was pressed, `from`, to `to`: its edges named in `handle` ("nw", "e"), or the
  // whole box ("move"), kept on the sensor.
  function dragBox(box, handle, from, to, [w, h]) {
    if (handle === "move") {
      const shift = (lo, hi, d, size) => {
        const by = Math.max(-lo, Math.min(most(size) - hi, d));
        return [lo + by, hi + by].map((v) => Math.max(0, Math.round(v * STEP) / STEP));
      };
      const [left, right] = shift(box.left, box.right, to[0] - from[0], w), [top, bottom] = shift(box.top, box.bottom, to[1] - from[1], h);
      return { left, right, top, bottom };
    }
    const roi = { minx: box.left * STEP, miny: box.top * STEP, sizex: (box.right - box.left) * STEP, sizey: (box.bottom - box.top) * STEP };
    const d = C.dragRoi(roi, handle, to[0] * STEP, to[1] * STEP, most(w) * STEP, most(h) * STEP);
    const edge = (letter, moved, was) => (handle.includes(letter) ? Math.round(moved) / STEP : was); // an edge not dragged keeps its own value
    return {
      left: edge("w", d.minx, box.left), right: edge("e", d.minx + d.sizex, box.right),
      top: edge("n", d.miny, box.top), bottom: edge("s", d.miny + d.sizey, box.bottom),
    };
  }
  // The edges a drag may write: those its handle holds, all four for the whole box, and the other of a pair the
  // records have the wrong way round. No other: the settings are shared, and another viewer may have moved one since.
  const PAIRS = [["left", "right"], ["top", "bottom"]];
  function dragged(handle, records) {
    if (handle === "move") return EDGES.slice();
    const held = EDGES.filter((e) => handle.includes({ left: "w", right: "e", top: "n", bottom: "s" }[e]));
    for (const [lo, hi] of PAIRS) if ((held.includes(lo) || held.includes(hi)) && records[lo] > records[hi]) held.push(lo, hi);
    return EDGES.filter((e) => held.includes(e));
  }
  // The box a drag leaves: its own edges where they were dropped, the others where the records have them now.
  const dropped = (box, edges, records) => ({ ...box, ...Object.fromEntries(EDGES.filter((e) => !edges.includes(e) && finite(records[e])).map((e) => [e, records[e]])) });
  // What a box change writes: of the edges it may write, those that moved, each its own record.
  const boxWrites = (before, after, edges = EDGES) => edges.filter((e) => after[e] !== before[e]).map((e) => [`pupil_${e}`, after[e]]);
  const wholeSensor = ([w, h]) => ({ left: 0, right: w, top: 0, bottom: h });

  // ---- what the page says
  const sentence = (text) => (/[.!?]$/.test(text) ? text : `${text}.`);
  const gone = (word) => word === "unreachable" || word === "not answering";
  // The notices above the readings, most serious first: {state, title, text}. `cam` is null on a page with no
  // camera; the words (`answers`, `frames`) are the module's, every other field an IOC's own record.
  function notices({ cam, wave }) {
    const out = [], say = (state, title, text) => out.push({ state, title, text });
    const camGone = !!cam && (gone(cam.answers) || cam.answers === "error" || cam.detector === "Disconnected");
    if (camGone) {
      say("failed", "The camera is not answering", cam.answers === "unreachable"
        ? "Its IOC is not running. Start it on its host; a scan that needs this sensor is refused until then."
        : "Its IOC runs and finds no camera. Check the cable, then restart the IOC.");
    }
    if (gone(wave.answers)) {
      say("failed", "The wavefront analysis is not running", cam && !camGone ? "Its program is stopped. The camera is not: the raw spots still show, and scans still save." : "Its program is stopped.");
    } else if (wave.connected === 0 && !camGone) {
      say("failed", "The wavefront analysis gets no frames", wave.stream || "Its stream from the camera is down.");
    } else if (wave.frames === "stale" && !camGone) {
      if (cam && cam.frames === "live") say("failed", "No frame is being analysed", "The camera sends frames and the wavefront analysis answers with none: it is starting, or stuck. The numbers are the last frame's.");
      else if (cam && cam.acquire === 0) say("degraded", "The camera is stopped", "Press Start under Acquisition. The map and the numbers are the last frame's.");
      else say("degraded", "No new frame", "Nothing comes from the camera: it may be waiting for its trigger. The map and the numbers are the last frame's.");
    } else if (wave.frames === "live") {
      if (wave.light === "Too bright") {
        say("degraded", `Too bright${finite(wave.saturated) ? `: ${num(wave.saturated, 3)} % of the pixels are saturated` : ""}`,
          (wave.valid === 0 ? "No wavefront on this frame. " : "") + "Shorten the exposure or put a filter in: above about 2 %, no spots are found.");
      } else if (wave.light === "Dark") {
        say("degraded", "No light on the sensor", finite(wave.brightest) ? `The brightest pixel is ${num(wave.brightest)} counts.` : "");
      } else if (wave.valid === 0) say("degraded", "No wavefront on this frame", wave.error || "The analysis gave no reason.");
    }
    if (cam && cam.lock && cam.lock !== "Free") {
      say("running", "A scan is using this sensor", `${cam.owner ? `${cam.owner} holds the camera. ` : ""}Exposure, gain and trigger are refused until it ends. Everything else here still works: it does not change what the scan saves.`);
    }
    if (wave.refused) say("degraded", "The last setting was not taken", wave.refused);
    return out;
  }

  // The pane in a live map's place when its frame has no wavefront.
  function noWavefront(light, error) {
    const why = light === "Dark" ? ": no light" : light === "Too bright" ? ": too much light" : " on this frame";
    return { title: `No wavefront${why}`, detail: [error && sentence(error), "The raw spots show the light."].filter(Boolean).join(" ") };
  }
  // The pane in LIFT's place when it has no map: none asked for yet, one computing, or none found.
  function noLift(state, error) {
    if (state === "Computing") return { title: "Computing LIFT", detail: "The first one shows here when it is done." };
    if (state === "Failed") return { title: "LIFT found no wavefront", detail: error || "The analysis gave no reason." };
    return { title: "No LIFT yet", detail: error || "Compute LIFT takes the newest shot." };
  }
  // The LIFT choice's own word: which shot its map is of.
  function liftLabel(valid, shot, state) {
    if (valid === 1) return `LIFT, shot ${shot}`;
    return state === "Computing" ? "LIFT, computing" : state === "Failed" ? "LIFT, failed" : "LIFT, none yet";
  }
  // The line under Compute: how long it has run, beside how long the last one took.
  function liftLine(state, forS, tookMs, error) {
    const last = finite(tookMs) ? `${num(tookMs / 1000, 2)} s` : null;
    if (state === "Computing") return `Computing, ${Math.max(0, Math.floor(forS))} s so far${last ? ` (the last took ${last})` : ""}. The live map goes on.`;
    if (state === "Failed") return `Failed: ${error || "no reason given"}`;
    return error || (last ? `The last took ${last}.` : "Finer than the live map, and slower: several seconds a shot.");
  }

  // LIFT's progress from its records: `made` names the last result (its shot, its settings and its time), null while
  // unread. A result ends a run whether or not the Idle between two runs was seen: kept recomputing, it lasts a
  // millisecond. An unread state ends nothing. → {state, made, since: when the run under way began, done}.
  function liftStep(was, state, made, now) {
    if (state !== "Idle" && state !== "Computing" && state !== "Failed") return { ...was, done: false };
    const done = (was.state === "Computing" && state !== "Computing") || (was.made !== null && made !== null && made !== was.made);
    return { state, made: made === null ? was.made : made, since: state !== "Computing" ? null : done || was.since === null ? now : was.since, done };
  }
  const liftMade = (shot, revision, took) => (finite(shot) ? `${shot}:${revision}:${took}` : null);

  // Beside a map computed before the last change of a setting: LIFT's can be many seconds old.
  const settingsWord = (made, now) => (finite(made) && finite(now) && made !== now ? ", with earlier settings" : "");

  // The colour bar, lowest at the foot, from the stops Plotly or a raster is given.
  const gradient = (scale) => `linear-gradient(to top, ${scale.map(([t, colour]) => `${colour} ${t * 100}%`).join(", ")})`;
  // The point's words: where it is and its value ("outside the pupil" where a map has none).
  function pointText([x, y], unit, value, units, none = "outside the pupil") {
    const at = unit === "mm" ? `${x.toFixed(2)}, ${y.toFixed(2)} mm` : `${Math.floor(x)}, ${Math.floor(y)} px`;
    return `${at}: ${value === null ? none : `${num(value)} ${units}`}`;
  }

  Object.assign(rules, { num, SPOTS, EDGES, roleOf, rangedAs, decode, linesAt, inside, boxOf, dragBox, dragged, dropped, boxWrites, wholeSensor, notices, noWavefront, noLift, liftLabel, liftLine, liftStep, liftMade, settingsWord, gradient, pointText });
})(
  typeof module === "object" ? module.exports : (window.GeecsHasoRules = {}),
  typeof module === "object" ? require("./camera_rules.js") : window.GeecsCameraRules,
);
