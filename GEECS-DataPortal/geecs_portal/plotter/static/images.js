// The Images page's big view: one bin or shot at full size, every camera
// row of the strip stacked in it, stepped together with ‹ › (a click on any
// row's tile opens that bin or shot). The rows line up tile by tile (the
// same bins in the same order), so the big view's place is one index for
// all. Each row is its tile's own picture (its ROI, levels and colour map,
// following the tile as they change); with a recipe picked for that row, a
// shot is the portal's processing preview instead (image.png, the whole
// frame on its own levels). A trace row's tile (a scope's shot, or its
// bin's mean) is drawn as a plot that zooms, from the strip's trace route
// (api/images/trace, the tile's own rows). The selection is the browser
// tab's (sessionStorage, per scan and strip), never the set's; a 2-D map
// cell opens the page on its bin (?bin=). Send to logbook draws the rows,
// as shown, into one picture (strip_export.js's GeecsExport.stacked: white,
// each under its row's name) and posts it through the Plot tab's send
// drawer (PlotTools.openSendImage).
"use strict";

(function () {
  const view = document.getElementById("bigview");
  if (!view) return;
  const $ = (id) => document.getElementById(id);
  const d = view.dataset;
  const mode = d.mode;  // "bins", "shots" or "pick" (one shot per bin)
  const single = mode === "shots" || mode === "pick";  // each tile one shot
  const tools = window.PlotTools || { config: () => ({ responsive: true }), themed: (v) => v };
  const portal = d.inPortal === "true";
  const kept = (key) => { try { return sessionStorage.getItem(key) || ""; } catch (_) { return ""; } };
  const keep = (key, value) => { try { sessionStorage.setItem(key, value); } catch (_) { /* storage off */ } };
  const key = `geecs-plot:big:${d.day}:${d.scan}:${mode}`;
  const PROCESSING_KEY = "geecs-plot:processing";

  // One entry per camera row that has tiles: its strip, tiles and big-view
  // slot (the first row's ids are plain, the others carry "@N").
  const rows = Array.from(document.querySelectorAll(".strip[data-cam]")).map((strip) => {
    const sfx = strip.dataset.cam === "1" ? "" : `@${strip.dataset.cam}`;
    return {
      strip, sfx,
      tiles: Array.from(strip.querySelectorAll(".tile")),
      device: strip.dataset.device || d.device,
      trace: strip.dataset.kind === "trace",
      image: $(`big-image${sfx}`), plot: $(`big-trace${sfx}`), note: $(`big-note${sfx}`),
      processing: $(`big-processing${sfx}`), box: $(`big-processing-box${sfx}`),
      figure: null,  // the trace figure drawn, re-themed on a theme change
      loading: null,  // the draw under way, until its picture has arrived or failed
    };
  }).filter((row) => row.tiles.length && row.image);
  const note = $("big-note");
  const caption = $("big-caption");
  const total = () => Math.max(0, ...rows.map((row) => row.tiles.length));
  if (!rows.length || !total()) { if (note) note.textContent = "Nothing to show: this scan has no shots."; return; }

  // ---- where to start: the map's bin, else this tab's last pick ----
  function start() {
    // A map cell names the open scan's Bin #; pooled scans number their
    // own, and manual bins are named by their centre: neither is a Bin #.
    const wanted = d.multi === "true" || d.manualBins === "true" ? null : new URLSearchParams(location.search).get("bin");
    if (wanted !== null) {
      const i = rows[0].tiles.findIndex((t) => t.dataset.bin === wanted);
      if (i >= 0) return i;
    }
    const last = Number(kept(key));
    return Number.isInteger(last) && last >= 0 && last < total() ? last : 0;
  }
  let current = start();
  let draws = 0;  // every draw of a row: a send made across one is refused

  // ---- the processing preview (a shot's pixels, ephemeral, write-free) ----
  // The choices are the device route's: recipes, for a device that renders.
  // Asked per camera row (each camera has its own recipes), once each.
  function offerProcessing(row) {
    if (!(portal && single) || row.trace || !row.processing) return;
    const fill = (names) => {
      while (row.processing.options.length > 1) row.processing.remove(1);
      for (const n of names) row.processing.add(new Option(n, n));
      const last = kept(`${PROCESSING_KEY}:${row.device}`);
      row.processing.value = names.includes(last) ? last : "";
      row.box.hidden = !names.length;
      if (row.processing.value) picture(row, current);
    };
    const query = new URLSearchParams({ device: row.device, day: d.day });
    fetch(`${d.portalRoot}/api/run/${encodeURIComponent(d.uid)}/device?${query}`)
      .then((r) => (r.ok ? r.json() : { processing_options: [] }))
      .then(({ processing_options: names }) => fill(names || []))
      .catch(() => { /* no choice offered */ });
    row.processing.addEventListener("change", () => {
      keep(`${PROCESSING_KEY}:${row.device}`, row.processing.value);
      picture(row, current);
    });
  }

  // ---- drawing one row ----
  function shotUrl(row, tile) {
    // The colour map as it is now (the rail changes it without a reload).
    const field = row.sfx ? `cmap${row.sfx}` : "cmap";
    const cmap = (document.querySelector(`[name="${field}"]`) || {}).value || d.cmap;
    // A shot of another scan (pooled scans) opens that scan, at its own row.
    const uid = tile.dataset.uid || d.uid;
    const shot = tile.dataset.row || tile.dataset.index;
    const query = new URLSearchParams({ device: row.device, shot: String(shot), day: tile.dataset.day || d.day });
    query.set("display", JSON.stringify({ cmap }));
    query.set("processing", row.processing.value);
    return `${d.portalRoot}/run/${encodeURIComponent(uid)}/image.png?${query}`;
  }
  async function why(url) {
    // A missed shot or a bad file answers with its reason; say it.
    try {
      const body = await (await fetch(url)).json();
      return body.detail || "no image";
    } catch (_) { return "no image"; }
  }
  function picture(row, i) {
    const tile = row.tiles[i];
    // Nothing of the bin shown before is kept to be sent under this one's name.
    draws++;
    const turn = row.loading = tile ? {} : null;
    row.figure = null;
    row.image.hidden = row.trace || !tile;
    row.plot.hidden = !row.trace || !tile;
    if (!tile) { row.note.textContent = "This row has no tile here."; return; }
    if (row.trace) { trace(row, i, turn); return; }
    const thumb = tile.querySelector("img");
    const processed = single && portal && row.processing && row.processing.value;
    // The tile's picture, drawn with a colour bar beside it.
    // (without the tile's slim bar: the big view draws its own, with axes)
    const own = (thumb.getAttribute("src") || "").replace(/&cbar=true/, "");
    const src = processed ? shotUrl(row, tile) : own && `${own}&bar=true`;
    row.image.alt = `${row.device} ${tile.dataset.caption}`;
    if (!src) {
      row.image.removeAttribute("src");
      // A shared z scale: the strip's levels are still being read; the
      // tile's picture arriving redraws this (the observer below).
      row.note.textContent = "Waiting for the strip's levels…";
      return;
    }
    row.note.textContent = processed
      ? `${row.processing.value}, previewed: the whole frame on its own levels.`
      : mode === "bins" ? "The bin's average, as its tile draws it." : "";
    // The send decodes this address afresh, so the row waits for nothing once it is known.
    row.loading = null;
    row.image.onerror = async () => { if (current === i) row.note.textContent = await why(src); };
    row.image.src = src;
  }
  function drawFigure(row, figure) {
    row.figure = figure;
    const fig = tools.themed(JSON.parse(JSON.stringify(figure)));
    Plotly.react(row.plot, fig.data, fig.layout, tools.config());
  }
  function trace(row, i, turn) {
    // The tile's own URL (its rows, channel and filters), as a figure.
    const own = row.tiles[i].querySelector("img").dataset.tile || "";
    const url = own.replace("/api/images/tile.png?", "/api/images/trace?");
    row.plot.dataset.caption = `${row.device} · ${row.tiles[i].dataset.caption}`;
    row.note.textContent = "Loading the trace…";
    fetch(url)
      .then((r) => r.json().then((body) => ({ r, body })))
      .then(({ r, body }) => {
        if (row.loading !== turn) return;
        if (!r.ok) { Plotly.purge(row.plot); row.note.textContent = String(body.detail || r.statusText); return; }
        const how = body.note
          ? `The bin's mean: ${body.note}. Drag to zoom, double-click to reset.`
          : "The bin's mean, sample by sample: drag to zoom, double-click to reset.";
        const lacks = (body.missing || []).length ? `Not drawn: ${body.missing.join("; ")}. ` : "";
        row.note.textContent = lacks + (mode === "bins" && body.shots > 1 ? how : "Drag to zoom, double-click to reset.");
        drawFigure(row, body.figure);
      })
      .catch((error) => {
        if (row.loading !== turn) return;
        row.figure = null; Plotly.purge(row.plot); row.note.textContent = String(error);
      })
      .finally(() => { if (row.loading === turn) row.loading = null; });
  }
  function show(i) {
    current = Math.max(0, Math.min(total() - 1, i));
    keep(key, String(current));
    for (const row of rows) {
      row.tiles.forEach((t, k) => t.toggleAttribute("aria-current", k === current));
    }
    const named = rows.find((row) => row.tiles[current]);
    caption.textContent = named ? named.tiles[current].dataset.caption : "";
    for (const row of rows) picture(row, current);
  }

  for (const row of rows) {
    row.tiles.forEach((tile, i) => tile.addEventListener("click", () => show(i)));
    offerProcessing(row);
  }
  // A tile's picture changes under the big view (a shared z scale read,
  // a new colour map, levels or ROI): follow it, in its own row.
  if (typeof MutationObserver !== "undefined") {
    const observer = new MutationObserver((changes) => {
      for (const row of rows) {
        // (a trace's figure does not change with its tile's y range)
        const img = row.tiles[current] && row.tiles[current].querySelector("img");
        if (!row.trace && changes.some((c) => c.target === img)) picture(row, current);
      }
    });
    for (const img of document.querySelectorAll(".strip .tile img")) observer.observe(img, { attributes: true, attributeFilter: ["src"] });
  }
  for (const button of document.querySelectorAll("[data-big-step]"))
    button.addEventListener("click", () => show(current + Number(button.dataset.bigStep)));
  window.addEventListener("geecs:theme", () => {
    for (const row of rows) if (row.trace && row.figure) drawFigure(row, row.figure);
  });

  // ---- send the rows, as shown, to the scan's logbook entry ----
  async function loaded(src) {
    if (!src) return null;
    const image = new Image();
    image.src = src;
    try { await image.decode(); return image; } catch (_) { return null; }
  }
  // One row's picture: the image shown, or the trace's plot as a PNG.
  async function rowPicture(row) {
    if (row.trace) {
      if (!row.figure || row.plot.hidden) return null;
      const width = Math.round(row.plot.getBoundingClientRect().width) || 900;
      const url = await Plotly.toImage(row.plot, { format: "png", width, height: 420, scale: 2 });
      return loaded(url);
    }
    return row.image.hidden ? null : loaded(row.image.getAttribute("src"));
  }
  // The rows as one picture, drawn by strip_export.js (GeecsExport.stacked,
  // the grid export's white ground), each named as the page names it.
  // Refused while a row is loading, or when a row is drawn again meanwhile
  // (a step, even away and back, or a tile's picture changing).
  async function render() {
    const at = draws, name = title(), parts = [];
    const settled = () => {
      if (draws !== at || rows.some((row) => row.loading)) throw new Error("a row's picture is still being read, send again in a moment");
    };
    settled();
    for (const row of rows) {
      const image = await rowPicture(row);
      const label = $(`big-row${row.sfx}`)?.querySelector("figcaption");
      parts.push({ name: (label && label.textContent) || row.device, image });
    }
    settled();
    return window.GeecsExport.stacked(parts, name);
  }
  // The scan and the bin or shot, as the caption names it.
  const title = () => [d.provenance, caption.textContent].filter(Boolean).join("  ·  ");
  const sendButton = document.querySelector("[data-big-send]");
  sendButton?.addEventListener("click", () => {
    if (!window.PlotTools || !window.PlotTools.sendable) {
      if (window.GeecsKit) window.GeecsKit.toast("Sending to the logbook is not set up on this portal");
      return;
    }
    window.PlotTools.openSendImage(render, title());
  });

  show(current);
})();
