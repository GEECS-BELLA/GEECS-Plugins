// The Plot page's tools from the portal's old Plot tab: the shot filters,
// the bin settings, the display settings, and copying or sending the plot
// to the scan's logbook entry. Each setting is a hidden field of the page
// form (filters, bincfg, display, view); Apply writes it and submits the
// form, so it saves into the viewer's own set like every other control.
// plotter.js calls PlotTools.config() and PlotTools.patch() when it draws;
// map.js calls config() for its two maps, which copy and send the same way.
"use strict";

window.PlotTools = (function () {
  const form = document.getElementById("pick");
  // The XY plot, the 2-D map's box (its two maps are the plots), or the
  // Images page's big view (a trace device's shot is a plot).
  const host = document.getElementById("plot") || document.getElementById("map")
    || document.getElementById("bigview");
  // The server's "$tok:--name" colour placeholders, resolved against the
  // live theme tokens (one walk: traces, ticks, grids, titles alike).
  const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  function themed(value) {
    if (typeof value === "string") return value.startsWith("$tok:") ? (token(value.slice(5)) || value) : value;
    if (Array.isArray(value)) return value.map(themed);
    if (value && typeof value === "object") for (const k of Object.keys(value)) value[k] = themed(value[k]);
    return value;
  }
  if (!form || !host) return { config: () => ({}), patch: (layout) => layout, counted: () => {}, themed };
  const data = host.dataset;
  const EXPORT_SCALE = 2;

  const el = (tag, attrs, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (key === "on") for (const [kind, fn] of Object.entries(value)) node.addEventListener(kind, fn);
      else if (value !== undefined && value !== null) node.setAttribute(key, value);
    }
    for (const child of children) node.append(child);
    return node;
  };
  const parsed = (text, fallback) => { try { return text ? JSON.parse(text) : fallback; } catch (_) { return fallback; } };
  const toast = (text) => { if (window.GeecsKit) window.GeecsKit.toast(text); };
  const drawer = (id, opener) => { if (window.GeecsKit) window.GeecsKit.drawer(document.getElementById(id)).open(opener); };
  const close = () => { if (window.GeecsKit) window.GeecsKit.closeDrawer(); };
  // Apply: the field into the form, the form to the server (into the set).
  const save = (name, value) => { form.elements[name].value = value; form.requestSubmit(); };

  // ---- the shot filters: OR of groups, AND of conditions in a group ----
  const FILTERS = parsed(form.elements.filters.value, { groups: [], nan_policy: "exclude" });
  const passText = document.getElementById("passcount");
  let draft = null;

  // A bound: a finite number, or none (an empty box: no limit on that side).
  // JSON has no infinity, so a saved one-sided bound reads back as the
  // string "Infinity"/"-Infinity" (or "inf"); the model takes either.
  const bound = (v) => {
    if (typeof v === "number") return Number.isFinite(v) ? v : null;
    if (typeof v === "string" && /inf/i.test(v)) return null;
    const n = parseFloat(v);
    return Number.isFinite(n) ? n : null;
  };
  // The columns to pick from (the page's list), by their shown name.
  const filterColumns = Array.from(document.querySelectorAll("#filter-columns option"),
    (o) => ({ value: o.value, text: o.label || o.value }))
    .sort((a, b) => a.text.localeCompare(b.text, undefined, { sensitivity: "base", numeric: true }));
  // A condition column's labels by stored number (a scalar-columns job's
  // rules): its filter line picks a label instead of typing bounds.
  let conditionLabels = {};
  try { conditionLabels = JSON.parse(document.getElementById("filter-conditions")?.textContent || "{}"); } catch (_) { conditionLabels = {}; }
  // A new line to fill in: no column, no limits yet.
  const emptyLine = () => ({ column: "", mode: "within", low: null, high: null });
  function filterJson(model) {
    const active = (model.groups || []).length;
    return active || model.nan_policy !== "exclude" ? JSON.stringify(model) : "";
  }
  function completed(model) {
    return {
      groups: model.groups
        .map((g) => ({
          name: g.name || "",
          enabled: g.enabled !== false,
          // A line needs a column and at least one limit, low not above high;
          // an empty side is no limit (an infinite bound).
          conditions: (g.conditions || [])
            .map((c) => ({ ...c, low: bound(c.low), high: bound(c.high) }))
            .filter((c) => c.column && (c.low !== null || c.high !== null)
              && (c.low === null || c.high === null || c.low <= c.high))
            .map((c) => ({ column: c.column, mode: c.mode === "outside" ? "outside" : "within",
              low: c.low === null ? "-inf" : c.low, high: c.high === null ? "inf" : c.high })),
        }))
        .filter((g) => g.conditions.length),
      nan_policy: model.nan_policy || "exclude",
    };
  }
  function countUrl(filters) {
    const url = new URL("api/filter-count", form.action);
    // The XY plot's extra scans (data-scans) count with it; the map has none.
    url.search = new URLSearchParams({ day: data.day, scan: data.scan, filters, scans: data.scans || "" }).toString();
    return url;
  }
  function draftCount() {
    const model = completed(draft);
    const out = document.getElementById("draftcount");
    if (!model.groups.length) { out.textContent = "no complete lines yet (a column and at least one number): every shot would pass"; return; }
    fetch(countUrl(JSON.stringify(model)))
      .then((r) => r.json().then((b) => (r.ok ? b : Promise.reject(new Error(b.detail || r.statusText)))))
      .then((c) => { out.textContent = `${c.pass} / ${c.total} shots would pass`; })
      .catch((error) => { out.textContent = `Not counted: ${error.message}`; });
  }
  function renderFilters() {
    document.getElementById("nanpolicy").value = draft.nan_policy || "exclude";
    const groups = document.getElementById("fgroups");
    groups.replaceChildren();
    draft.groups.forEach((g, gi) => {
      if (gi) groups.append(el("div", { class: "orjoin" }, "OR"));
      const rows = (g.conditions || []).map((c, ci) => {
        // Plain numbers; an empty box is no limit on that side.
        const number = (key) => el("input", {
          class: "val", type: "number", step: "any", value: bound(c[key]) ?? "",
          placeholder: key === "low" ? "no lower limit" : "no upper limit",
          "aria-label": key === "low" ? "low (empty: no lower limit)" : "high (empty: no upper limit)",
          on: { input: (e) => { c[key] = e.target.value === "" ? null : parseFloat(e.target.value); draftCount(); } },
        });
        const mode = el("select", { "aria-label": "between or not between", on: { change: (e) => { c.mode = e.target.value; draftCount(); } } },
          el("option", { value: "within" }, "between"), el("option", { value: "outside" }, "not between"));
        mode.value = c.mode === "outside" ? "outside" : "within";
        // The column from a menu (a click, then typing jumps through it).
        const column = el("select", { class: "col", "aria-label": "column",
          on: { change: (e) => {
            const was = Boolean(conditionLabels[c.column]);
            c.column = e.target.value;
            // a condition column's line is a label menu, a number column's two bounds
            if (was || conditionLabels[c.column]) { c.low = null; c.high = null; renderFilters(); } else draftCount();
          } } },
          el("option", { value: "" }, "pick a column…"),
          ...filterColumns.map((o) => el("option", { value: o.value }, o.text)));
        if (c.column && !filterColumns.some((o) => o.value === c.column)) {
          column.append(el("option", { value: c.column }, `${c.column} (not in this scan)`));
        }
        column.value = c.column || "";
        // A condition column: "is / is not" a label, stored as the label's
        // number for both bounds (the filter itself is unchanged).
        const labels = conditionLabels[c.column];
        if (labels) {
          const which = el("select", { "aria-label": "is or is not", on: { change: (e) => { c.mode = e.target.value; draftCount(); } } },
            el("option", { value: "within" }, "is"), el("option", { value: "outside" }, "is not"));
          which.value = c.mode === "outside" ? "outside" : "within";
          const low = bound(c.low), high = bound(c.high);
          const picked = low !== null && low === high && Number.isInteger(low) ? String(low) : "";
          const label = el("select", { class: "val", "aria-label": "label",
            on: { change: (e) => { const n = e.target.value === "" ? null : Number(e.target.value); c.low = n; c.high = n; draftCount(); } } },
            el("option", { value: "" }, "pick a label…"),
            ...labels.map((name, n) => el("option", { value: String(n) }, name)));
          label.value = picked;
          return el("div", { class: "frow" },
            el("span", { class: "hint" }, "keep shots where"), column, which, label,
            el("button", { type: "button", class: "x", "aria-label": "remove condition",
              on: { click: () => { g.conditions.splice(ci, 1); renderFilters(); } } }, "✕"));
        }
        return el("div", { class: "frow" },
          el("span", { class: "hint" }, "keep shots where"), column, el("span", { class: "hint" }, "is"),
          mode, number("low"), el("span", { class: "hint" }, "and"), number("high"),
          el("button", { type: "button", class: "x", "aria-label": "remove condition",
            on: { click: () => { g.conditions.splice(ci, 1); renderFilters(); } } }, "✕"));
      });
      groups.append(el("div", { class: "fgroup" },
        el("div", { class: "ghead" },
          el("input", { value: g.name || "", placeholder: `filter ${gi + 1}`, "aria-label": "group name",
            on: { change: (e) => { g.name = e.target.value; } } }),
          el("span", { class: "spacer" }),
          el("button", { type: "button", class: "x", on: { click: () => { draft.groups.splice(gi, 1); renderFilters(); } } }, "✕ group")),
        ...rows,
        el("div", {}, el("button", { type: "button", class: "btn sm",
          on: { click: () => { (g.conditions = g.conditions || []).push(emptyLine()); renderFilters(); } } },
          "+ AND condition"))));
    });
    draftCount();
  }
  document.getElementById("filters-open")?.addEventListener("click", (event) => {
    draft = JSON.parse(JSON.stringify(FILTERS));
    draft.groups = draft.groups || [];
    if (!draft.groups.length) draft.groups.push({ name: "", enabled: true, conditions: [emptyLine()] });
    renderFilters();
    drawer("filters-drawer", event.currentTarget);
  });
  document.getElementById("filters-add-group")?.addEventListener("click", () => {
    draft.groups.push({ name: "", enabled: true, conditions: [emptyLine()] });
    renderFilters();
  });
  document.getElementById("nanpolicy")?.addEventListener("change", (e) => { draft.nan_policy = e.target.value; draftCount(); });
  document.getElementById("filters-apply")?.addEventListener("click", () => save("filters", filterJson(completed(draft))));
  // The rail's chips: a group on or off, or gone, saves at once.
  for (const box of document.querySelectorAll("[data-filter-group]")) {
    const i = Number(box.dataset.filterGroup);
    box.addEventListener("change", () => { FILTERS.groups[i].enabled = box.checked; save("filters", filterJson(FILTERS)); });
  }
  for (const button of document.querySelectorAll("[data-filter-remove]")) {
    button.addEventListener("click", () => {
      FILTERS.groups.splice(Number(button.dataset.filterRemove), 1);
      save("filters", filterJson(FILTERS));
    });
  }

  // ---- the bin settings (the Plot page's binned view and the Images strip) ----
  // "bin by": the scanner's Bin #, the X axis picked (FOLLOW_X, resolved by
  // the server to whichever X is drawn), or a column named; the bins: each
  // value, a width, a count of equal-width bins or of equal-shot quantiles.
  const FOLLOW_X = "@x";
  const byButtons = () => [...document.querySelectorAll("#bs-by [data-by]")];
  const binBy = () => (byButtons().find((b) => b.getAttribute("aria-pressed") === "true") || {}).dataset?.by || "bin";
  const showHow = () => {
    const how = document.getElementById("bs-how").value;
    const box = document.getElementById("bs-n");
    box.hidden = how === "each";
    box.placeholder = how === "width" ? "width" : "bins";
  };
  const showBy = (by) => {
    for (const b of byButtons()) b.setAttribute("aria-pressed", b.dataset.by === by ? "true" : "false");
    document.getElementById("bs-col-row").hidden = by !== "col";
    // Bin # is the scanner's bins as they are: no width, count or quantiles
    // (the Images strip keeps one tile per Bin #, so the plot must too).
    const how = document.getElementById("bs-how");
    how.disabled = by === "bin";
    if (by === "bin") how.value = "each";
    showHow();
  };
  for (const b of byButtons()) b.addEventListener("click", () => showBy(b.dataset.by));
  document.getElementById("bs-how")?.addEventListener("change", showHow);
  document.getElementById("bins-open")?.addEventListener("click", (event) => {
    const cfg = parsed(form.elements.bincfg.value, {});
    const set = (id, value) => { document.getElementById(id).value = value; };
    const col = cfg.bin_col || "Bin #";
    const how = cfg.bin_width ? "width" : cfg.bin_count ? "count" : cfg.quantile_bins ? "quantiles" : "each";
    set("bs-how", how);
    set("bs-n", cfg.bin_width ?? cfg.bin_count ?? cfg.quantile_bins ?? "");
    showBy(col === FOLLOW_X ? "x" : col === "Bin #" ? "bin" : "col");
    set("bs-col", col === FOLLOW_X || col === "Bin #" ? "" : col);
    set("bs-agg", cfg.agg || "median");
    set("bs-err", cfg.err || "iqr");
    set("bs-plo", cfg.percentiles ? cfg.percentiles[0] : "0.25");
    set("bs-phi", cfg.percentiles ? cfg.percentiles[1] : "0.75");
    set("bs-min", cfg.min_count ?? "1");
    drawer("bins-drawer", event.currentTarget);
  });
  document.getElementById("bins-apply")?.addEventListener("click", () => {
    const value = (id) => document.getElementById(id).value;
    const cfg = {};
    const by = binBy();
    const col = value("bs-col").trim();
    if (by === "x") cfg.bin_col = FOLLOW_X;
    else if (by === "col" && col && col !== "Bin #") cfg.bin_col = col;
    const how = by === "bin" ? "each" : value("bs-how");
    const n = parseFloat(value("bs-n"));
    if (how === "width" && Number.isFinite(n) && n > 0) cfg.bin_width = n;
    if ((how === "count" || how === "quantiles") && Number.isInteger(n) && n >= 1)
      cfg[how === "count" ? "bin_count" : "quantile_bins"] = n;
    if (value("bs-agg") !== "median") cfg.agg = value("bs-agg");
    const err = value("bs-err");
    if (err !== "iqr") cfg.err = err;
    const plo = parseFloat(value("bs-plo")), phi = parseFloat(value("bs-phi"));
    if ((err === "iqr" || err === "percentile") && Number.isFinite(plo) && Number.isFinite(phi)
        && (plo !== 0.25 || phi !== 0.75)) cfg.percentiles = [plo, phi];
    const least = parseInt(value("bs-min"), 10);
    if (Number.isFinite(least) && least > 1) cfg.min_count = least;
    form.elements.bincfg.value = Object.keys(cfg).length ? JSON.stringify(cfg) : "";
    // On the Plot page new bins are for the binned view: show it. The
    // Images page keeps the Plot page's view as it is.
    if (form.elements.page.value === "images") form.requestSubmit();
    else save("view", "bin");
  });

  // ---- the display settings ----
  const DISPLAY = parsed(form.elements.display.value, {});
  const slots = (data.slots || "").split(",").filter(Boolean).map(Number);
  const tokenColour = (i) => getComputedStyle(document.documentElement).getPropertyValue(`--trace-${i + 1}`).trim();
  const slotColour = (i) => {
    const custom = Array.isArray(DISPLAY.colors) ? DISPLAY.colors[i] : null;
    return typeof custom === "string" && /^#[0-9a-fA-F]{6}$/.test(custom) ? custom : tokenColour(i);
  };
  document.getElementById("display-open")?.addEventListener("click", (event) => {
    const d = DISPLAY;
    document.getElementById("ds-logx").checked = !!d.logx;
    document.getElementById("ds-logy").checked = !!d.logy;
    document.getElementById("ds-lines").checked = d.lines === true;
    for (const key of ["xmin", "xmax", "ymin", "ymax", "msize", "width", "height"])
      document.getElementById(`ds-${key}`).value = Number.isFinite(d[key]) ? d[key] : "";
    document.getElementById("ds-layout").value = d.layout ? JSON.stringify(d.layout) : "";
    document.getElementById("ds-error").hidden = true;
    document.getElementById("ds-colors").replaceChildren(...slots.map((i) =>
      el("input", { type: "color", id: `ds-color-${i}`, value: slotColour(i), "aria-label": `Y${i + 1} colour` })));
    drawer("display-drawer", event.currentTarget);
  });
  document.getElementById("display-apply")?.addEventListener("click", () => {
    const d = {};
    // The image keys belong to the image strip; a plot apply keeps them.
    for (const key of ["cmap", "plo", "phi", "mode"]) if (key in DISPLAY) d[key] = DISPLAY[key];
    if (document.getElementById("ds-logx").checked) d.logx = true;
    if (document.getElementById("ds-logy").checked) d.logy = true;
    if (document.getElementById("ds-lines").checked) d.lines = true;
    for (const key of ["xmin", "xmax", "ymin", "ymax"]) {
      const v = parseFloat(document.getElementById(`ds-${key}`).value);
      if (Number.isFinite(v)) d[key] = v;
    }
    for (const key of ["msize", "width", "height"]) {
      const v = parseFloat(document.getElementById(`ds-${key}`).value);
      if (Number.isFinite(v) && v > 0) d[key] = v;
    }
    const colours = [0, 1, 2].map((i) => {
      const input = document.getElementById(`ds-color-${i}`);
      return input ? input.value : slotColour(i);
    });
    if (colours.some((c, i) => c.toLowerCase() !== tokenColour(i).toLowerCase())) d.colors = colours;
    const raw = document.getElementById("ds-layout").value.trim();
    if (raw) {
      try {
        const layout = JSON.parse(raw);
        if (!layout || typeof layout !== "object" || Array.isArray(layout)) throw new Error("expected a JSON object");
        d.layout = layout;
      } catch (error) {
        const box = document.getElementById("ds-error");
        box.textContent = `Layout JSON: ${error.message}. Nothing applied.`;
        box.hidden = false;
        return;
      }
    }
    save("display", Object.keys(d).length ? JSON.stringify(d) : "");
  });
  // The raw layout patch merges last, in the browser only (it never runs
  // on the server). Prototype keys are refused: the patch is a saved,
  // shared set's text.
  function deepMerge(target, patch) {
    for (const key of Object.keys(patch)) {
      if (key === "__proto__" || key === "constructor" || key === "prototype") continue;
      const value = patch[key];
      if (value && typeof value === "object" && !Array.isArray(value)
          && target[key] && typeof target[key] === "object" && !Array.isArray(target[key])) {
        deepMerge(target[key], value);
      } else {
        target[key] = value;
      }
    }
    return target;
  }

  // ---- copy the plot, or send it to the scan's logbook entry ----
  const CLIPBOARD_OK = !!(navigator.clipboard && window.ClipboardItem);
  const refused = () => {
    if (window.ClipboardHelp) window.ClipboardHelp.show();
    else toast("Clipboard needs an https or localhost page: downloaded the PNG instead");
  };
  const sendable = data.logbookSend === "true";
  // The author is the operator's name every surface shares (theme-boot.js's GeecsOperator).
  // Per scan (day and number), as the scan page keys it, so plots sent
  // from either page join one entry.
  const ENTRY_KEY = `geecs-portal:logentry:${data.day}:${data.scan}`;
  const remembered = (key) => { try { return localStorage.getItem(key) || ""; } catch (_) { return ""; } };
  const keep = (key, value) => { try { localStorage.setItem(key, value); } catch (_) { /* private window */ } };
  // Every picture of the plot (save, copy, the logbook send) is drawn
  // here, with the date and scan(s) on top: the panel heading that says
  // where the points come from stays behind on the page. The plot on
  // screen is untouched; the label is drawn into a copy of the figure,
  // with the top margin grown by its height so the plotting area keeps
  // the size it has on screen (or the size asked for).
  const LABEL_HEIGHT = 30;
  function exported(gd, size) {
    const full = gd._fullLayout || {};
    const width = (size && size.width) || full.width;
    const height = (size && size.height) || full.height;
    const text = data.provenance || "";
    if (!text) return { figure: gd, options: { width, height } };
    const top = (full.margin && full.margin.t) || 0;
    const font = (full.font && full.font.color) || undefined;
    // A title of the viewer's own (the Display drawer's Layout JSON) stays,
    // its styling too, with the date and scan after it.
    const own = gd.layout.title && typeof gd.layout.title === "object" ? gd.layout.title : {};
    const ownText = typeof gd.layout.title === "string" ? gd.layout.title : own.text;
    const layout = {
      ...gd.layout,
      margin: { ...(gd.layout.margin || {}), t: top + LABEL_HEIGHT },
      title: {
        x: 0, xref: "paper", xanchor: "left", y: 1, yref: "container", yanchor: "top",
        pad: { t: 8 }, font: { size: 13, color: font },
        ...own,
        text: ownText ? `${ownText}  ·  ${text}` : text,
      },
    };
    return { figure: { data: gd.data, layout }, options: { width, height: height + LABEL_HEIGHT } };
  }
  const picture = (gd, size) => {
    const { figure, options } = exported(gd, size);
    return Plotly.toImage(figure, { format: "png", scale: EXPORT_SCALE, ...options });
  };
  function download(gd) {
    // Plotly.downloadImage takes the same figure; the file is named for it.
    const { figure, options } = exported(gd);
    const name = (data.provenance || "geecs-plot").replace(/[^\w.-]+/g, "_").replace(/^_+|_+$/g, "");
    return Plotly.downloadImage(figure, { format: "png", scale: EXPORT_SCALE, filename: name || "geecs-plot", ...options });
  }
  async function copy(gd) {
    // A bitmap reaches the clipboard only on a secure (https or localhost)
    // page; elsewhere the plot downloads, and a dialog says why and how to
    // copy from this address (it stays until read; a toast was missed).
    if (!CLIPBOARD_OK) { download(gd); refused(); return; }
    try {
      const png = picture(gd).then((url) => fetch(url)).then((r) => r.blob());
      await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
      toast("Copied to the clipboard");
    } catch (error) {
      download(gd);
      toast(`Copy failed (${(error && error.name) || "error"}): downloaded the PNG instead`);
    }
  }
  // What Send posts: a function that draws the picture as a PNG data URL.
  // A plot's modebar sets it to that plot (plotPicture); the Images page's
  // header sets it to the strip's grid (openSendImage).
  let sendPicture = null;
  let sendFits = [];  // the fits sent as text with it (a plot's; none for the grid)
  // A plot's fits as the logbook's text: each table's heading, model and
  // numbers as the page lists them under the plot (failed fits left out).
  function fitsOf(plot) {
    return (plot.geecsFits || []).filter((fit) => !fit.error).map((fit) => ({
      title: `Y${fit.slot === 1 ? "" : fit.slot} ${fit.label} fit${fit.scan ? ` · ${fit.scan}` : ""}`,
      formula: fit.formula || "",
      terms: (fit.terms || []).map((term) => [term.name, term.text]),
      r2: fit.r2 === undefined ? null : fit.r2,
      points: fit.points || 0,
    }));
  }
  function plotPicture(gd) {
    // A fixed size, so the note's text reads the same in any window; an
    // explicit plot size wins, and a map keeps its plotting area square.
    const d = DISPLAY;
    const m = gd.layout && gd.layout.margin;
    const size = gd.dataset.square && m
      ? { width: 720, height: 720 - m.l - m.r + m.t + m.b }
      : { width: d.width > 0 ? d.width : 720, height: d.height > 0 ? d.height : 460 };
    return picture(gd, size);
  }
  function openSend(gd) {
    const plot = gd || host;
    showSend(() => plotPicture(plot), plot.dataset.caption || data.caption || "plot", fitsOf(plot));
  }
  function showSend(make, caption, fits) {
    sendPicture = make;
    sendFits = fits || [];
    const fitsNote = document.getElementById("sl-fits");
    if (fitsNote) {
      fitsNote.hidden = !sendFits.length;
      fitsNote.textContent = `With ${sendFits.length === 1 ? "its fit" : `its ${sendFits.length} fits`} as text, above the images.`;
    }
    document.getElementById("sl-form").hidden = false;
    document.getElementById("sl-done").hidden = true;
    document.getElementById("sl-author").value = window.GeecsOperator.get();
    document.getElementById("sl-caption").value = caption;
    document.getElementById("sl-description").value = "";
    const row = document.getElementById("sl-targetrow");
    row.hidden = !remembered(ENTRY_KEY);
    if (!row.hidden) document.getElementById("sl-target").value = "same";
    drawer("send-drawer");
    document.getElementById(window.GeecsOperator.get() ? "sl-send" : "sl-author").focus();
  }
  document.getElementById("sl-send")?.addEventListener("click", async () => {
    const author = document.getElementById("sl-author").value.trim();
    if (!author) { document.getElementById("sl-author").focus(); return; }
    const button = document.getElementById("sl-send");
    const target = document.getElementById("sl-targetrow").hidden ? "new" : document.getElementById("sl-target").value;
    button.disabled = true;
    button.textContent = "Sending…";
    try {
      const image = await sendPicture();
      // The set as it is now goes with the plot, so the entry keeps the
      // settings themselves, not the name of a set that will change.
      const setName = form.elements.set.value;
      const frozen = await fetch(new URL(`api/settings/${encodeURIComponent(setName)}`, form.action));
      if (!frozen.ok) throw new Error("the settings set could not be read");
      const settings = await frozen.json();
      const url = new URL(`${data.portalRoot}/api/run/${encodeURIComponent(data.uid)}/logbook`, location.origin);
      url.searchParams.set("day", data.day);
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          author, image, caption: document.getElementById("sl-caption").value,
          description: document.getElementById("sl-description").value.trim(),
          source_url: location.href, entry: target === "same" ? remembered(ENTRY_KEY) : "",
          settings, settings_name: setName, fits: sendFits,
        }),
      });
      const answer = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(answer.detail || response.statusText);
      window.GeecsOperator.set(author);
      keep(ENTRY_KEY, answer.entry_id);
      document.getElementById("sl-form").hidden = true;
      document.getElementById("sl-done").hidden = false;
      document.getElementById("sl-open").href = answer.url;
      document.getElementById("sl-doneword").textContent =
        answer.appended ? "Added to this scan's log entry." : "New log entry created for this scan.";
      toast((answer.appended ? "Added to the scan log entry" : "Scan log entry created")
        + (answer.settings_link ? "" : " (without its settings: the logbook did not take them)"));
    } catch (error) {
      toast(`Not sent: ${error.message}`);
    } finally {
      button.disabled = false;
      button.textContent = "Send";
    }
  });

  // ---- a headless render (the portal's scan-type plots, geecs_portal.render) ----
  // The picture Send would post, once the page has drawn it, with the set it
  // was drawn from as Send freezes it. The Images page's is the strip's grid
  // (strip_export.js), the Plot page's the XY plot or the 2-D map's first
  // map. Rejects with the page's own error text when it shows one; the
  // renderer gives up at its own timeout otherwise. Nothing here saves.
  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const drawn = (plot) => Boolean(plot && plot._fullLayout && plot.data);
  async function renderedPicture() {
    const strips = document.getElementById("strips");
    if (document.getElementById("bigview")) {
      if (!strips) throw new Error("the set's Images page shows no camera for this scan");
      for (;;) {
        try {
          return { image: await window.GeecsExport.grid(), caption: window.GeecsExport.title(), fits: [] };
        } catch (error) {
          if (!/still being read/.test(String(error && error.message))) throw error;
        }
        await pause(250);
      }
    }
    for (;;) {
      const state = document.getElementById("plot-state");
      if (state && state.dataset.state === "error") throw new Error(state.textContent.trim());
      const map = document.getElementById("map");
      if (map && !map.dataset.url) throw new Error("the set's 2-D map names no value or axes");
      if (map && map.dataset.failed) {
        const said = document.getElementById("map-message");
        throw new Error(`the 2-D map did not draw: ${(said && said.textContent.trim()) || "no positions"}`);
      }
      const plot = document.getElementById("plot") || document.getElementById("map-center");
      if (drawn(plot)) {
        return { image: await plotPicture(plot), caption: plot.dataset.caption || data.caption || "plot", fits: fitsOf(plot) };
      }
      await pause(250);
    }
  }
  window.GeecsRender = {
    async picture() {
      const shown = await renderedPicture();
      const setName = form.elements.set.value;
      const frozen = await fetch(new URL(`api/settings/${encodeURIComponent(setName)}`, form.action));
      if (!frozen.ok) throw new Error("the settings set could not be read");
      return { ...shown, set: setName, settings: await frozen.json(), source_url: location.href };
    },
  };

  const ICONS = {
    copy: { width: 24, height: 24, path: "M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z" },
    log: { width: 24, height: 24, path: "M14 2H6c-1.1 0-2 .9-2 2v16c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z" },
  };

  return {
    /** The plot's Plotly config: wheel zoom, the drawing tools, copy and send. */
    config() {
      return {
        responsive: true, displaylogo: false, scrollZoom: true,
        edits: { legendText: true, annotationText: true, shapePosition: true },
        // The camera saves through download(), labelled like copy and send.
        modeBarButtonsToRemove: ["toImage"],
        modeBarButtonsToAdd: [
          { name: "saveimage", title: "Download plot as a PNG", icon: Plotly.Icons.camera, click: download },
          "togglespikelines", "hoverclosest", "hovercompare",
          "drawline", "drawopenpath", "drawrect", "drawcircle", "eraseshape",
          { name: "copyimage", title: CLIPBOARD_OK ? "Copy plot to clipboard (PNG)" : "Download plot PNG", icon: ICONS.copy, click: copy },
        ].concat(sendable ? [{ name: "sendtolog", title: "Send plot to this scan's log entry", icon: ICONS.log, click: openSend }] : []),
      };
    },
    /** The display's raw layout patch over the server's layout. */
    patch(layout) {
      return DISPLAY.layout ? deepMerge(layout, DISPLAY.layout) : layout;
    },
    /** A server figure's colour placeholders resolved against the theme. */
    themed,
    /** The figure answer's pass count, for the rail. */
    counted(body) {
      if (passText && form.elements.filters.value) passText.textContent = `${body.pass} / ${body.total} shots pass`;
    },
    close,
    /** Open the send drawer for a picture of the page's own (the Images grid):
     *  *make* resolves to a PNG data URL; *caption* fills the caption box. */
    openSendImage(make, caption) {
      if (sendable) showSend(make, caption || "images");
    },
    /** Whether this page can send to the scan's log entry. */
    sendable,
  };
})();
