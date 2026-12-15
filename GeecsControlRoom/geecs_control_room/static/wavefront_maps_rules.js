// A wavefront sensor's map views, pure: no DOM, no fetch, no clock. wavefront_maps.js hands what these say to
// Plotly through the theme's template (plot.js); tests/test_wavefront_maps_rules_js.py runs each rule under node.
// The two maps are the sensor's per-lenslet arrays as /api/devices/<name>/arrays serves them (a NaN as null):
// row-major, row 0 first, `lenslets_y` rows of `lenslets_x` values. The grid to reshape by, the reshape and its
// refusals, what a view leaves blank and the frame that is all blank, the colour range and Hold, the axes, and
// the heatmap Plotly is given. Nothing here judges the device. window.GeecsWavefrontMapRules in the page,
// module.exports under node.
(function (rules) {
  "use strict";

  // The state pane's titles: an array that does not fill the sensor's grid is never drawn. NO_FRAME is the empty
  // array's alone (the sensor's own word for a frame it did not analyse); every other refusal is a plain NO_MAP
  // over what the page saw, since the cause may be the page's (its counts unread) and not the sensor's.
  const NO_FRAME = "No map: the sensor has no analysed frame", NO_MAP = "No map";
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const whole = (v) => Number.isInteger(v) && v > 0;

  // The view shown: the viewer's pick while the page offers it, else the spot field.
  const viewOf = (pick, offered) => (offered.includes(pick) ? pick : "spots");

  const known = (v) => v !== undefined && v !== null;
  // The grid to reshape by: the page's own counts (and pitch) while it reads them. While it reads none (the
  // module's device route or Hare silent for a moment: the page then knows no value at all), the grid it last
  // read, `held`, for at most `holdMs` and only while the array still has exactly that many values: one missed
  // poll does not take a map down, and a map is never drawn by counts it does not fill. `fresh`: read now.
  function gridNow(read, last, now, holdMs, length) {
    if (known(read.nx) && known(read.ny)) return { nx: read.nx, ny: read.ny, pitch: read.pitch, at: now, fresh: true, held: false };
    if (last && now - last.at <= holdMs && length === last.nx * last.ny) return { ...last, fresh: false, held: true };
    return { nx: undefined, ny: undefined, pitch: undefined, at: now, fresh: false, held: false };
  }

  // One array as rows: row 0 first, element k at row floor(k / nx), column k % nx. Refused, with the pane's title
  // and why, where the array is missing or empty (a frame with no analysis), the grid is unread or none, or the
  // two disagree (a region change read between the two).
  function reshape(values, nx, ny) {
    const refused = (why, title = NO_MAP) => ({ ok: false, title, why });
    if (!Array.isArray(values)) return refused("the arrays hold no such map");
    if (!values.length) return refused("the map is empty", NO_FRAME);
    if (!known(nx) || !known(ny)) return refused("the lenslet counts are not read");
    if (!whole(nx) || !whole(ny)) return refused(`the sensor reports ${nx} × ${ny} lenslets`);
    if (values.length !== nx * ny) return refused(`${values.length} values for ${nx} × ${ny} lenslets`);
    const rows = [];
    for (let r = 0; r < ny; r++) rows.push(values.slice(r * nx, (r + 1) * nx));
    return { ok: true, nx, ny, rows };
  }

  // What a view leaves blank (null: no cell is drawn): a wavefront value that is no number (no spot, outside
  // the pupil, no fit), a lenslet whose light is 0 (no spot accepted) or no number.
  function blanked(view, rows) {
    const keep = view === "intensity" ? (v) => finite(v) && v > 0 : finite;
    return rows.map((row) => row.map((v) => (keep(v) ? v : null)));
  }
  // A frame that fills the grid and has a value in no cell: a wavefront with no fit, a frame with no light. It
  // is no map to draw (Plotly ranges its axes over nothing and keeps what it made up) and no fault either: it is
  // what a healthy sensor serves whenever its laser is off, so the pane says so in the operator's words.
  const blank = (view, rows) => blanked(view, rows).every((row) => row.every((v) => v === null));
  function blankWords(view, nx, ny) {
    return view === "intensity"
      ? { title: "No light on this frame", detail: `no spot in any of ${nx} × ${ny} lenslets` }
      : { title: "No wavefront on this frame", detail: `no fit: none of ${nx} × ${ny} lenslets has a value` };
  }

  // The data's own colour range: the wavefront symmetric about zero out to its largest magnitude, the light
  // from 0 to its largest value. Nothing to draw, or all zero: one unit, so the scale is never empty.
  function dataRange(view, rows) {
    const light = view === "intensity";
    let top = 0;
    for (const row of rows) for (const v of row) if (finite(v) && (light ? v : Math.abs(v)) > top) top = light ? v : Math.abs(v);
    if (!(top > 0)) top = 1;
    return light ? [0, top] : [-top, top];
  }

  // The range drawn: the data's own on every update; with Hold, the one last drawn for this view (`held`), and
  // where none was drawn yet the data's own, which the page then holds.
  const range = (view, rows, hold, held) => (hold && Array.isArray(held) ? held : dataRange(view, rows));

  // A number for the header, four significant digits.
  const num = (v) => String(Number(v.toPrecision(4)));
  // The range as the header says it: "±0.4123 um", "0 to 3120 counts"; "held" while Hold keeps it.
  function rangeText(view, [lo, hi], units, hold) {
    const text = view === "intensity" ? `${num(lo)} to ${num(hi)}` : lo === -hi ? `±${num(hi)}` : `${num(lo)} to ${num(hi)}`;
    return [text, units].filter(Boolean).join(" ") + (hold ? " · held" : "");
  }

  // The cell centres and the step between them: millimetres from the grid's centre where the lenslet pitch (µm)
  // is read, else the lenslet's column and row. y grows downwards with the rows (row 0 is drawn at the top, as
  // the spot field is).
  function axes(nx, ny, pitchUm) {
    const mm = finite(pitchUm) && pitchUm > 0 ? pitchUm / 1000 : null;
    const along = (n) => Array.from({ length: n }, (_, i) => (mm === null ? i : Number(((i - (n - 1) / 2) * mm).toFixed(6))));
    return { x: along(nx), y: along(ny), step: mm === null ? 1 : mm, units: mm === null ? "" : "mm", xTitle: mm === null ? "lenslet column" : "x (mm)", yTitle: mm === null ? "lenslet row" : "y (mm)" };
  }

  // A view's colour scale from the theme's colours (the page reads the tokens): the wavefront diverging, two
  // hues about a neutral middle at zero; the light sequential, the neutral up to one hue.
  function colourscale(view, c) {
    return view === "intensity" ? [[0, c.neutral], [1, c.light]] : [[0, c.below], [0.5, c.neutral], [1, c.above]];
  }

  const titled = (label, units) => (units ? `${label} (${units})` : label);

  // What Plotly is given: one heatmap, a cell per lenslet with a hairline between cells, blank where the view
  // has no value, its colour bar in the array's units; equal aspect, row 0 at the top. `theme` is the template's
  // layout (GeecsPlot.layout()): the colour bar wears the axes' faces and inks. `format` is GeecsPlot.axisFormat
  // of the array's units. The viewer's zoom survives updates and a change of view; a new grid starts whole.
  // Each axis carries its own range, from the first cell's outer edge to the last's, y from the last row up to
  // row 0, and never Plotly's autorange: an autorange keeps whatever direction the axis had last, so one draw
  // with nothing to range over turned every later map upside down. A grid one lenslet across is given that
  // cell's centre and width (a lone coordinate is drawn one whole unit wide).
  function figure({ view, rows, range: [lo, hi], axes: ax, label, units, colours, theme, format }) {
    const face = (theme && theme.xaxis) || {}, f = format || {};
    const where = ax.units ? `x %{x} ${ax.units} · y %{y} ${ax.units}` : "column %{x} · row %{y}";
    const place = (name, centres) => (centres.length > 1 ? { [name]: centres } : { [`${name}0`]: centres[0], [`d${name}`]: ax.step });
    const span = (centres) => [centres[0] - ax.step / 2, centres[centres.length - 1] + ax.step / 2].map((v) => Number(v.toFixed(6)));
    const data = [{
      type: "heatmap", ...place("x", ax.x), ...place("y", ax.y), z: blanked(view, rows), zmin: lo, zmax: hi, zauto: false,
      colorscale: colourscale(view, colours), hoverongaps: false, xgap: 1, ygap: 1,
      hovertemplate: `${where}<br>%{z:${f.hoverformat || ".5~g"}}${units ? " " + units : ""}<extra></extra>`,
      colorbar: {
        title: { text: titled(label, units), side: "right", font: (face.title || {}).font }, tickfont: face.tickfont,
        thickness: 14, outlinewidth: 0, ticks: "outside", ticklen: 4, tickcolor: face.tickcolor, exponentformat: f.exponentformat || "none",
      },
    }];
    const plain = { showgrid: false, zeroline: false, constrain: "domain" };
    const layout = {
      uirevision: `${rows[0].length}×${rows.length} ${ax.step} ${ax.units}`, hovermode: "closest",
      xaxis: { ...plain, title: { text: ax.xTitle }, autorange: false, range: span(ax.x) },
      yaxis: { ...plain, title: { text: ax.yTitle }, autorange: false, range: span(ax.y).reverse(), scaleanchor: "x", scaleratio: 1 },
    };
    return { data, layout };
  }

  Object.assign(rules, { NO_FRAME, NO_MAP, viewOf, gridNow, reshape, blanked, blank, blankWords, dataRange, range, rangeText, axes, colourscale, figure });
})(typeof module === "object" ? module.exports : (window.GeecsWavefrontMapRules = {}));
